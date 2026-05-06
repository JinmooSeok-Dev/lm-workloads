"""Categorizer ABC + Hybrid 구현체.

ABC는 단일 메서드: ``categorize(df_requests) -> list[WorkloadCluster]``.

기본 구현 ``HybridCategorizer``는 이미 작성된 supervised + unsupervised 결합기를
WorkloadCluster 형태로 포장한다. 다른 구현체(룰만, 비지도만, ML 모델 등)도 동일
인터페이스로 swap 가능하다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ..spec.catalog import CatalogRegistry, default_registry
from .burst import BurstParams, detect_bursts_from_df
from .cluster import WorkloadCluster
from .features import per_window_features
from .hybrid import HybridClassifier, HybridReport
from .snowball import (
    SnowballParams,
    aggregate_snowball,
    detect_snowball,
    inter_turn_delay_ms,
)


class Categorizer(ABC):
    """워크로드 분류기 추상."""

    @abstractmethod
    def categorize(self, df_requests: pd.DataFrame) -> list[WorkloadCluster]: ...


class HybridCategorizer(Categorizer):
    """카탈로그 매칭(supervised) + 잔여 클러스터링(unsupervised) 결합."""

    def __init__(
        self,
        registry: CatalogRegistry | None = None,
        *,
        window: str = "1min",
        # tenant/route는 컬럼이 있을 때만 group_by에 자동 포함 (W5)
        group_by: tuple[str, ...] = ("model", "tenant", "route"),
        min_window_samples: int = 3,
        match_threshold: float = 0.7,
        burst_params: BurstParams | None = None,
        snowball_params: SnowballParams | None = None,
        persist_discovered: bool = True,
    ) -> None:
        self.registry = registry or default_registry()
        self.window = window
        self.group_by = group_by
        self.min_window_samples = min_window_samples
        self.classifier = HybridClassifier(
            self.registry,
            match_threshold=match_threshold,
        )
        self.burst_params = burst_params or BurstParams()
        self.snowball_params = snowball_params or SnowballParams()
        # 비지도로 발견된 case를 jsonl에 자동 영속 → auto-promote 신호로 누적 (W6)
        self.persist_discovered = persist_discovered

    def categorize(self, df_requests: pd.DataFrame) -> list[WorkloadCluster]:
        if df_requests.empty:
            return []

        # 윈도우 feature 집계 (model+endpoint 단위 group_by)
        wf = per_window_features(
            df_requests,
            window=self.window,
            group_by=self.group_by,
            min_samples=self.min_window_samples,
        )
        if wf.empty:
            return []

        # supervised + unsupervised 분류
        report: HybridReport = self.classifier.run(wf)

        # 전체 데이터셋 burst windows (discovered 클러스터 + matched 윈도우 외부 fallback용)
        global_bursts = tuple(detect_bursts_from_df(df_requests, params=self.burst_params))

        # 전체 데이터셋 raw 토큰 샘플 (분포 family fit용; matched/discovered 양쪽에 전달)
        in_samples = tuple(
            df_requests["input_tokens"].dropna().astype(float).tolist()
        ) if "input_tokens" in df_requests else ()
        out_samples = tuple(
            df_requests["output_tokens"].dropna().astype(float).tolist()
        ) if "output_tokens" in df_requests else ()

        # 전체 데이터셋 snowball + inter-turn delay
        snowball_hits = detect_snowball(df_requests, params=self.snowball_params)
        n_conv = (
            int(df_requests["conversation_id"].dropna().nunique())
            if "conversation_id" in df_requests else 0
        )
        snowball_spec = aggregate_snowball(
            snowball_hits, total_conversations=n_conv, params=self.snowball_params
        )
        delay_samples = tuple(inter_turn_delay_ms(df_requests))

        # SLO latency 샘플
        ttft_samples = _samples_or_empty(df_requests, "ttft_ms")
        e2e_samples = _samples_or_empty(df_requests, "e2e_ms")
        itl_samples = _samples_or_empty(df_requests, "itl_ms")
        tpot_samples = _compute_tpot(df_requests)

        # P0: status 카운트 + 결측 필드 + 시간 커버리지
        status_counts = _status_counts(df_requests)
        missing = _missing_fields(df_requests)
        time_cov = (
            (df_requests["started_at"].max() - df_requests["started_at"].min()).total_seconds()
            if "started_at" in df_requests and not df_requests.empty else 0.0
        )
        total_n = int(df_requests.shape[0])

        # W5: 토큰 단위 prefix cache hit ratio (전체 데이터셋 기준)
        prefix_hit = _prefix_hit_ratio(df_requests)

        # WorkloadCluster로 변환
        clusters: list[WorkloadCluster] = []
        wf_indexed = wf.set_index("window_id")

        # 1) supervised로 매칭된 윈도우
        for match in report.matches:
            if not match.matched:
                continue
            try:
                row = wf_indexed.loc[match.window_id]
            except KeyError:
                continue
            clusters.append(
                _row_to_cluster(
                    row, match.window_id, match.case_id, match.case_source,
                    match.match_score, match.rationale,
                    burst_windows=global_bursts,
                    input_token_samples=in_samples,
                    output_token_samples=out_samples,
                    snowball=snowball_spec,
                    inter_turn_delay_samples=delay_samples,
                    ttft_ms_samples=ttft_samples,
                    e2e_ms_samples=e2e_samples,
                    itl_ms_samples=itl_samples,
                    tpot_ms_samples=tpot_samples,
                    status_counts=status_counts,
                    sample_size=int(row.get("request_count", 0)),
                    time_coverage_sec=float(time_cov),
                    missing_fields=missing,
                    prefix_cache_hit_ratio=prefix_hit,
                )
            )

        # 2) 비지도로 발견된 케이스 — discovered case 1개당 1 cluster
        if report.discovery is not None:
            if self.persist_discovered:
                _persist_discovered_cases(report.discovery.cases)
            for case in report.discovery.cases:
                # discovered case가 잔여 윈도우 평균을 대표하므로, run 단위로 cluster 1개
                rationale = [f"unsupervised cluster (silhouette={case.confidence:.2f})"]
                clusters.append(WorkloadCluster(
                    cluster_id=case.id,
                    window_id=case.id,
                    captured_from=df_requests["started_at"].min(),
                    captured_to=df_requests["started_at"].max(),
                    request_count=int(df_requests.shape[0]),
                    case_id=case.id,
                    case_source="discovered",
                    match_score=float(case.confidence),
                    rationale=rationale,
                    features={},
                    input_tokens_p50=float(case.input_tokens.p90_hint or 0) / 2,
                    input_tokens_p90=float(case.input_tokens.p90_hint or 0),
                    output_tokens_p50=float(case.output_tokens.p90_hint or 0) / 2,
                    output_tokens_p90=float(case.output_tokens.p90_hint or 0),
                    multi_turn_share=1.0 if case.multi_turn else 0.0,
                    turn_count_p90=float(case.typical_turns[1]) if case.typical_turns else 1.0,
                    burst_windows=global_bursts,
                    input_token_samples=in_samples,
                    output_token_samples=out_samples,
                    snowball=snowball_spec,
                    inter_turn_delay_samples=delay_samples,
                    ttft_ms_samples=ttft_samples,
                    e2e_ms_samples=e2e_samples,
                    itl_ms_samples=itl_samples,
                    tpot_ms_samples=tpot_samples,
                    status_counts=status_counts,
                    sample_size=total_n,
                    time_coverage_sec=float(time_cov),
                    missing_fields=missing,
                    prefix_cache_hit_ratio=prefix_hit,
                ))

        return clusters


def _row_to_cluster(
    row: pd.Series,
    window_id: str,
    case_id: str | None,
    case_source: str | None,
    score: float,
    rationale: list[str],
    *,
    burst_windows: tuple = (),
    input_token_samples: tuple[float, ...] = (),
    output_token_samples: tuple[float, ...] = (),
    snowball=None,
    inter_turn_delay_samples: tuple[float, ...] = (),
    ttft_ms_samples: tuple[float, ...] = (),
    e2e_ms_samples: tuple[float, ...] = (),
    itl_ms_samples: tuple[float, ...] = (),
    tpot_ms_samples: tuple[float, ...] = (),
    status_counts: dict[str, int] | None = None,
    sample_size: int = 0,
    time_coverage_sec: float = 0.0,
    missing_fields: tuple[str, ...] = (),
    prefix_cache_hit_ratio: float | None = None,
) -> WorkloadCluster:
    return WorkloadCluster(
        cluster_id=f"{window_id}::{case_id or 'unmatched'}",
        window_id=window_id,
        captured_from=pd.Timestamp(row.name if isinstance(row.name, pd.Timestamp) else row.get("window_start", pd.Timestamp.now(tz="UTC"))).to_pydatetime(),
        captured_to=pd.Timestamp(row.name if isinstance(row.name, pd.Timestamp) else row.get("window_start", pd.Timestamp.now(tz="UTC"))).to_pydatetime(),
        request_count=int(row.get("request_count", 0)),
        case_id=case_id,
        case_source=case_source or "unmatched",
        match_score=float(score),
        rationale=list(rationale),
        features={k: float(v) for k, v in row.items() if isinstance(v, (int, float, np.floating, np.integer))},
        input_tokens_p50=float(np.expm1(row.get("log_input_p50", 0.0))),
        input_tokens_p90=float(np.expm1(row.get("log_input_p90", 0.0))),
        output_tokens_p50=float(np.expm1(row.get("log_output_p50", 0.0))),
        output_tokens_p90=float(np.expm1(row.get("log_output_p90", 0.0))),
        qps_mean=float(row.get("qps_mean", 0.0)),
        qps_peak_ratio=float(row.get("qps_peak_ratio", 1.0)),
        multi_turn_share=float(row.get("multi_turn_share", 0.0)),
        turn_count_p90=float(row.get("turn_count_p90", 1.0)),
        burst_windows=burst_windows,
        input_token_samples=input_token_samples,
        output_token_samples=output_token_samples,
        snowball=snowball,
        inter_turn_delay_samples=inter_turn_delay_samples,
        ttft_ms_samples=ttft_ms_samples,
        e2e_ms_samples=e2e_ms_samples,
        itl_ms_samples=itl_ms_samples,
        tpot_ms_samples=tpot_ms_samples,
        status_counts=dict(status_counts or {}),
        sample_size=sample_size,
        time_coverage_sec=time_coverage_sec,
        missing_fields=missing_fields,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
    )


def _persist_discovered_cases(cases) -> None:
    """KMeansDiscoverer의 결과 case들을 discovered jsonl에 append-only로 영속.

    실패는 카테고라이즈 흐름을 막지 않도록 swallow (예: 권한 문제, 디스크 풀).
    """
    from ..spec.catalog import append_discovered_case

    for case in cases:
        try:
            append_discovered_case(case)
        except (OSError, ValueError):
            pass


def _prefix_hit_ratio(df: pd.DataFrame) -> float | None:
    """token-level hit ratio = sum(cached_tokens) / sum(input_tokens). 자료 부족 시 None."""
    if "cached_tokens" not in df or "input_tokens" not in df:
        return None
    in_total = df["input_tokens"].dropna().astype(float).sum()
    cached_total = df["cached_tokens"].dropna().astype(float).sum()
    if in_total <= 0:
        return None
    ratio = cached_total / in_total
    return float(min(max(ratio, 0.0), 1.0))


def _samples_or_empty(df: pd.DataFrame, col: str) -> tuple[float, ...]:
    if col not in df.columns:
        return ()
    s = df[col].dropna().astype(float)
    return tuple(s.tolist()) if not s.empty else ()


_REQUIRED_FIELDS_FOR_FIDELITY = (
    "input_tokens", "output_tokens", "ttft_ms", "e2e_ms", "conversation_id", "status"
)


def _status_counts(df: pd.DataFrame) -> dict[str, int]:
    if "status" not in df.columns or df.empty:
        return {}
    counts = df["status"].fillna("unknown").value_counts().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def _missing_fields(df: pd.DataFrame) -> tuple[str, ...]:
    """spec 신뢰도 평가용 — 필요한 핵심 컬럼이 비어있는지 점검."""
    if df.empty:
        return _REQUIRED_FIELDS_FOR_FIDELITY
    missing: list[str] = []
    for col in _REQUIRED_FIELDS_FOR_FIDELITY:
        if col not in df.columns or df[col].dropna().empty:
            missing.append(col)
    return tuple(missing)


def _compute_tpot(df: pd.DataFrame) -> tuple[float, ...]:
    """Time-Per-Output-Token = (e2e - ttft) / max(output_tokens-1, 1).

    output_tokens<=1 또는 e2e/ttft 누락이면 행 단위로 스킵.
    """
    needed = {"e2e_ms", "ttft_ms", "output_tokens"}
    if not needed.issubset(df.columns):
        return ()
    g = df.dropna(subset=["e2e_ms", "ttft_ms", "output_tokens"])
    if g.empty:
        return ()
    out = g["output_tokens"].astype(float).clip(lower=2)
    tpot = (g["e2e_ms"].astype(float) - g["ttft_ms"].astype(float)) / (out - 1.0)
    tpot = tpot[tpot >= 0]
    return tuple(tpot.tolist())
