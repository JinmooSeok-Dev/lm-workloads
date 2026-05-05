"""LabeledCategorizer — 분류기를 우회하고 dataset 라벨로 직접 cluster를 만든다.

대상: HuggingFaceDatasetAdapter / AzureLlmTraceAdapter / MooncakeTraceAdapter처럼
이미 워크로드 성격이 명시된(curated dataset) 입력. df_requests의 ``route`` 컬럼이
manifest의 entry id와 일치하면 그 entry의 ``case_id`` / ``case_stage`` 를 그대로 사용한다.

흐름:
  df_requests
    → group by (source, route)        # 1 entry = 1 cluster
    → manifest lookup → case_id, case_stage
    → distribution stats
    → WorkloadCluster (case_source="labeled")
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..datasets.manifest import find as find_dataset_entry
from ..datasets.manifest import load_manifest
from .burst import BurstParams, detect_bursts_from_df
from .categorize import (
    Categorizer,
    _compute_tpot,
    _missing_fields,
    _samples_or_empty,
    _status_counts,
)
from .cluster import WorkloadCluster
from .snowball import SnowballParams, aggregate_snowball, detect_snowball, inter_turn_delay_ms

_LABELED_SOURCES = frozenset(
    {"huggingface-dataset", "azure-llm-trace", "mooncake-trace"}
)


class LabeledCategorizer(Categorizer):
    """라벨이 부여된 dataset 입력을 그대로 cluster로 변환."""

    def __init__(
        self,
        *,
        burst_params: BurstParams | None = None,
        snowball_params: SnowballParams | None = None,
    ) -> None:
        self.burst_params = burst_params or BurstParams()
        self.snowball_params = snowball_params or SnowballParams()
        self._labels = self._build_label_index()

    @staticmethod
    def _build_label_index() -> dict[str, tuple[str, int]]:
        idx: dict[str, tuple[str, int]] = {}
        for e in load_manifest():
            if e.case_id:
                idx[e.id] = (e.case_id, e.case_stage)
        return idx

    def categorize(self, df_requests: pd.DataFrame) -> list[WorkloadCluster]:
        if df_requests.empty or "source" not in df_requests:
            return []
        labeled_df = df_requests[df_requests["source"].isin(_LABELED_SOURCES)]
        if labeled_df.empty:
            return []

        clusters: list[WorkloadCluster] = []
        for (source, route), group in labeled_df.groupby(["source", "route"], dropna=False):
            entry_id = str(route) if pd.notna(route) else ""
            case_id, case_stage = self._labels.get(
                entry_id, (entry_id or "labeled-unknown", 0)
            )
            citation = ""
            try:
                citation = find_dataset_entry(entry_id).citation
            except KeyError:
                pass
            clusters.append(
                self._group_to_cluster(
                    group=group, source=source, route=entry_id,
                    case_id=case_id, case_stage=case_stage, citation=citation,
                )
            )
        return clusters

    def _group_to_cluster(
        self, *, group: pd.DataFrame, source: str, route: str,
        case_id: str, case_stage: int, citation: str,
    ) -> WorkloadCluster:
        n = int(group.shape[0])
        time_cov = (
            (group["started_at"].max() - group["started_at"].min()).total_seconds()
            if "started_at" in group else 0.0
        )

        in_p50, in_p90 = _quantiles(group, "input_tokens")
        out_p50, out_p90 = _quantiles(group, "output_tokens")
        qps_mean = n / time_cov if time_cov > 0 else float(n)

        # multi-turn: conversation_id NaN이면 single-turn
        if "conversation_id" in group:
            turn_counts = group.groupby("conversation_id").size()
            if not turn_counts.empty:
                turn_p90 = float(np.quantile(turn_counts.to_numpy(), 0.90))
                multi_turn_share = float((turn_counts > 1).sum() / max(len(turn_counts), 1))
            else:
                turn_p90, multi_turn_share = 1.0, 0.0
        else:
            turn_p90, multi_turn_share = 1.0, 0.0

        in_samples = tuple(group["input_tokens"].dropna().astype(float).tolist()) \
            if "input_tokens" in group else ()
        out_samples = tuple(group["output_tokens"].dropna().astype(float).tolist()) \
            if "output_tokens" in group else ()

        # W5: token-level prefix cache hit ratio
        prefix_hit = _prefix_hit_ratio(group)

        burst_windows = tuple(detect_bursts_from_df(group, params=self.burst_params))
        snowball_hits = detect_snowball(group, params=self.snowball_params)
        n_conv = (
            int(group["conversation_id"].dropna().nunique())
            if "conversation_id" in group else 0
        )
        snowball_spec = aggregate_snowball(
            snowball_hits, total_conversations=n_conv, params=self.snowball_params
        )

        rationale = [f"labeled dataset (case_id={case_id}, stage={case_stage})"]
        if citation:
            rationale.append(citation)

        return WorkloadCluster(
            cluster_id=f"labeled::{source}::{route}",
            window_id=route or case_id,
            captured_from=group["started_at"].min().to_pydatetime() if "started_at" in group else _now(),
            captured_to=group["started_at"].max().to_pydatetime() if "started_at" in group else _now(),
            request_count=n,
            case_id=case_id,
            case_source="labeled",
            match_score=1.0,
            rationale=rationale,
            features={},
            input_tokens_p50=in_p50, input_tokens_p90=in_p90,
            output_tokens_p50=out_p50, output_tokens_p90=out_p90,
            qps_mean=qps_mean, qps_peak_ratio=1.0,
            multi_turn_share=multi_turn_share, turn_count_p90=turn_p90,
            burst_windows=burst_windows,
            input_token_samples=in_samples, output_token_samples=out_samples,
            snowball=snowball_spec,
            inter_turn_delay_samples=tuple(inter_turn_delay_ms(group)),
            ttft_ms_samples=_samples_or_empty(group, "ttft_ms"),
            e2e_ms_samples=_samples_or_empty(group, "e2e_ms"),
            itl_ms_samples=_samples_or_empty(group, "itl_ms"),
            tpot_ms_samples=_compute_tpot(group),
            status_counts=_status_counts(group),
            sample_size=n,
            time_coverage_sec=float(time_cov),
            missing_fields=_missing_fields(group),
            prefix_cache_hit_ratio=prefix_hit,
        )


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


def _quantiles(df: pd.DataFrame, col: str) -> tuple[float, float]:
    if col not in df:
        return 0.0, 0.0
    s = df[col].dropna().astype(float)
    if s.empty:
        return 0.0, 0.0
    return float(s.quantile(0.50)), float(s.quantile(0.90))


def _now():
    from datetime import datetime, timezone
    return datetime.now(tz=timezone.utc)


def is_labeled_source(source: str) -> bool:
    return source in _LABELED_SOURCES


def labeled_sources() -> Iterable[str]:
    return iter(_LABELED_SOURCES)
