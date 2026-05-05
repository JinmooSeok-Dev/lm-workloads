"""WorkloadGenerator ABC + Synthetic 구현.

ABC: ``generate(cluster, *, source_endpoint, source_window) -> WorkloadSpec``.

W1 minimal: 분포 family는 normal 고정. Token 분포의 mean/stddev만 활용.
W2~ : KS-test fitting으로 lognormal/zipf 자동 선택.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Iterable

from .. import __version__
from ..analysis.cluster import WorkloadCluster
from ..analysis.stats import fit_to_dist_spec
from ..spec.catalog import default_registry
from ..spec.workload_spec import (
    AnomalyFlags,
    Classification,
    DistSpec,
    PayloadDistributions,
    SLOObservation,
    SourceEndpoint,
    SourceWindow,
    StatSummary,
    TrafficPattern,
    TurnDistribution,
    WorkloadMeta,
    WorkloadSpec,
)
from .arrival import select_arrival


class WorkloadGenerator(ABC):
    """WorkloadCluster → WorkloadSpec 변환 추상."""

    @abstractmethod
    def generate(
        self,
        cluster: WorkloadCluster,
        *,
        source_endpoint: SourceEndpoint,
    ) -> WorkloadSpec: ...


class SyntheticGenerator(WorkloadGenerator):
    """분포 mean/stddev 기반 합성 워크로드 생성기."""

    def __init__(self, *, ttft_safety_margin: float = 1.2) -> None:
        self.ttft_safety_margin = ttft_safety_margin
        self.registry = default_registry()

    def generate(
        self,
        cluster: WorkloadCluster,
        *,
        source_endpoint: SourceEndpoint,
    ) -> WorkloadSpec:
        # 1. 분류 메타
        case = self.registry.find(cluster.case_id) if cluster.case_id else None
        if case is not None:
            category = case.category
            stage = case.stage
            sub_category = case.id
            tags = list(case.tags) + [case.group, case.source]
        else:
            category = "unknown"
            stage = 2
            sub_category = None
            tags = ["unmatched"]

        # 2. 트래픽 패턴
        arrival = select_arrival(
            cluster.qps_mean,
            cluster.qps_peak_ratio,
            burst_windows=cluster.burst_windows,
        )
        # qps_peak_ratio < 1.0 (윈도우 짧을 때) 가드 — quantile 단조성 보호
        peak_ratio = max(cluster.qps_peak_ratio, 1.0)
        traffic = TrafficPattern(
            qps=StatSummary(
                mean=cluster.qps_mean,
                p50=cluster.qps_mean,
                p99=cluster.qps_mean * peak_ratio,
            ),
            arrival=arrival,
            burst_windows=list(cluster.burst_windows),
        )

        # 3. payload 분포 — raw 샘플이 있으면 KS-test로 family 자동 결정
        if cluster.input_token_samples:
            input_dist = fit_to_dist_spec(cluster.input_token_samples, units="tokens")
        else:
            in_mean = max(cluster.input_tokens_p50, 1.0)
            in_stddev = max(cluster.input_tokens_p90 - cluster.input_tokens_p50, 1.0)
            input_dist = DistSpec(family="normal", mean=in_mean, stddev=in_stddev)
        if cluster.output_token_samples:
            output_dist = fit_to_dist_spec(cluster.output_token_samples, units="tokens")
        else:
            out_mean = max(cluster.output_tokens_p50, 1.0)
            out_stddev = max(cluster.output_tokens_p90 - cluster.output_tokens_p50, 1.0)
            output_dist = DistSpec(family="normal", mean=out_mean, stddev=out_stddev)
        payload = PayloadDistributions(input_tokens=input_dist, output_tokens=output_dist)

        # 4. multi-turn (turn_count + inter_turn_delay)
        turns = None
        if cluster.multi_turn_share >= 0.4 or cluster.turn_count_p90 >= 2.0:
            inter_delay = _stat_from_samples(cluster.inter_turn_delay_samples)
            # snowball detection을 만족할 정도면 turn_count를 cluster 추정치로 채움
            turn_mean = max(cluster.turn_count_p90, 2.0)
            turns = TurnDistribution(
                turn_count=StatSummary(mean=turn_mean),
                inter_turn_delay_ms=inter_delay,
                multi_turn_share=min(max(cluster.multi_turn_share, 0.5), 1.0),
            )

        # 5. snowball + anomaly flag
        snowball = cluster.snowball
        anomalies = AnomalyFlags(
            burst=bool(cluster.burst_windows),
            snowball=snowball is not None,
        )

        # 6. SLO observation — request log/Prom 어댑터가 채워준 latency 샘플로부터 도출
        out_mean = output_dist.mean if output_dist.mean is not None else 0.0
        slo = SLOObservation(
            ttft_ms=_stat_from_samples(cluster.ttft_ms_samples),
            e2e_ms=_stat_from_samples(cluster.e2e_ms_samples),
            itl_ms=_stat_from_samples(cluster.itl_ms_samples),
            tpot_ms=_stat_from_samples(cluster.tpot_ms_samples),
            throughput_req_per_s=cluster.qps_mean if cluster.qps_mean > 0 else None,
            throughput_tok_per_s=(cluster.qps_mean * out_mean) if (cluster.qps_mean > 0 and out_mean > 0) else None,
        )

        # 6. meta
        cluster_window = SourceWindow(
            captured_from=cluster.captured_from,
            captured_to=cluster.captured_to,
            duration_sec=max((cluster.captured_to - cluster.captured_from).total_seconds(), 0.0),
        )
        spec_id = _normalize_id(cluster.case_id or cluster.cluster_id)
        meta = WorkloadMeta(
            id=spec_id,
            name=f"Auto-generated from {cluster.cluster_id}",
            description=" / ".join(cluster.rationale)[:500],
            source_window=cluster_window,
            source_endpoint=source_endpoint,
            tags=list(dict.fromkeys(tags)),
            generated_at=datetime.now(timezone.utc),
            generator_version=f"workloads/{__version__}",
        )

        # snowball requires turns.turn_count.mean >= 2 (model validator)
        snowball_attached = snowball if (snowball is not None and turns is not None) else None
        return WorkloadSpec(
            meta=meta,
            classification=Classification(
                category=category,
                stage=stage,
                confidence=cluster.match_score,
                sub_category=sub_category,
                rationale=cluster.rationale,
            ),
            traffic=traffic,
            payload=payload,
            turns=turns,
            snowball=snowball_attached,
            slo=slo,
            anomalies=anomalies,
        )


def generate_specs(
    clusters: Iterable[WorkloadCluster],
    *,
    source_endpoint: SourceEndpoint,
    generator: WorkloadGenerator | None = None,
) -> list[WorkloadSpec]:
    gen = generator or SyntheticGenerator()
    return [gen.generate(c, source_endpoint=source_endpoint) for c in clusters]


def _normalize_id(raw: str) -> str:
    s = "".join(ch.lower() if ch.isalnum() else "-" for ch in raw)
    s = "-".join(filter(None, s.split("-")))
    return s or "auto-spec"


def _stat_from_samples(samples) -> StatSummary | None:
    """샘플 시퀀스 → StatSummary (mean + p50/p95/p99). 비어있으면 None."""
    import numpy as np

    arr = np.asarray(list(samples), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return StatSummary(
        mean=float(arr.mean()),
        stddev=float(arr.std(ddof=1)) if arr.size >= 2 else 0.0,
        p50=float(np.quantile(arr, 0.50)),
        p95=float(np.quantile(arr, 0.95)) if arr.size >= 5 else None,
        p99=float(np.quantile(arr, 0.99)) if arr.size >= 5 else None,
    )
