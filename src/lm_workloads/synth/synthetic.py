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
from ..spec.catalog import default_registry
from ..spec.workload_spec import (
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
        arrival = select_arrival(cluster.qps_mean, cluster.qps_peak_ratio)
        traffic = TrafficPattern(
            qps=StatSummary(
                mean=cluster.qps_mean,
                p50=cluster.qps_mean,
                p99=cluster.qps_mean * cluster.qps_peak_ratio,
            ),
            arrival=arrival,
        )

        # 3. payload 분포
        in_mean = max(cluster.input_tokens_p50, 1.0)
        in_stddev = max(cluster.input_tokens_p90 - cluster.input_tokens_p50, 1.0)
        out_mean = max(cluster.output_tokens_p50, 1.0)
        out_stddev = max(cluster.output_tokens_p90 - cluster.output_tokens_p50, 1.0)
        payload = PayloadDistributions(
            input_tokens=DistSpec(family="normal", mean=in_mean, stddev=in_stddev),
            output_tokens=DistSpec(family="normal", mean=out_mean, stddev=out_stddev),
        )

        # 4. multi-turn
        turns = None
        if cluster.multi_turn_share >= 0.4 or cluster.turn_count_p90 >= 2.0:
            turns = TurnDistribution(
                turn_count=StatSummary(mean=max(cluster.turn_count_p90, 2.0)),
                multi_turn_share=min(max(cluster.multi_turn_share, 0.5), 1.0),
            )

        # 5. SLO은 빈 값 (request log만으로는 운영 latency 모르므로). 향후 prom 어댑터에서 채움.
        slo = SLOObservation()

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
            slo=slo,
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
