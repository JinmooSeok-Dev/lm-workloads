"""WorkloadCluster — 분류기/discoverer 산출물의 정량 요약.

흐름: per_window_features → Categorizer → WorkloadCluster → SyntheticGenerator → WorkloadSpec
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from ..spec.workload_spec import BurstWindow, TokenSnowballSpec


@dataclass(frozen=True)
class WorkloadCluster:
    """1 윈도우(또는 1 그룹)의 분석 결과."""

    cluster_id: str                            # 고유 ID (윈도우 ID + 분류 결과)
    window_id: str                             # 원래 윈도우 ID
    captured_from: datetime
    captured_to: datetime
    request_count: int

    # 분류 결과
    case_id: str | None                        # 매칭된 catalog case (None=unmatched)
    case_source: str                           # "curated" | "discovered" | "unmatched"
    match_score: float
    rationale: list[str] = field(default_factory=list)

    # feature 요약 (per_window_features의 값)
    features: dict[str, float] = field(default_factory=dict)

    # 토큰 분포 (재구성용 — log 역변환 필요 없는 raw 값)
    input_tokens_p50: float = 0.0
    input_tokens_p90: float = 0.0
    output_tokens_p50: float = 0.0
    output_tokens_p90: float = 0.0
    qps_mean: float = 0.0
    qps_peak_ratio: float = 1.0
    multi_turn_share: float = 0.0
    turn_count_p90: float = 1.0

    # arrival 패턴 검출 결과 (BurstDetector)
    burst_windows: tuple[BurstWindow, ...] = ()

    # raw 토큰 샘플 (분포 family fit용). 메모리 효율 위해 윈도우별로 매번
    # 전달하기보다 categorize 단계에서 한 번 채운다. 비어있으면 fit 스킵.
    input_token_samples: tuple[float, ...] = ()
    output_token_samples: tuple[float, ...] = ()

    # 멀티턴 분석 결과 (snowball + inter-turn delay)
    snowball: TokenSnowballSpec | None = None
    inter_turn_delay_samples: tuple[float, ...] = ()

    # SLO 관측치 (request log + Prom 통합 시 채움). 비어있으면 spec.slo는 빈 객체.
    ttft_ms_samples: tuple[float, ...] = ()
    e2e_ms_samples: tuple[float, ...] = ()
    itl_ms_samples: tuple[float, ...] = ()
    tpot_ms_samples: tuple[float, ...] = ()

    # P0: status 카운트 (success/error/timeout/cancelled/unknown)
    status_counts: dict[str, int] = field(default_factory=dict)
    # P0: 분석 대상 raw 행 수 (윈도우 매칭 시 윈도우 내 / discovered 시 전체)
    sample_size: int = 0
    # P0: 데이터셋의 시간 커버리지 (sec). 클러스터 단위가 아니라 전체 분석 윈도우.
    time_coverage_sec: float = 0.0
    # P0: 운영 데이터에서 결측이었던 컬럼 (예: ['ttft_ms'] — 이 spec의 SLO.ttft 신뢰도 떨어짐)
    missing_fields: tuple[str, ...] = ()

    # W5: token-level prefix cache hit ratio = sum(cached_tokens) / sum(input_tokens)
    prefix_cache_hit_ratio: float | None = None
