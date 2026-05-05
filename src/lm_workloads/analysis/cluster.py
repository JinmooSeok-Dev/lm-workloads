"""WorkloadCluster — 분류기/discoverer 산출물의 정량 요약.

흐름: per_window_features → Categorizer → WorkloadCluster → SyntheticGenerator → WorkloadSpec
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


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
