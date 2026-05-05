"""WorkloadCluster의 트래픽 통계 → ArrivalSpec 결정 룰.

W1 minimal:
  qps_peak_ratio < 1.5 → constant
  1.5 ≤ ratio < 5.0    → poisson
  ratio ≥ 5.0           → burst (burst_factor=ratio)
"""

from __future__ import annotations

from ..spec.workload_spec import ArrivalSpec


def select_arrival(qps_mean: float, qps_peak_ratio: float, *, duration_sec: float = 600.0) -> ArrivalSpec:
    if qps_peak_ratio >= 5.0:
        return ArrivalSpec(
            kind="burst",
            rate=qps_mean,
            burst_factor=qps_peak_ratio,
            burst_sec=10.0,
            idle_sec=30.0,
            duration_sec=duration_sec,
        )
    if qps_peak_ratio >= 1.5:
        return ArrivalSpec(kind="poisson", rate=max(qps_mean, 0.1), duration_sec=duration_sec)
    return ArrivalSpec(kind="constant", rate=max(qps_mean, 0.1), duration_sec=duration_sec)
