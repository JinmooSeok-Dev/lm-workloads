"""WorkloadCluster의 트래픽 통계 → ArrivalSpec 결정 룰.

우선순위:
  1) 실측 burst window가 1개 이상 검출됐고, 평균 burst factor가 충분히 크면 burst.
     burst_factor / burst_sec / idle_sec를 실측값에서 도출.
  2) 그 외는 qps_peak_ratio 룰:
       ratio < 1.5  → constant
       1.5 ≤ ratio < 5.0 → poisson
       ratio ≥ 5.0  → burst (factor=peak_ratio, 디폴트 시간 윈도우)
"""

from __future__ import annotations

from collections.abc import Sequence

from ..spec.workload_spec import ArrivalSpec, BurstWindow


def select_arrival(
    qps_mean: float,
    qps_peak_ratio: float,
    *,
    duration_sec: float = 600.0,
    burst_windows: Sequence[BurstWindow] = (),
) -> ArrivalSpec:
    if burst_windows:
        durations = [(w.end - w.start).total_seconds() for w in burst_windows]
        mean_burst_s = sum(durations) / len(durations)
        max_factor = max(
            (w.peak_qps / qps_mean) if qps_mean > 0 else 1.0
            for w in burst_windows
        )
        # 검출된 burst가 충분히 강하면 arrival.kind=burst로 lock-in
        if max_factor >= 2.0:
            total_burst_s = sum(durations)
            idle_s = max(duration_sec - total_burst_s, 1.0) / max(len(burst_windows), 1)
            return ArrivalSpec(
                kind="burst",
                rate=max(qps_mean, 0.1),
                burst_factor=float(max_factor),
                burst_sec=float(mean_burst_s),
                idle_sec=float(idle_s),
                duration_sec=duration_sec,
            )

    if qps_peak_ratio >= 5.0:
        return ArrivalSpec(
            kind="burst",
            rate=max(qps_mean, 0.1),
            burst_factor=qps_peak_ratio,
            burst_sec=10.0,
            idle_sec=30.0,
            duration_sec=duration_sec,
        )
    if qps_peak_ratio >= 1.5:
        return ArrivalSpec(kind="poisson", rate=max(qps_mean, 0.1), duration_sec=duration_sec)
    return ArrivalSpec(kind="constant", rate=max(qps_mean, 0.1), duration_sec=duration_sec)
