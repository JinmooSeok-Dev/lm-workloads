"""BurstDetector 단위 테스트."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from lm_workloads.analysis.burst import (
    BurstParams,
    burst_arrival_summary,
    detect_bursts,
    detect_bursts_from_df,
)


def _ts_seq(rates: list[tuple[int, int]], start: datetime) -> list[datetime]:
    """rates = [(qps, duration_sec), ...] → 균일 분포로 timestamp list 생성."""
    out: list[datetime] = []
    cur = start
    for qps, dur in rates:
        for _ in range(dur):
            for j in range(qps):
                out.append(cur + timedelta(seconds=0, microseconds=int(1_000_000 * j / max(qps, 1))))
            cur += timedelta(seconds=1)
    return out


def test_constant_traffic_no_burst() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts = _ts_seq([(2, 200)], start)  # 2 qps × 200s
    bursts = detect_bursts(ts, params=BurstParams(window_sec=30, z_threshold=3.0))
    assert bursts == []


def test_burst_detection_finds_spike() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # 2 qps baseline 200s → 50 qps spike 5s → 2 qps 60s
    ts = _ts_seq([(2, 200), (50, 5), (2, 60)], start)
    bursts = detect_bursts(ts, params=BurstParams(window_sec=30, z_threshold=3.0))
    assert len(bursts) >= 1
    # peak_qps가 50 근처여야 함 (1초 단위 resample)
    assert max(b.peak_qps for b in bursts) >= 30
    # peak_z가 임계값 이상
    assert max(b.peak_z or 0 for b in bursts) >= 3.0


def test_short_spike_filtered_by_min_burst_sec() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts = _ts_seq([(2, 200), (50, 1), (2, 60)], start)
    # min_burst_sec=2이면 1초 spike는 무시
    bursts = detect_bursts(
        ts,
        params=BurstParams(window_sec=30, z_threshold=3.0, min_burst_sec=3),
    )
    assert bursts == []


def test_too_few_samples_returns_empty() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts = [start + timedelta(seconds=i) for i in range(5)]
    bursts = detect_bursts(ts, params=BurstParams(window_sec=60))
    assert bursts == []


def test_summary_helper() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts = _ts_seq([(2, 200), (50, 5), (2, 60)], start)
    bursts = detect_bursts(ts, params=BurstParams(window_sec=30, z_threshold=3.0))
    summary = burst_arrival_summary(bursts)
    assert summary["max_peak_qps"] >= 30
    assert summary["total_sec"] >= 1
    assert summary["mean_burst_s"] >= 1


def test_detect_from_df_handles_empty() -> None:
    assert detect_bursts_from_df(pd.DataFrame()) == []
    assert detect_bursts_from_df(pd.DataFrame({"x": [1, 2]})) == []  # ts column missing


def test_arrival_kind_burst_when_burst_detected() -> None:
    """e2e: detect → select_arrival 이 kind=burst를 선택하는지."""
    from lm_workloads.synth.arrival import select_arrival

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts = _ts_seq([(2, 200), (50, 5), (2, 60)], start)
    bursts = detect_bursts(ts, params=BurstParams(window_sec=30, z_threshold=3.0))
    arrival = select_arrival(qps_mean=2.5, qps_peak_ratio=1.0, burst_windows=bursts)
    assert arrival.kind == "burst"
    assert arrival.burst_factor and arrival.burst_factor >= 2.0


def test_arrival_kind_constant_without_burst() -> None:
    from lm_workloads.synth.arrival import select_arrival

    arrival = select_arrival(qps_mean=2.0, qps_peak_ratio=1.0, burst_windows=[])
    assert arrival.kind == "constant"
