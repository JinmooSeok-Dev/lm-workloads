"""BurstDetector — QPS 시계열에서 burst 윈도우 검출.

알고리즘: rolling z-score
  - QPS를 1초 단위로 resample
  - rolling window(기본 60s)에서 mean/std 계산
  - z = (qps - mean) / std 가 threshold(기본 3.0)를 초과하는 연속 구간을 burst로 묶음

설계 메모:
  - sigma=0 floor (constant 트래픽에서 z 발산 방지)
  - 운영 초기 시즌성 불명확 → STL은 plug-point만 마련, 기본은 z-score
  - 결과는 BurstWindow 리스트 (start/end/peak_qps/factor)
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ..spec.workload_spec import BurstWindow


@dataclass(frozen=True)
class BurstParams:
    window_sec: int = 60       # rolling window
    z_threshold: float = 3.0   # burst로 인정할 z-score
    min_burst_sec: int = 2     # 너무 짧은 spike(<2s)는 노이즈로 간주
    sigma_floor: float = 1e-6  # std=0 가드


def detect_bursts(
    timestamps: Iterable[datetime] | pd.Series,
    *,
    params: BurstParams = BurstParams(),
) -> list[BurstWindow]:
    """타임스탬프 시퀀스 → BurstWindow 리스트.

    빈 입력 / 너무 적은 샘플(<window*2) 이면 빈 리스트 반환 (signal 부족).
    """
    ts = pd.to_datetime(pd.Series(list(timestamps)) if not isinstance(timestamps, pd.Series) else timestamps)
    ts = ts.dropna().sort_values().reset_index(drop=True)
    if len(ts) < params.window_sec * 2:
        return []

    # 1초 단위 QPS
    counts = ts.dt.floor("1s").value_counts().sort_index()
    full_idx = pd.date_range(counts.index.min(), counts.index.max(), freq="1s")
    qps = counts.reindex(full_idx, fill_value=0).astype(float)

    rolling = qps.rolling(window=params.window_sec, min_periods=params.window_sec // 2)
    mu = rolling.mean()
    sigma = rolling.std().clip(lower=params.sigma_floor)
    z = (qps - mu) / sigma

    is_burst = (z > params.z_threshold).fillna(False).to_numpy()
    if not is_burst.any():
        return []

    # 연속 True 구간 추출
    bursts: list[BurstWindow] = []
    in_burst = False
    start_idx = 0
    z_arr = z.to_numpy()
    for i, flag in enumerate(is_burst):
        if flag and not in_burst:
            start_idx = i
            in_burst = True
        elif not flag and in_burst:
            _emit_window(qps, z_arr, full_idx, start_idx, i - 1, params, bursts)
            in_burst = False
    if in_burst:
        _emit_window(qps, z_arr, full_idx, start_idx, len(is_burst) - 1, params, bursts)

    return bursts


def _emit_window(
    qps: pd.Series,
    z_arr: np.ndarray,
    idx: pd.DatetimeIndex,
    start: int,
    end: int,
    params: BurstParams,
    out: list[BurstWindow],
) -> None:
    duration_sec = end - start + 1
    if duration_sec < params.min_burst_sec:
        return
    seg = qps.iloc[start : end + 1]
    peak_qps = float(seg.max())
    peak_z = float(np.nanmax(z_arr[start : end + 1]))
    out.append(
        BurstWindow(
            start=idx[start].to_pydatetime(),
            end=(idx[end] + timedelta(seconds=1)).to_pydatetime(),
            peak_qps=peak_qps,
            peak_z=peak_z,
        )
    )


def detect_bursts_from_df(
    df: pd.DataFrame,
    *,
    ts_column: str = "started_at",
    params: BurstParams = BurstParams(),
) -> list[BurstWindow]:
    """DataFrame 편의 wrapper. ts_column이 없거나 비면 빈 리스트."""
    if df.empty or ts_column not in df.columns:
        return []
    return detect_bursts(df[ts_column], params=params)


def burst_arrival_summary(windows: list[BurstWindow]) -> dict[str, float]:
    """burst 윈도우 요약 — ArrivalSpec 결정 보조.

    반환 키:
      max_peak_qps : 가장 강한 burst의 peak qps
      max_peak_z   : 가장 강한 burst의 peak z-score
      total_sec    : burst 구간 총 길이 합
      mean_burst_s : 평균 burst 지속 시간
    """
    if not windows:
        return {"max_peak_qps": 0.0, "max_peak_z": 0.0, "total_sec": 0.0, "mean_burst_s": 0.0}
    durations = [(w.end - w.start).total_seconds() for w in windows]
    return {
        "max_peak_qps": float(max(w.peak_qps for w in windows)),
        "max_peak_z": float(max((w.peak_z or 0.0) for w in windows)),
        "total_sec": float(sum(durations)),
        "mean_burst_s": float(np.mean(durations)),
    }
