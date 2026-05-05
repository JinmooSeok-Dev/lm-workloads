"""요청 단위 데이터 → 워크로드 feature vector.

비지도 클러스터링과 룰 기반 분류 모두 같은 feature 공간을 사용하도록 일원화.
정규화는 호출 측(StandardScaler 등)에서 수행한다.

핵심 feature:
  log_input_tokens, log_output_tokens : token 길이는 long-tail이라 log 변환
  io_ratio                            : output/input 비율 (workload 성격 강한 지표)
  log_iat_ms                          : inter-arrival time
  turn_count                          : 대화당 턴 수 (단일 턴은 1)
  multi_turn_share                    : 그룹 단위 multi-turn 비율 (집계 시)
  cached_ratio                        : prefix cache hit
  has_tool_call                       : tool/function-call 비율
  output_long_tail                    : output_p99 / output_p50 (long-tail 강도)

집계 단위는 두 가지:
  per_request : DataFrame row 단위 (분류기 학습/추론 시 raw 클러스터링)
  per_window  : 시간 윈도우 + group_by 키 단위 집계 (cluster discovery 시)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# 클러스터링에 사용되는 표준 feature 컬럼명 (순서 고정).
PER_REQUEST_FEATURES: tuple[str, ...] = (
    "log_input_tokens",
    "log_output_tokens",
    "io_ratio",
    "log_iat_ms",
    "turn_idx",
    "cached_ratio",
)

PER_WINDOW_FEATURES: tuple[str, ...] = (
    "log_input_p50",
    "log_input_p90",
    "log_output_p50",
    "log_output_p90",
    "io_ratio_p50",
    "log_iat_p50_ms",
    "turn_count_p90",
    "multi_turn_share",
    "cached_ratio_mean",
    "output_long_tail_ratio",
    "qps_mean",
    "qps_peak_ratio",
)


def _safe_log1p(x: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.where(arr > 0, arr, 0.0)
    return np.log1p(arr)


def per_request_features(df: pd.DataFrame) -> pd.DataFrame:
    """요청 단위 DataFrame → feature DataFrame (행:요청, 열:feature)."""
    out = pd.DataFrame(index=df.index)
    out["log_input_tokens"] = _safe_log1p(df["input_tokens"].fillna(0))
    out["log_output_tokens"] = _safe_log1p(df["output_tokens"].fillna(0))
    out["io_ratio"] = (df["output_tokens"].fillna(0) / df["input_tokens"].clip(lower=1)).fillna(0)

    # 동일 endpoint/source 내 inter-arrival
    if "started_at" in df:
        sorted_ts = pd.to_datetime(df["started_at"]).sort_values()
        iat_sec = sorted_ts.diff().dt.total_seconds().reindex(df.index).fillna(0)
        out["log_iat_ms"] = _safe_log1p(iat_sec * 1000)
    else:
        out["log_iat_ms"] = 0.0

    out["turn_idx"] = df.get("turn_idx", pd.Series(0, index=df.index)).fillna(0).astype(int)

    if "cached_tokens" in df and df["cached_tokens"].notna().any():
        out["cached_ratio"] = (df["cached_tokens"].fillna(0) / df["input_tokens"].clip(lower=1)).clip(0, 1)
    else:
        out["cached_ratio"] = 0.0

    return out


@dataclass(frozen=True)
class WindowFeatureRow:
    """집계된 윈도우 1행. cluster discovery 입력."""

    window_id: str
    request_count: int
    features: dict[str, float]


def per_window_features(
    df: pd.DataFrame,
    *,
    window: str = "1min",
    group_by: tuple[str, ...] = ("model", "source_endpoint"),
    min_samples: int = 5,
) -> pd.DataFrame:
    """시간 윈도우 + group_by 키 단위로 feature 집계.

    Returns
    -------
    DataFrame: index=(window_start, *group_by), 컬럼=PER_WINDOW_FEATURES + meta
    """
    if df.empty:
        return pd.DataFrame(columns=list(PER_WINDOW_FEATURES) + ["window_id", "request_count"])

    df = df.copy()
    df["started_at"] = pd.to_datetime(df["started_at"])
    df = df.set_index("started_at").sort_index()

    # 컬럼이 존재하더라도 모두 NaN이면 group_by에서 제외 (W5: tenant/route 옵셔널)
    actual_group_by = [
        g for g in group_by if g in df.columns and df[g].notna().any()
    ]
    grouper = [pd.Grouper(freq=window)] + actual_group_by

    rows: list[dict] = []
    for keys, g in df.groupby(grouper):
        if isinstance(keys, tuple):
            window_start = keys[0]
            grp_keys = keys[1:]
        else:
            window_start = keys
            grp_keys = ()

        if len(g) < min_samples:
            continue

        input_t = g["input_tokens"].dropna().astype(float)
        output_t = g["output_tokens"].dropna().astype(float)
        if input_t.empty or output_t.empty:
            continue

        in_p50, in_p90 = float(input_t.quantile(0.5)), float(input_t.quantile(0.9))
        out_p50, out_p90, out_p99 = (
            float(output_t.quantile(0.5)),
            float(output_t.quantile(0.9)),
            float(output_t.quantile(0.99)),
        )
        io_ratio_p50 = float((output_t / input_t.clip(lower=1)).quantile(0.5))

        ts_sec = g.index.to_series().diff().dt.total_seconds().dropna()
        iat_p50 = float(ts_sec.quantile(0.5)) if not ts_sec.empty else 0.0

        turn_count = (
            g.groupby("conversation_id").size() if "conversation_id" in g and g["conversation_id"].notna().any() else None
        )
        if turn_count is not None and not turn_count.empty:
            turn_p90 = float(turn_count.quantile(0.9))
            multi_share = float((turn_count >= 2).mean())
        else:
            turn_p90, multi_share = 1.0, 0.0

        cached_ratio = (
            float((g["cached_tokens"].fillna(0) / g["input_tokens"].clip(lower=1)).mean())
            if "cached_tokens" in g
            else 0.0
        )

        long_tail = out_p99 / max(out_p50, 1.0)

        # qps 통계
        elapsed_sec = max((g.index.max() - g.index.min()).total_seconds(), 1.0)
        qps_mean = len(g) / elapsed_sec
        per_sec = g.resample("1s").size()
        qps_peak_ratio = float(per_sec.max() / qps_mean) if qps_mean > 0 else 1.0

        row = {
            "window_start": window_start,
            "log_input_p50": float(np.log1p(in_p50)),
            "log_input_p90": float(np.log1p(in_p90)),
            "log_output_p50": float(np.log1p(out_p50)),
            "log_output_p90": float(np.log1p(out_p90)),
            "io_ratio_p50": io_ratio_p50,
            "log_iat_p50_ms": float(np.log1p(iat_p50 * 1000)),
            "turn_count_p90": turn_p90,
            "multi_turn_share": multi_share,
            "cached_ratio_mean": cached_ratio,
            "output_long_tail_ratio": long_tail,
            "qps_mean": qps_mean,
            "qps_peak_ratio": qps_peak_ratio,
            "request_count": len(g),
            "window_id": f"{window_start.isoformat()}::{':'.join(map(str, grp_keys))}" if grp_keys
            else window_start.isoformat(),
        }
        for k, v in zip(actual_group_by, grp_keys, strict=False):
            row[k] = v
        rows.append(row)

    return pd.DataFrame(rows)
