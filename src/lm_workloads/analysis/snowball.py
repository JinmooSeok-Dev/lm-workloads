"""Token snowball 검출 — turn별 input_tokens 선형 회귀.

agent loop / multi-agent 워크로드에서 turn이 늘수록 input_tokens가 누적되는
현상을 정량화한다. 같은 conversation 내에서 turn_idx vs input_tokens의 선형
회귀를 돌려 slope/intercept/r²를 추출한다.

운영 데이터셋에는 여러 conversation이 섞여 있으므로 다음 정책을 따른다:
  - conversation별로 회귀 → 각 conversation이 1 hit
  - 한 spec(클러스터) 단위에서는 hits의 가중 평균 slope/intercept/r² 보고
  - hits가 충분치 않으면 None (snowball 아님)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..spec.workload_spec import TokenSnowballSpec


@dataclass(frozen=True)
class SnowballParams:
    min_turns: int = 3              # 회귀 최소 샘플 수
    slope_threshold: float = 50.0   # 토큰/턴, 이 이상이어야 의미 있는 증가
    r_squared_min: float = 0.5      # 선형성 최소
    p_value_max: float = 0.1        # 통계적 유의성 (느슨)
    min_hit_ratio: float = 0.3      # 전체 conversation 중 hit 비율 임계


@dataclass(frozen=True)
class SnowballHit:
    conversation_id: str
    slope: float
    intercept: float
    r_squared: float
    sampled_turns: int


def detect_snowball(
    df: pd.DataFrame,
    *,
    params: SnowballParams = SnowballParams(),
) -> list[SnowballHit]:
    """conversation_id별 회귀 → SnowballHit 리스트.

    DataFrame은 conversation_id, turn_idx, input_tokens 컬럼을 가져야 한다.
    누락/단일턴은 무시.
    """
    needed = {"conversation_id", "turn_idx", "input_tokens"}
    if df.empty or not needed.issubset(df.columns):
        return []

    hits: list[SnowballHit] = []
    for conv_id, g in df.dropna(subset=["conversation_id", "turn_idx", "input_tokens"]).groupby("conversation_id"):
        g = g.sort_values("turn_idx")
        if len(g) < params.min_turns:
            continue
        x = g["turn_idx"].astype(float).to_numpy()
        y = g["input_tokens"].astype(float).to_numpy()
        if np.std(x) < 1e-9:
            continue

        result = stats.linregress(x, y)
        r2 = float(result.rvalue ** 2)
        if (
            result.slope > params.slope_threshold
            and r2 > params.r_squared_min
            and result.pvalue < params.p_value_max
        ):
            hits.append(
                SnowballHit(
                    conversation_id=str(conv_id),
                    slope=float(result.slope),
                    intercept=float(result.intercept),
                    r_squared=r2,
                    sampled_turns=len(g),
                )
            )
    return hits


def aggregate_snowball(
    hits: list[SnowballHit],
    *,
    total_conversations: int,
    params: SnowballParams = SnowballParams(),
) -> TokenSnowballSpec | None:
    """hits → 1개 TokenSnowballSpec (한 클러스터 대표값).

    hit_ratio < min_hit_ratio 이면 None (이 클러스터는 snowball 아님).
    """
    if not hits or total_conversations == 0:
        return None
    hit_ratio = len(hits) / max(total_conversations, 1)
    if hit_ratio < params.min_hit_ratio:
        return None

    weights = np.array([h.sampled_turns for h in hits], dtype=float)
    slopes = np.array([h.slope for h in hits], dtype=float)
    intercepts = np.array([h.intercept for h in hits], dtype=float)
    r2s = np.array([h.r_squared for h in hits], dtype=float)

    return TokenSnowballSpec(
        slope_tokens_per_turn=float(np.average(slopes, weights=weights)),
        intercept_tokens=float(np.average(intercepts, weights=weights)),
        r_squared=float(np.average(r2s, weights=weights)),
        sampled_turns=int(weights.sum()),
    )


def inter_turn_delay_ms(df: pd.DataFrame) -> list[float]:
    """conversation 내 연속 요청 간 사용자 응답 대기(ms).

    이전 응답 완료(completed_at) → 다음 요청 시작(started_at) 간 차이.
    completed_at 미상이면 e2e_ms로 보정. 음수/이상치는 폐기.
    """
    if df.empty or "conversation_id" not in df.columns:
        return []
    delays: list[float] = []
    for _, g in df.dropna(subset=["conversation_id"]).groupby("conversation_id"):
        g = g.sort_values("started_at")
        if len(g) < 2:
            continue
        starts = pd.to_datetime(g["started_at"]).to_numpy()
        completes = pd.to_datetime(g.get("completed_at", g["started_at"])).fillna(
            pd.to_datetime(g["started_at"])
        ).to_numpy()
        for i in range(1, len(g)):
            delta_sec = (starts[i] - completes[i - 1]) / np.timedelta64(1, "s")
            ms = float(delta_sec * 1000.0)
            if ms >= 0 and ms < 24 * 3600 * 1000:  # 1일 이상은 noise
                delays.append(ms)
    return delays
