"""Hybrid 분류 — supervised(카탈로그 매칭) + unsupervised(클러스터링) 결합.

흐름:

  per_window_features(df) ──┬─► SupervisedClassifier (카탈로그 매칭)
                             │      ├─ matched   → MatchedWindow (curated case_id 부여)
                             │      └─ unmatched → 잔여 잔여 데이터로 누적
                             │
                             └─► UnsupervisedDiscoverer (잔여만)
                                       │
                                       └─► DiscoveredCase × N → discovered store

운영 단계별 권장:
  W1 초기: supervised 위주, unsupervised는 진단 모드로 잔여 통계만.
  W2~  : supervised + unsupervised 병행. discovered case로 카탈로그 자동 보강 제안.
  W4~  : 사람의 promote 결정으로 curated 갱신, supervised 룰도 자동 보정.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..spec.catalog import CatalogRegistry, WorkloadCase
from .cluster_discovery import (
    CaseDiscoverer,
    DiscoveryReport,
    KMeansDiscoverer,
    utc_run_id,
)


@dataclass(frozen=True)
class WindowMatch:
    """1개 윈도우의 분류 결과."""

    window_id: str
    matched: bool
    case_id: str | None
    case_source: str | None        # "curated" | "discovered" | None
    match_score: float             # 0~1, 룰/거리 기반
    rationale: list[str]


@dataclass(frozen=True)
class HybridReport:
    matches: tuple[WindowMatch, ...]
    discovery: DiscoveryReport | None
    matched_count: int
    discovered_count: int
    total_windows: int


# ────────────────────────────────────────────────────────────────────────────
# Supervised: 카탈로그 매칭
# ────────────────────────────────────────────────────────────────────────────

class SupervisedClassifier:
    """카탈로그 케이스의 input/output 토큰 범위 + multi_turn 일치도로 매칭.

    매칭 score:
      input_in_range * 0.35 + output_in_range * 0.35 +
      multi_turn_match * 0.20 + arrival_match * 0.10
    임계 ``match_threshold`` 이상이면 matched.
    """

    def __init__(
        self,
        registry: CatalogRegistry,
        *,
        match_threshold: float = 0.7,
    ) -> None:
        self.registry = registry
        self.match_threshold = match_threshold

    def classify_window(self, row: pd.Series) -> WindowMatch:
        in_p90 = float(np.expm1(row.get("log_input_p90", 0.0)))
        out_p90 = float(np.expm1(row.get("log_output_p90", 0.0)))
        multi_share = float(row.get("multi_turn_share", 0.0))
        turn_p90 = float(row.get("turn_count_p90", 1.0))
        is_multi_turn = (multi_share >= 0.4) or (turn_p90 >= 2.0)
        qps_peak_ratio = float(row.get("qps_peak_ratio", 1.0))

        best: tuple[float, WorkloadCase | None, list[str]] = (0.0, None, [])

        for case in self.registry.all():
            score, why = _score_against_case(
                case,
                in_p90=in_p90,
                out_p90=out_p90,
                is_multi_turn=is_multi_turn,
                qps_peak_ratio=qps_peak_ratio,
            )
            if score > best[0]:
                best = (score, case, why)

        score, case, why = best
        if case is None or score < self.match_threshold:
            return WindowMatch(
                window_id=str(row.get("window_id", "")),
                matched=False,
                case_id=None,
                case_source=None,
                match_score=score,
                rationale=why or ["no case crossed threshold"],
            )
        return WindowMatch(
            window_id=str(row.get("window_id", "")),
            matched=True,
            case_id=case.id,
            case_source=case.source,
            match_score=score,
            rationale=why,
        )

    def classify(self, window_features: pd.DataFrame) -> list[WindowMatch]:
        return [self.classify_window(r) for _, r in window_features.iterrows()]


def _score_against_case(
    case: WorkloadCase,
    *,
    in_p90: float,
    out_p90: float,
    is_multi_turn: bool,
    qps_peak_ratio: float,
) -> tuple[float, list[str]]:
    why: list[str] = []
    score = 0.0

    in_range = (case.input_tokens.typical_min, case.input_tokens.typical_max)
    out_range = (case.output_tokens.typical_min, case.output_tokens.typical_max)

    if in_range[0] <= in_p90 <= in_range[1]:
        score += 0.35
        why.append(f"input p90={in_p90:.0f} ∈ {in_range}")
    elif _within_factor(in_p90, in_range, factor=1.5):
        score += 0.20
        why.append(f"input p90={in_p90:.0f} ≈ {in_range} (loose)")

    if out_range[1] == 0:
        if out_p90 <= 5:
            score += 0.35
            why.append("output ≈ 0 (embedding-like)")
    elif out_range[0] <= out_p90 <= out_range[1]:
        score += 0.35
        why.append(f"output p90={out_p90:.0f} ∈ {out_range}")
    elif _within_factor(out_p90, out_range, factor=1.5):
        score += 0.20
        why.append(f"output p90={out_p90:.0f} ≈ {out_range} (loose)")

    if case.multi_turn == is_multi_turn:
        score += 0.20
        why.append(f"multi_turn match ({is_multi_turn})")

    arrival_match = (
        (case.arrival_hint == "constant" and qps_peak_ratio < 1.5)
        or (case.arrival_hint == "poisson" and 1.5 <= qps_peak_ratio < 5.0)
        or (case.arrival_hint in {"burst", "diurnal"} and qps_peak_ratio >= 5.0)
    )
    if arrival_match:
        score += 0.10
        why.append(f"arrival {case.arrival_hint} match (peak_ratio={qps_peak_ratio:.2f})")

    return score, why


def _within_factor(value: float, rng: tuple[int, int], *, factor: float) -> bool:
    lo, hi = rng
    return (lo / factor) <= value <= (hi * factor)


# ────────────────────────────────────────────────────────────────────────────
# Hybrid orchestration
# ────────────────────────────────────────────────────────────────────────────

class HybridClassifier:
    def __init__(
        self,
        registry: CatalogRegistry,
        *,
        discoverer: CaseDiscoverer | None = None,
        match_threshold: float = 0.7,
        run_unsupervised_on_unmatched: bool = True,
    ) -> None:
        self.registry = registry
        self.supervised = SupervisedClassifier(registry, match_threshold=match_threshold)
        self.discoverer = discoverer or KMeansDiscoverer()
        self.run_unsupervised_on_unmatched = run_unsupervised_on_unmatched

    def run(self, window_features: pd.DataFrame) -> HybridReport:
        if window_features.empty:
            return HybridReport((), None, 0, 0, 0)

        matches = self.supervised.classify(window_features)
        matched = [m for m in matches if m.matched]
        unmatched = [m for m in matches if not m.matched]

        report: DiscoveryReport | None = None
        discovered_count = 0
        if self.run_unsupervised_on_unmatched and unmatched:
            ids = {m.window_id for m in unmatched}
            residual = window_features[window_features["window_id"].isin(ids)].copy()
            report = self.discoverer.discover(residual, run_id=utc_run_id(), registry=self.registry)
            discovered_count = len(report.cases)

        return HybridReport(
            matches=tuple(matches),
            discovery=report,
            matched_count=len(matched),
            discovered_count=discovered_count,
            total_windows=len(window_features),
        )
