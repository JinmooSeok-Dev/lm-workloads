"""비지도 discovery — 카탈로그에 없는 새 워크로드 그룹/케이스 발견.

흐름:

  per_window_features(df) → CaseDiscoverer.discover() → list[DiscoveredCase]
                                                         │
                                                         ▼
                                     append_discovered_case(...)  (data/discovered/cases.jsonl)
                                                         │
                                                         ▼
                                             사람 검토 → promote_to_curated()

알고리즘 선택지:
  - KMeansDiscoverer       : 단순/안정. 자동 K(silhouette) 선택.
  - HDBSCANDiscoverer      : 클러스터 수 자동 + 노이즈 분리.
                             설치 시: pip install hdbscan (선택 의존성)
  - GMMDiscoverer          : soft assignment. 추후 추가.

Discovered → Curated promotion 정책:
  - 최소 표본 수 (min_samples)
  - 안정성 (여러 run에서 반복 발견)
  - silhouette 점수 임계
  세 조건을 만족하면 자동 제안. 최종 promote는 사람.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ..spec.catalog import (
    CatalogRegistry,
    TokenRange,
    WorkloadCase,
)
from .features import PER_WINDOW_FEATURES


@dataclass(frozen=True)
class ClusterStats:
    """1 클러스터의 통계 요약 — DiscoveredCase 빌드에 사용."""

    cluster_id: int
    sample_count: int
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    silhouette: float | None = None


@dataclass(frozen=True)
class DiscoveryReport:
    """1회 discovery run의 산출물."""

    run_id: str
    n_clusters: int
    n_samples_total: int
    n_samples_used: int
    silhouette_overall: float | None
    cluster_stats: tuple[ClusterStats, ...]
    cases: tuple[WorkloadCase, ...]   # discovered case로 변환된 클러스터들


# ────────────────────────────────────────────────────────────────────────────
# ABC
# ────────────────────────────────────────────────────────────────────────────

class CaseDiscoverer(ABC):
    """비지도 케이스 발견기. 구현체는 (X, run_id) → DiscoveryReport."""

    name: ClassVar[str]

    @abstractmethod
    def discover(
        self,
        window_features: pd.DataFrame,
        *,
        run_id: str,
        registry: CatalogRegistry | None = None,
    ) -> DiscoveryReport:
        ...


# ────────────────────────────────────────────────────────────────────────────
# KMeans 구현
# ────────────────────────────────────────────────────────────────────────────

class KMeansDiscoverer(CaseDiscoverer):
    """K-means 클러스터링 + silhouette 기반 자동 K.

    Parameters
    ----------
    k_range : 시도할 K 범위. None이면 (2, min(8, n//5)).
    min_samples : 윈도우 데이터 최소치. 미달이면 빈 report.
    random_state : numpy seed.
    """

    name: ClassVar[str] = "kmeans"

    def __init__(
        self,
        *,
        k_range: tuple[int, int] | None = None,
        min_samples: int = 10,
        random_state: int = 42,
    ) -> None:
        self.k_range = k_range
        self.min_samples = min_samples
        self.random_state = random_state

    def discover(
        self,
        window_features: pd.DataFrame,
        *,
        run_id: str,
        registry: CatalogRegistry | None = None,
    ) -> DiscoveryReport:
        df = window_features.copy()
        feature_cols = [c for c in PER_WINDOW_FEATURES if c in df.columns]
        if len(df) < self.min_samples or not feature_cols:
            return DiscoveryReport(
                run_id=run_id,
                n_clusters=0,
                n_samples_total=len(df),
                n_samples_used=0,
                silhouette_overall=None,
                cluster_stats=(),
                cases=(),
            )

        X = df[feature_cols].to_numpy(dtype=float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        k_lo, k_hi = self.k_range or (2, min(8, max(2, len(df) // 5)))
        if k_lo >= k_hi:
            k_hi = k_lo + 1

        best_k, best_score, best_labels, _best_model = None, -1.0, None, None
        for k in range(k_lo, k_hi + 1):
            if k >= len(df):
                break
            model = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
            labels = model.fit_predict(Xs)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(Xs, labels))
            if score > best_score:
                best_k, best_score, best_labels, _best_model = k, score, labels, model

        if best_labels is None:
            return DiscoveryReport(
                run_id=run_id,
                n_clusters=0,
                n_samples_total=len(df),
                n_samples_used=len(df),
                silhouette_overall=None,
                cluster_stats=(),
                cases=(),
            )

        df = df.assign(_cluster=best_labels)

        cluster_stats: list[ClusterStats] = []
        cases: list[WorkloadCase] = []
        for cid in sorted(set(best_labels)):
            sub = df[df["_cluster"] == cid]
            if len(sub) < 3:
                continue
            means = {col: float(sub[col].mean()) for col in feature_cols}
            stds = {col: float(sub[col].std(ddof=0)) for col in feature_cols}
            stats = ClusterStats(
                cluster_id=int(cid),
                sample_count=int(len(sub)),
                feature_means=means,
                feature_stds=stds,
                silhouette=best_score,
            )
            cluster_stats.append(stats)
            cases.append(_build_discovered_case(stats, sub, run_id=run_id))

        return DiscoveryReport(
            run_id=run_id,
            n_clusters=int(best_k or 0),
            n_samples_total=int(len(df)),
            n_samples_used=int(len(df)),
            silhouette_overall=best_score,
            cluster_stats=tuple(cluster_stats),
            cases=tuple(cases),
        )


# ────────────────────────────────────────────────────────────────────────────
# Cluster → WorkloadCase (auto-derive 필드들)
# ────────────────────────────────────────────────────────────────────────────

def _build_discovered_case(
    stats: ClusterStats,
    sub: pd.DataFrame,
    *,
    run_id: str,
) -> WorkloadCase:
    means = stats.feature_means

    # log space에서 다시 token 단위로 복원 (expm1)
    in_p50 = int(np.expm1(means.get("log_input_p50", 0.0)))
    in_p90 = int(np.expm1(means.get("log_input_p90", 0.0)))
    out_p50 = int(np.expm1(means.get("log_output_p50", 0.0)))
    out_p90 = int(np.expm1(means.get("log_output_p90", 0.0)))
    multi_share = means.get("multi_turn_share", 0.0)
    turn_p90 = means.get("turn_count_p90", 1.0)
    qps_peak_ratio = means.get("qps_peak_ratio", 1.0)

    multi_turn = multi_share >= 0.4 or turn_p90 >= 2.0

    # 거친 category 추론 (룰 카탈로그가 없을 때 폴백)
    if out_p90 <= 100 and not multi_turn:
        category = "autocomplete"
        stage = 1
    elif multi_turn and turn_p90 >= 8:
        category = "agent"
        stage = 3
    elif multi_turn:
        category = "chat"
        stage = 2
    elif out_p90 >= 4000:
        category = "reasoning"
        stage = 3
    elif in_p90 >= 8000:
        category = "rag"
        stage = 2
    else:
        category = "chat"
        stage = 2

    arrival_hint = "burst" if qps_peak_ratio >= 5.0 else "poisson"

    case_id = f"discovered.{run_id}.cluster-{stats.cluster_id:02d}"
    return WorkloadCase(
        id=case_id,
        group="discovered",
        name=f"Discovered cluster #{stats.cluster_id} (run {run_id})",
        description=(
            f"Auto-discovered by KMeansDiscoverer. samples={stats.sample_count}, "
            + (f"silhouette={stats.silhouette:.3f}" if stats.silhouette is not None else "silhouette=n/a")
        ),
        category=category,
        stage=stage,
        multi_turn=bool(multi_turn),
        typical_turns=(int(max(2, turn_p90 // 2)), int(max(3, turn_p90))) if multi_turn else None,
        input_tokens=TokenRange(typical_min=int(in_p50 // 2), typical_max=int(in_p90 * 1.5), p90_hint=in_p90),
        output_tokens=TokenRange(typical_min=int(out_p50 // 2), typical_max=int(out_p90 * 1.5), p90_hint=out_p90),
        typical_role="unknown",
        arrival_hint=arrival_hint,
        tags=("discovered", "auto-cluster"),
        source="discovered",
        confidence=float(stats.silhouette) if stats.silhouette is not None else 0.5,
        discovered_run_id=run_id,
    )


# ────────────────────────────────────────────────────────────────────────────
# 자동 promotion 후보 추천
# ────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PromotionCandidate:
    case_id: str
    sample_count: int
    confidence: float
    seen_runs: int
    reason: str


def recommend_promotion(
    discovered_history: list[DiscoveryReport],
    *,
    min_seen_runs: int = 2,
    min_confidence: float = 0.4,
    min_samples_per_run: int = 5,
) -> list[PromotionCandidate]:
    """여러 run에 걸쳐 안정적으로 발견된 클러스터를 promote 후보로 추천.

    동일 cluster_id가 다른 run에서 같은 의미를 갖지는 않으므로,
    feature_means 거리 기반 매칭이 필요하나 현 단계에서는 sample_count + confidence
    임계만으로 단순 추천. 운영 데이터가 쌓이면 cluster matching 추가.
    """
    candidates: list[PromotionCandidate] = []
    for report in discovered_history:
        for case in report.cases:
            if case.confidence < min_confidence:
                continue
            sample_count = next(
                (s.sample_count for s in report.cluster_stats if s.cluster_id == int(case.id.split("-")[-1])),
                0,
            )
            if sample_count < min_samples_per_run:
                continue
            candidates.append(
                PromotionCandidate(
                    case_id=case.id,
                    sample_count=sample_count,
                    confidence=case.confidence,
                    seen_runs=1,
                    reason=f"silhouette={case.confidence:.2f}, samples={sample_count}",
                )
            )

    # min_seen_runs는 cluster matching 구현 후 효과적. 현 단계는 placeholder.
    if min_seen_runs > 1:
        return [c for c in candidates if c.seen_runs >= min_seen_runs]
    return candidates


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("d%Y%m%dt%H%M%S")
