"""SemanticClusterDiscoverer — prompt 임베딩 기반 비지도 케이스 발견 (W7+).

기존 ``KMeansDiscoverer``는 per-window 통계 피처(qps_peak_ratio, log_input_p90 등)
공간에서 클러스터링한다. 본 모듈은 보완적으로 *per-request prompt 임베딩* 공간에서
의미 기반 클러스터를 찾는다 — 토큰 길이는 비슷하지만 의도가 다른 워크로드(예: code-completion
vs short-chat)를 분리하는 데 유용.

흐름:
  store.query_embedding_matrix() ──► (N, dim) float32
  store.query_requests()         ──► token meta (input_tokens, output_tokens, conv_id)
                                       │
                                       ▼
                  L2 norm 후 KMeans(silhouette 자동 K)
                                       │
                                       ▼
              cluster별 token 통계 + 임베딩 centroid → WorkloadCase

본 discoverer는 per-window discoverer와 ABC를 공유하지 않는다 (입력 형태가 다름).
대신 ``DiscoveryReport`` 산출 형식을 동일하게 유지해 promotion 파이프라인을 재사용.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from ..spec.catalog import TokenRange, WorkloadCase, append_discovered_case
from .cluster_discovery import ClusterStats, DiscoveryReport


@dataclass(frozen=True)
class SemanticDiscoveryConfig:
    """SemanticClusterDiscoverer 하이퍼파라미터."""

    k_range: tuple[int, int] | None = None      # 시도할 K 범위. None이면 (2, min(8, n//5))
    min_samples: int = 10
    min_cluster_size: int = 3
    random_state: int = 42
    persist_discovered: bool = True              # discovered.jsonl에 자동 append


class SemanticClusterDiscoverer:
    """prompt 임베딩 + token meta 결합 KMeans.

    Parameters
    ----------
    config : 하이퍼파라미터 묶음.
    """

    name: ClassVar[str] = "semantic-kmeans"

    def __init__(self, config: SemanticDiscoveryConfig | None = None) -> None:
        self.config = config or SemanticDiscoveryConfig()

    def discover(
        self,
        *,
        req_ids: list[str],
        embeddings: np.ndarray,
        requests_df: pd.DataFrame,
        run_id: str,
    ) -> DiscoveryReport:
        """임베딩 + 요청 메타 → DiscoveryReport.

        ``requests_df``는 ``req_id`` 컬럼을 가져야 한다. 임베딩과 join 후 클러스터별
        token 통계를 산출한다.
        """
        cfg = self.config
        n = embeddings.shape[0]
        if n < cfg.min_samples or embeddings.size == 0:
            return DiscoveryReport(
                run_id=run_id,
                n_clusters=0,
                n_samples_total=n,
                n_samples_used=0,
                silhouette_overall=None,
                cluster_stats=(),
                cases=(),
            )

        # L2 정규화 (이미 HashEmbedder는 norm='l2' 적용했지만 다른 embedder도 안전하게)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X = embeddings / norms

        k_lo, k_hi = cfg.k_range or (2, min(8, max(2, n // 5)))
        if k_lo >= k_hi:
            k_hi = k_lo + 1

        best_k, best_score, best_labels = None, -1.0, None
        for k in range(k_lo, k_hi + 1):
            if k >= n:
                break
            model = KMeans(n_clusters=k, n_init=10, random_state=cfg.random_state)
            labels = model.fit_predict(X)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(X, labels))
            if score > best_score:
                best_k, best_score, best_labels = k, score, labels

        if best_labels is None:
            return DiscoveryReport(
                run_id=run_id,
                n_clusters=0,
                n_samples_total=n,
                n_samples_used=n,
                silhouette_overall=None,
                cluster_stats=(),
                cases=(),
            )

        # join: req_id ↔ cluster label ↔ token meta
        labels_df = pd.DataFrame({"req_id": req_ids, "_cluster": best_labels})
        joined = labels_df.merge(requests_df, on="req_id", how="left")

        cluster_stats: list[ClusterStats] = []
        cases: list[WorkloadCase] = []
        for cid in sorted(set(best_labels)):
            sub = joined[joined["_cluster"] == cid]
            if len(sub) < cfg.min_cluster_size:
                continue
            in_p50 = float(np.nanpercentile(sub["input_tokens"].dropna(), 50)) if sub["input_tokens"].notna().any() else 0.0
            in_p90 = float(np.nanpercentile(sub["input_tokens"].dropna(), 90)) if sub["input_tokens"].notna().any() else 0.0
            out_p50 = float(np.nanpercentile(sub["output_tokens"].dropna(), 50)) if sub["output_tokens"].notna().any() else 0.0
            out_p90 = float(np.nanpercentile(sub["output_tokens"].dropna(), 90)) if sub["output_tokens"].notna().any() else 0.0
            multi_turn_share = (
                float(sub["conversation_id"].notna().mean())
                if "conversation_id" in sub.columns
                else 0.0
            )

            stats = ClusterStats(
                cluster_id=int(cid),
                sample_count=int(len(sub)),
                feature_means={
                    "input_p50": in_p50,
                    "input_p90": in_p90,
                    "output_p50": out_p50,
                    "output_p90": out_p90,
                    "multi_turn_share": multi_turn_share,
                },
                feature_stds={},
                silhouette=best_score,
            )
            cluster_stats.append(stats)
            cases.append(_build_semantic_case(stats, run_id=run_id))

        report = DiscoveryReport(
            run_id=run_id,
            n_clusters=int(best_k or 0),
            n_samples_total=n,
            n_samples_used=n,
            silhouette_overall=best_score,
            cluster_stats=tuple(cluster_stats),
            cases=tuple(cases),
        )

        if cfg.persist_discovered:
            for case in cases:
                append_discovered_case(case)

        return report


def _build_semantic_case(stats: ClusterStats, *, run_id: str) -> WorkloadCase:
    """semantic cluster → discovered WorkloadCase.

    naming은 KMeansDiscoverer와 충돌하지 않도록 ``semantic-`` prefix.
    """
    means = stats.feature_means
    in_p50, in_p90 = means.get("input_p50", 0.0), means.get("input_p90", 0.0)
    out_p50, out_p90 = means.get("output_p50", 0.0), means.get("output_p90", 0.0)
    multi_share = means.get("multi_turn_share", 0.0)

    multi_turn = multi_share >= 0.4

    if out_p90 <= 100 and not multi_turn:
        category, stage = "autocomplete", 1
    elif multi_turn and out_p90 >= 1500:
        category, stage = "agent", 3
    elif multi_turn:
        category, stage = "chat", 2
    elif out_p90 >= 4000:
        category, stage = "reasoning", 3
    elif in_p90 >= 8000:
        category, stage = "rag", 2
    else:
        category, stage = "chat", 2

    case_id = f"discovered.semantic.{run_id}.cluster-{stats.cluster_id:02d}"
    return WorkloadCase(
        id=case_id,
        group="discovered",
        name=f"Semantic cluster #{stats.cluster_id} (run {run_id})",
        description=(
            f"Auto-discovered by SemanticClusterDiscoverer. samples={stats.sample_count}, "
            + (f"silhouette={stats.silhouette:.3f}" if stats.silhouette is not None else "silhouette=n/a")
        ),
        category=category,
        stage=stage,
        multi_turn=bool(multi_turn),
        typical_turns=(2, 5) if multi_turn else None,
        input_tokens=TokenRange(
            typical_min=int(max(0, in_p50 // 2)),
            typical_max=int(in_p90 * 1.5),
            p90_hint=int(in_p90),
        ),
        output_tokens=TokenRange(
            typical_min=int(max(0, out_p50 // 2)),
            typical_max=int(out_p90 * 1.5),
            p90_hint=int(out_p90),
        ),
        typical_role="unknown",
        arrival_hint="poisson",
        tags=("discovered", "semantic"),
        source="discovered",
        confidence=float(stats.silhouette) if stats.silhouette is not None else 0.5,
        discovered_run_id=f"semantic-{run_id}",
    )
