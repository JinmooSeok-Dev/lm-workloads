"""Categorizer ABC + Hybrid 구현체.

ABC는 단일 메서드: ``categorize(df_requests) -> list[WorkloadCluster]``.

기본 구현 ``HybridCategorizer``는 이미 작성된 supervised + unsupervised 결합기를
WorkloadCluster 형태로 포장한다. 다른 구현체(룰만, 비지도만, ML 모델 등)도 동일
인터페이스로 swap 가능하다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ..spec.catalog import CatalogRegistry, default_registry
from .cluster import WorkloadCluster
from .features import per_window_features
from .hybrid import HybridClassifier, HybridReport


class Categorizer(ABC):
    """워크로드 분류기 추상."""

    @abstractmethod
    def categorize(self, df_requests: pd.DataFrame) -> list[WorkloadCluster]: ...


class HybridCategorizer(Categorizer):
    """카탈로그 매칭(supervised) + 잔여 클러스터링(unsupervised) 결합."""

    def __init__(
        self,
        registry: CatalogRegistry | None = None,
        *,
        window: str = "10min",
        match_threshold: float = 0.7,
    ) -> None:
        self.registry = registry or default_registry()
        self.window = window
        self.classifier = HybridClassifier(
            self.registry,
            match_threshold=match_threshold,
        )

    def categorize(self, df_requests: pd.DataFrame) -> list[WorkloadCluster]:
        if df_requests.empty:
            return []

        # 윈도우 feature 집계
        wf = per_window_features(df_requests, window=self.window)
        if wf.empty:
            return []

        # supervised + unsupervised 분류
        report: HybridReport = self.classifier.run(wf)

        # WorkloadCluster로 변환
        clusters: list[WorkloadCluster] = []
        wf_indexed = wf.set_index("window_id")

        # 1) supervised로 매칭된 윈도우
        for match in report.matches:
            if not match.matched:
                continue
            try:
                row = wf_indexed.loc[match.window_id]
            except KeyError:
                continue
            clusters.append(_row_to_cluster(row, match.window_id, match.case_id, match.case_source, match.match_score, match.rationale))

        # 2) 비지도로 발견된 케이스 — discovered case 1개당 1 cluster
        if report.discovery is not None:
            for case in report.discovery.cases:
                # discovered case가 잔여 윈도우 평균을 대표하므로, run 단위로 cluster 1개
                rationale = [f"unsupervised cluster (silhouette={case.confidence:.2f})"]
                clusters.append(WorkloadCluster(
                    cluster_id=case.id,
                    window_id=case.id,
                    captured_from=df_requests["started_at"].min(),
                    captured_to=df_requests["started_at"].max(),
                    request_count=int(df_requests.shape[0]),
                    case_id=case.id,
                    case_source="discovered",
                    match_score=float(case.confidence),
                    rationale=rationale,
                    features={},
                    input_tokens_p50=float(case.input_tokens.p90_hint or 0) / 2,
                    input_tokens_p90=float(case.input_tokens.p90_hint or 0),
                    output_tokens_p50=float(case.output_tokens.p90_hint or 0) / 2,
                    output_tokens_p90=float(case.output_tokens.p90_hint or 0),
                    multi_turn_share=1.0 if case.multi_turn else 0.0,
                    turn_count_p90=float(case.typical_turns[1]) if case.typical_turns else 1.0,
                ))

        return clusters


def _row_to_cluster(row: pd.Series, window_id: str, case_id: str | None, case_source: str | None, score: float, rationale: list[str]) -> WorkloadCluster:
    return WorkloadCluster(
        cluster_id=f"{window_id}::{case_id or 'unmatched'}",
        window_id=window_id,
        captured_from=pd.Timestamp(row.name if isinstance(row.name, pd.Timestamp) else row.get("window_start", pd.Timestamp.now(tz="UTC"))).to_pydatetime(),
        captured_to=pd.Timestamp(row.name if isinstance(row.name, pd.Timestamp) else row.get("window_start", pd.Timestamp.now(tz="UTC"))).to_pydatetime(),
        request_count=int(row.get("request_count", 0)),
        case_id=case_id,
        case_source=case_source or "unmatched",
        match_score=float(score),
        rationale=list(rationale),
        features={k: float(v) for k, v in row.items() if isinstance(v, (int, float, np.floating, np.integer))},
        input_tokens_p50=float(np.expm1(row.get("log_input_p50", 0.0))),
        input_tokens_p90=float(np.expm1(row.get("log_input_p90", 0.0))),
        output_tokens_p50=float(np.expm1(row.get("log_output_p50", 0.0))),
        output_tokens_p90=float(np.expm1(row.get("log_output_p90", 0.0))),
        qps_mean=float(row.get("qps_mean", 0.0)),
        qps_peak_ratio=float(row.get("qps_peak_ratio", 1.0)),
        multi_turn_share=float(row.get("multi_turn_share", 0.0)),
        turn_count_p90=float(row.get("turn_count_p90", 1.0)),
    )
