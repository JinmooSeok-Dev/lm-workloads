"""SpecExporter ABC.

본 프로젝트는 WorkloadSpec(workloads/v1alpha1) 포맷의 정의/생성까지가 책임이며,
소비 도구별 변환은 소비 측의 책임으로 둔다. Built-in exporter는 native YAML 한
가지만 제공한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..spec.workload_spec import WorkloadSpec


@dataclass
class ExportResult:
    text: str        # 사람이 보는 형태 (YAML 등)
    payload: Any     # 구조화된 dict / list


class SpecExporter(ABC):
    """WorkloadSpec → 외부 표현 변환 추상."""

    name: str

    @abstractmethod
    def export(self, spec: WorkloadSpec) -> ExportResult: ...
