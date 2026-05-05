"""SpecExporter ABC + 변환 손실 보고용 ConversionWarning."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..spec.workload_spec import WorkloadSpec


@dataclass(frozen=True)
class ConversionWarning:
    field: str
    reason: str
    preserved_in: str | None = None


@dataclass
class ExportResult:
    """Exporter 산출물 — 텍스트(YAML/CLI args), 구조화 dict, 변환 손실 목록."""

    text: str                                    # 사람이 보는 형태 (YAML 또는 args string)
    payload: Any                                 # 구조화된 dict / list
    warnings: list[ConversionWarning] = field(default_factory=list)


class SpecExporter(ABC):
    """WorkloadSpec → 외부 포맷 변환 추상.

    구현체는 WorkloadSpec의 어떤 필드를 어떻게 변환하는지 결정한다.
    표현 불가능한 정보는 ConversionWarning으로 보고하고 ``payload``의
    ``runner_overrides.lmtune_extensions`` 등 escape hatch에 보존한다.
    """

    name: str

    @abstractmethod
    def export(self, spec: WorkloadSpec) -> ExportResult: ...
