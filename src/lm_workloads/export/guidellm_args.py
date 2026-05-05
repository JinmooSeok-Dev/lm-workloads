"""guidellm exporter — placeholder (W4+).

운영 환경에서 guidellm 동작이 불안정해 1차 우선순위에서 제외.
인터페이스만 노출하여 향후 안정화 후 손쉽게 교체할 수 있게 둔다.
"""

from __future__ import annotations

from ..spec.workload_spec import WorkloadSpec
from .base import ExportResult, SpecExporter


class GuidellmArgsExporter(SpecExporter):
    name = "guidellm"

    def export(self, spec: WorkloadSpec) -> ExportResult:
        raise NotImplementedError(
            "guidellm exporter는 W4+에서 구현. 현재는 aiperf 또는 lmtune 사용을 권장."
        )
