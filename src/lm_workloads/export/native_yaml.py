"""WorkloadSpec → native YAML."""

from __future__ import annotations

import yaml

from ..spec.workload_spec import WorkloadSpec
from .base import ExportResult, SpecExporter


class NativeYamlExporter(SpecExporter):
    name = "native"

    def export(self, spec: WorkloadSpec) -> ExportResult:
        payload = spec.model_dump(mode="json")
        text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
        return ExportResult(text=text, payload=payload, warnings=[])
