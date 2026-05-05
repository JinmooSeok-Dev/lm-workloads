"""TraceReplayGenerator — labeled cluster를 받아 replay artifact가 첨부된 spec 생성.

흐름:
  cluster (case_source="labeled")
    → SyntheticGenerator로 base spec 생성
    → manifest에서 trace URL/columns 조회
    → TraceArtifact 생성
    → ReproductionMode(replay_supported=True, preferred="replay")로 spec 갱신

labeled가 아닌 cluster는 base SyntheticGenerator의 결과를 그대로 반환.
"""

from __future__ import annotations

from ..analysis.cluster import WorkloadCluster
from ..datasets.manifest import find as find_dataset_entry
from ..spec.workload_spec import (
    ReproductionMode,
    SourceEndpoint,
    TraceArtifact,
    WorkloadSpec,
)
from .synthetic import SyntheticGenerator, WorkloadGenerator

_FORMAT_BY_EXT: dict[str, str] = {
    ".csv": "csv",
    ".jsonl": "jsonl",
    ".parquet": "parquet",
}


class TraceReplayGenerator(WorkloadGenerator):
    """labeled cluster의 원본 trace artifact를 spec.reproduction에 첨부."""

    def __init__(self, *, base: SyntheticGenerator | None = None) -> None:
        self.base = base or SyntheticGenerator()

    def generate(
        self,
        cluster: WorkloadCluster,
        *,
        source_endpoint: SourceEndpoint,
    ) -> WorkloadSpec:
        spec = self.base.generate(cluster, source_endpoint=source_endpoint)
        if cluster.case_source != "labeled":
            return spec

        entry_id = cluster.window_id
        try:
            entry = find_dataset_entry(entry_id)
        except KeyError:
            return spec  # manifest에 없으면 synthesis 그대로

        uri, fmt = _resolve_uri_and_format(entry)
        if not uri:
            return spec

        artifact = TraceArtifact(
            uri=uri,
            format=fmt,
            schema_version="trace/v1",
            request_count=int(cluster.sample_size),
            captured_from=cluster.captured_from,
            captured_to=cluster.captured_to,
            fields=list(entry.columns.values()) or list(entry.columns.keys()),
        )
        return spec.model_copy(update={
            "reproduction": ReproductionMode(
                synthesis_supported=True,
                replay_supported=True,
                replay_artifact=artifact,
                preferred="replay",
            )
        })


def _resolve_uri_and_format(entry) -> tuple[str, str]:
    """manifest entry → (uri, format) 결정.

    우선순위:
      1. entry.url 있으면 그대로 (확장자로 format)
      2. hf_path 있으면 ``hf://<path>[#<subset>]`` (format=jsonl로 가정)
      3. homepage fallback (format은 jsonl 가정)
    """
    if entry.url:
        ext = "." + entry.url.rsplit(".", 1)[-1].lower() if "." in entry.url else ""
        return entry.url, _FORMAT_BY_EXT.get(ext, "jsonl")
    if entry.hf_path:
        suffix = f"#{entry.hf_subset}" if entry.hf_subset else ""
        return f"hf://{entry.hf_path}{suffix}", "jsonl"
    if entry.homepage:
        return entry.homepage, "jsonl"
    return "", "jsonl"
