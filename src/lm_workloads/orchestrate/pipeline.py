"""ingest → analyze → generate → export 파이프라인.

각 단계는 ABC 구현체를 받아 swap 가능. CLI는 이 파이프라인을 1번 호출하는 얇은 wrapper.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..analysis.categorize import Categorizer, HybridCategorizer
from ..analysis.labeled import LabeledCategorizer, is_labeled_source
from ..export import SpecExporter, get_exporter
from ..ingestion.base import IngestionAdapter
from ..ingestion.registry import get_adapter
from ..normalize.derive import to_request_rows
from ..normalize.store import DuckDBStore, WorkloadStore
from ..spec.workload_spec import SourceEndpoint, WorkloadSpec
from ..synth.replay import TraceReplayGenerator
from ..synth.synthetic import SyntheticGenerator, WorkloadGenerator


@dataclass
class CycleResult:
    request_count: int
    cluster_count: int
    spec_count: int
    specs: list[WorkloadSpec]
    export_paths: list[Path]
    auto_promoted: list[str] = field(default_factory=list)


def run_cycle(
    *,
    source: str,
    input_path: str | Path,
    store_path: str | Path,
    out_dir: str | Path,
    formats: Iterable[str] = ("native",),
    endpoint: SourceEndpoint | None = None,
    adapter: IngestionAdapter | None = None,
    store: WorkloadStore | None = None,
    categorizer: Categorizer | None = None,
    generator: WorkloadGenerator | None = None,
    auto_promote: bool = False,
    auto_promote_min_occurrences: int = 3,
    auto_promote_min_confidence: float = 0.4,
) -> CycleResult:
    """Idempotent 1회 사이클 실행.

    - 같은 입력으로 다시 호출하면 같은 결과 (DuckDB upsert + 동일 spec id).
    - 모든 단계는 ABC를 통해 교체 가능.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = adapter or get_adapter(source)
    store = store or DuckDBStore(store_path)
    # source가 labeled dataset이면 분류기/제너레이터를 자동으로 그쪽으로 전환
    if categorizer is None:
        categorizer = LabeledCategorizer() if is_labeled_source(source) else HybridCategorizer()
    if generator is None:
        generator = TraceReplayGenerator() if is_labeled_source(source) else SyntheticGenerator()

    # 1) ingest → normalize
    rows = list(to_request_rows(adapter.stream_events(input_path), source=source))
    n_ingested = store.upsert_requests(rows)

    # 2) load all & analyze
    df = store.query_requests(source=source)
    clusters = categorizer.categorize(df)

    # 3) endpoint 추론 (입력 데이터에서 가장 흔한 model)
    if endpoint is None:
        model = (
            df["model"].dropna().mode().iat[0]
            if "model" in df and not df["model"].dropna().empty
            else "unknown"
        )
        route = (
            df["route"].dropna().mode().iat[0]
            if "route" in df and not df["route"].dropna().empty
            else None
        )
        endpoint = SourceEndpoint(model=str(model), route=route)

    # 4) generate
    specs = [generator.generate(c, source_endpoint=endpoint) for c in clusters]

    # 5) export (각 format마다 디렉토리)
    export_paths: list[Path] = []
    for fmt in formats:
        fmt_dir = out_dir / fmt
        fmt_dir.mkdir(exist_ok=True)
        exporter: SpecExporter = get_exporter(fmt)
        for spec in specs:
            result = exporter.export(spec)
            path = fmt_dir / f"{spec.meta.id}.yaml"
            path.write_text(result.text, encoding="utf-8")
            export_paths.append(path)

    store.close()

    # 6) (옵션) 비지도 자동 promote — 안정 임계 통과한 signature를 curated로 승격
    promoted: list[str] = []
    if auto_promote:
        from ..spec.auto_promote import auto_promote as _auto_promote_fn
        result = _auto_promote_fn(
            min_occurrences=auto_promote_min_occurrences,
            min_confidence=auto_promote_min_confidence,
            dry_run=False,
        )
        promoted = result.promoted

    return CycleResult(
        request_count=n_ingested,
        cluster_count=len(clusters),
        spec_count=len(specs),
        specs=specs,
        export_paths=export_paths,
        auto_promoted=promoted,
    )
