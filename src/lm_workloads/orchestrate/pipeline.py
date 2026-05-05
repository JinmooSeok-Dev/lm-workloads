"""ingest → analyze → generate → export 파이프라인.

각 단계는 ABC 구현체를 받아 swap 가능. CLI는 이 파이프라인을 1번 호출하는 얇은 wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from ..analysis.categorize import Categorizer, HybridCategorizer
from ..export import SpecExporter, get_exporter
from ..ingestion.base import IngestionAdapter
from ..ingestion.registry import get_adapter
from ..normalize.derive import to_request_rows
from ..normalize.store import DuckDBStore, WorkloadStore
from ..spec.workload_spec import SourceEndpoint, WorkloadSpec
from ..synth.synthetic import SyntheticGenerator, WorkloadGenerator


@dataclass
class CycleResult:
    request_count: int
    cluster_count: int
    spec_count: int
    specs: list[WorkloadSpec]
    export_paths: list[Path]


def run_cycle(
    *,
    source: str,
    input_path: str | Path,
    store_path: str | Path,
    out_dir: str | Path,
    formats: Iterable[str] = ("native", "lmtune", "aiperf"),
    endpoint: SourceEndpoint | None = None,
    adapter: IngestionAdapter | None = None,
    store: WorkloadStore | None = None,
    categorizer: Categorizer | None = None,
    generator: WorkloadGenerator | None = None,
    aiperf_base_url: str = "http://localhost:8000",
) -> CycleResult:
    """Idempotent 1회 사이클 실행.

    - 같은 입력으로 다시 호출하면 같은 결과 (DuckDB upsert + 동일 spec id).
    - 모든 단계는 ABC를 통해 교체 가능.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = adapter or get_adapter(source)
    store = store or DuckDBStore(store_path)
    categorizer = categorizer or HybridCategorizer()
    generator = generator or SyntheticGenerator()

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
        if fmt == "aiperf":
            exporter: SpecExporter = get_exporter(fmt, base_url=aiperf_base_url)
        else:
            exporter = get_exporter(fmt)
        for spec in specs:
            try:
                result = exporter.export(spec)
            except NotImplementedError as e:
                # guidellm 같은 placeholder
                fmt_dir.joinpath(f"{spec.meta.id}.skip.txt").write_text(str(e))
                continue
            ext = "yaml" if fmt in {"native", "lmtune"} else "args"
            path = fmt_dir / f"{spec.meta.id}.{ext}"
            path.write_text(result.text, encoding="utf-8")
            export_paths.append(path)
            if result.warnings:
                warn_path = fmt_dir / f"{spec.meta.id}.warnings.json"
                _write_warnings(warn_path, result.warnings)

    store.close()
    return CycleResult(
        request_count=n_ingested,
        cluster_count=len(clusters),
        spec_count=len(specs),
        specs=specs,
        export_paths=export_paths,
    )


def _write_warnings(path: Path, warnings) -> None:
    import json
    payload = [
        {"field": w.field, "reason": w.reason, "preserved_in": w.preserved_in}
        for w in warnings
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def _utc(dt: datetime) -> datetime:
    return dt
