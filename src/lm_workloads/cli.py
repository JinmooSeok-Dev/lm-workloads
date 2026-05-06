"""workloads CLI — 얇은 wrapper. 실제 작업은 orchestrate.pipeline에 위임."""

from __future__ import annotations

import json
from pathlib import Path

import click

from .datasets.manifest import ensure_local, list_datasets, resolve_cache_path
from .datasets.manifest import find as find_dataset
from .ingestion.registry import list_adapters
from .orchestrate.ingest import ingest as ingest_one
from .orchestrate.pipeline import run_cycle
from .orchestrate.reports import analyze_store, render_markdown
from .spec.catalog import default_registry, promote_to_curated, reload_default_registry


@click.group()
def cli() -> None:
    """lm-workloads CLI."""


# ────────────────────────────────────────────────────────────────────────────
# run-cycle: ingest → analyze → generate → export
# ────────────────────────────────────────────────────────────────────────────

@cli.command("run-cycle")
@click.option("--source", required=True, type=click.Choice(list_adapters()))
@click.option(
    "--input",
    "input_path",
    required=True,
    help="파일 경로 / URL / dataset id (manifest 등록된 entry id면 lazy fetch).",
)
@click.option("--store", "store_path", default="data/db/workloads.duckdb", show_default=True)
@click.option("--out", "out_dir", default="out", show_default=True)
@click.option("--format", "formats", multiple=True, default=("native",), show_default=True)
@click.option("--auto-promote", is_flag=True, default=False,
              help="cycle 종료 후 안정 임계 통과한 discovered signature를 자동 승격.")
@click.option("--auto-promote-min-occurrences", type=int, default=3, show_default=True)
@click.option("--auto-promote-min-confidence", type=float, default=0.4, show_default=True)
def cmd_run_cycle(
    source: str,
    input_path: str,
    store_path: str,
    out_dir: str,
    formats: tuple[str, ...],
    auto_promote: bool,
    auto_promote_min_occurrences: int,
    auto_promote_min_confidence: float,
) -> None:
    """수집 → 분류 → spec 생성 → export. Idempotent."""
    # 파일 경로면 존재 검증 (URL/dataset-id는 어댑터에서 처리)
    if not (input_path.startswith(("http://", "https://", "file://"))):
        candidate = Path(input_path)
        if candidate.exists():
            input_path = str(candidate)
        else:
            try:
                find_dataset(input_path)
            except KeyError as e:
                raise click.UsageError(
                    f"input not found and not a dataset id: {input_path}"
                ) from e
    result = run_cycle(
        source=source,
        input_path=input_path,
        store_path=store_path,
        out_dir=out_dir,
        formats=formats,
        auto_promote=auto_promote,
        auto_promote_min_occurrences=auto_promote_min_occurrences,
        auto_promote_min_confidence=auto_promote_min_confidence,
    )
    click.echo(f"ingested:  {result.request_count} request rows")
    click.echo(f"clusters:  {result.cluster_count}")
    click.echo(f"specs:     {result.spec_count}")
    click.echo(f"exports:   {len(result.export_paths)}")
    for p in result.export_paths:
        click.echo(f"  - {p}")
    if result.auto_promoted:
        click.echo(f"auto-promoted: {len(result.auto_promoted)}")
        for cid in result.auto_promoted:
            click.echo(f"  + {cid}")


# ────────────────────────────────────────────────────────────────────────────
# ingest: events + metrics를 store에 적재 (run-cycle 보다 lower-level)
# ────────────────────────────────────────────────────────────────────────────

@cli.command("ingest")
@click.option("--source", required=True, type=click.Choice(list_adapters()))
@click.option(
    "--input",
    "input_path",
    required=True,
    help="파일 경로 또는 URL (Prometheus 어댑터는 http(s):// 지원).",
)
@click.option("--store", "store_path", default="data/db/workloads.duckdb", show_default=True)
def cmd_ingest(source: str, input_path: str, store_path: str) -> None:
    """1개 source에서 requests/metrics를 store로 적재."""
    # 파일 경로면 존재 검증 (URL은 어댑터에서 처리)
    if not (input_path.startswith(("http://", "https://", "file://"))):
        if not Path(input_path).exists():
            raise click.UsageError(f"input not found: {input_path}")
    result = ingest_one(source=source, input_path=input_path, store_path=store_path)
    click.echo(f"source:   {result.source}")
    click.echo(f"requests: {result.request_count}")
    click.echo(f"metrics:  {result.metric_count}")
    click.echo(f"store:    {store_path}")


# ────────────────────────────────────────────────────────────────────────────
# catalog 관리
# ────────────────────────────────────────────────────────────────────────────

@cli.group()
def catalog() -> None:
    """카탈로그 케이스 조회/promote."""


@catalog.command("list")
@click.option("--group", default=None)
@click.option("--source", "src", type=click.Choice(["curated", "discovered"]), default=None)
@click.option("--multi-turn/--no-multi-turn", default=None)
def catalog_list(group: str | None, src: str | None, multi_turn: bool | None) -> None:
    reg = reload_default_registry()
    cases = list(reg.all())
    if group:
        cases = [c for c in cases if c.group == group]
    if src:
        cases = [c for c in cases if c.source == src]
    if multi_turn is not None:
        cases = [c for c in cases if c.multi_turn == multi_turn]
    click.echo(f"# total: {len(cases)}")
    for c in cases:
        flag = "M" if c.multi_turn else "S"
        click.echo(f"{c.source[:4]:5s} {c.group:18s} stage={c.stage} {flag} {c.id} — {c.name}")


@catalog.command("promote")
@click.argument("case_ids", nargs=-1, required=True)
def catalog_promote(case_ids: tuple[str, ...]) -> None:
    """discovered 케이스를 curated YAML로 승격."""
    n = promote_to_curated(case_ids)
    click.echo(f"promoted {n} case(s) → curated")


@catalog.command("auto-promote")
@click.option("--min-occurrences", type=int, default=3, show_default=True,
              help="같은 signature가 N번 이상 나타나야 승격.")
@click.option("--min-confidence", type=float, default=0.4, show_default=True,
              help="그룹 평균 silhouette ≥ 임계.")
@click.option("--dry-run/--apply", default=True, show_default=True,
              help="기본은 dry-run; --apply 하면 실제로 cases.yaml에 쓴다.")
def catalog_auto_promote(min_occurrences: int, min_confidence: float, dry_run: bool) -> None:
    """안정적으로 반복 발견된 discovered case를 자동 승격."""
    from .spec.auto_promote import auto_promote, list_candidates

    if dry_run:
        groups = list_candidates(
            min_occurrences=min_occurrences, min_confidence=min_confidence,
        )
        click.echo(f"# dry-run candidates: {len(groups)}")
        for g in groups:
            click.echo(
                f"  {g.signature.key}  occurs={g.occurrences}  "
                f"mean_conf={g.mean_confidence:.2f}"
            )
        if not groups:
            click.echo("(no signatures meet thresholds — adjust --min-occurrences / --min-confidence)")
        return

    result = auto_promote(
        min_occurrences=min_occurrences,
        min_confidence=min_confidence,
        dry_run=False,
    )
    click.echo(f"promoted: {len(result.promoted)}")
    for cid in result.promoted:
        click.echo(f"  + {cid}")
    if result.skipped:
        click.echo(f"skipped: {len(result.skipped)}")


# ────────────────────────────────────────────────────────────────────────────
# analyze / list-clusters: store에서 cluster 만들어 사람 친화 요약
# ────────────────────────────────────────────────────────────────────────────

@cli.command("analyze")
@click.option("--store", "store_path", default="data/db/workloads.duckdb", show_default=True)
@click.option("--source", default=None, help="특정 adapter source만 분석 (생략 시 전체).")
@click.option("--out", "out_path", default=None, help="markdown 결과 저장 경로 (생략 시 stdout).")
def cmd_analyze(store_path: str, source: str | None, out_path: str | None) -> None:
    """Store의 requests를 cluster로 변환해 markdown 리포트 생성."""
    clusters = analyze_store(store_path, source=source)
    md = render_markdown(clusters)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(md, encoding="utf-8")
        click.echo(f"wrote: {out_path}  ({len(clusters)} clusters)")
    else:
        click.echo(md)


@cli.command("list-clusters")
@click.option("--store", "store_path", default="data/db/workloads.duckdb", show_default=True)
@click.option("--source", default=None)
def cmd_list_clusters(store_path: str, source: str | None) -> None:
    """현재 store의 cluster를 한 줄씩 나열."""
    clusters = analyze_store(store_path, source=source)
    click.echo(f"# total: {len(clusters)}")
    for c in clusters:
        click.echo(
            f"{c.case_source[:8]:9s} {c.case_id or '-':30s} n={c.request_count:6d} "
            f"qps={c.qps_mean:6.2f}  {c.cluster_id}"
        )


# ────────────────────────────────────────────────────────────────────────────
# datasets: 외부 trace manifest 조회 + lazy fetch
# ────────────────────────────────────────────────────────────────────────────

@cli.group()
def datasets() -> None:
    """외부 trace dataset (Azure/Mooncake 등) 조회 및 캐시 관리."""


@datasets.command("list")
def datasets_list() -> None:
    entries = list_datasets()
    click.echo(f"# total: {len(entries)}")
    for e in entries:
        path = resolve_cache_path(e)
        cached = "C" if path.exists() else "-"
        click.echo(f"{cached} {e.id:34s} kind={e.kind:18s} license={e.license}")


@datasets.command("fetch")
@click.argument("dataset_id")
@click.option("--force", is_flag=True, help="강제 재다운로드.")
def datasets_fetch(dataset_id: str, force: bool) -> None:
    entry = find_dataset(dataset_id)
    path = ensure_local(entry, force=force)
    click.echo(f"cached: {path}")


@datasets.command("path")
@click.argument("dataset_id")
def datasets_path(dataset_id: str) -> None:
    entry = find_dataset(dataset_id)
    click.echo(str(resolve_cache_path(entry)))


# ────────────────────────────────────────────────────────────────────────────
# debug
# ────────────────────────────────────────────────────────────────────────────

@cli.command("info")
def cmd_info() -> None:
    reg = default_registry()
    click.echo(json.dumps({
        "groups": list(reg.groups),
        "curated_cases": len(reg.by_source("curated")),
        "discovered_cases": len(reg.by_source("discovered")),
        "multi_turn": len(reg.multi_turn()),
        "single_turn": len(reg.single_turn()),
        "ingestion_adapters": list_adapters(),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli()
