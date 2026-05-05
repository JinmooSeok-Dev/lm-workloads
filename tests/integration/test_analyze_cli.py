"""W5: workloads analyze + list-clusters lower-level CLI 검증."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from lm_workloads.cli import cli
from lm_workloads.orchestrate.pipeline import run_cycle
from lm_workloads.orchestrate.reports import analyze_store, render_markdown
from lm_workloads.spec.workload_spec import SourceEndpoint

FIXTURES = Path(__file__).parent.parent / "fixtures" / "traces"


@pytest.fixture
def cache_with_fixtures(tmp_path, monkeypatch) -> Path:
    cache = tmp_path / "lmw-cache"
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(cache))
    az_dir = cache / "traces" / "azure-llm-trace-2023-conv"
    az_dir.mkdir(parents=True)
    shutil.copy(FIXTURES / "azure_conv_sample.csv",
                az_dir / "AzureLLMInferenceTrace_conv.csv")
    return cache


def _ingested_store(tmp_path: Path) -> Path:
    store = tmp_path / "store.duckdb"
    run_cycle(
        source="azure-llm-trace",
        input_path="azure-llm-trace-2023-conv",
        store_path=store,
        out_dir=tmp_path / "out",
        endpoint=SourceEndpoint(model="m", route="/v1/completions"),
    )
    return store


def test_analyze_store_returns_clusters(cache_with_fixtures, tmp_path) -> None:
    store = _ingested_store(tmp_path)
    clusters = analyze_store(store, source="azure-llm-trace")
    assert len(clusters) >= 1
    assert clusters[0].case_source == "labeled"


def test_render_markdown_includes_table(cache_with_fixtures, tmp_path) -> None:
    store = _ingested_store(tmp_path)
    clusters = analyze_store(store, source="azure-llm-trace")
    md = render_markdown(clusters)
    assert "# Workload Analysis" in md
    assert "Total clusters" in md
    assert "| cluster_id |" in md
    assert "## By case" in md


def test_render_markdown_empty() -> None:
    md = render_markdown([])
    assert "no clusters" in md


def test_cli_analyze_writes_markdown_file(cache_with_fixtures, tmp_path) -> None:
    store = _ingested_store(tmp_path)
    out = tmp_path / "report.md"
    runner = CliRunner()
    result = runner.invoke(
        cli, ["analyze", "--store", str(store), "--source", "azure-llm-trace", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    text = out.read_text()
    assert "Workload Analysis" in text


def test_cli_analyze_stdout(cache_with_fixtures, tmp_path) -> None:
    store = _ingested_store(tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        cli, ["analyze", "--store", str(store), "--source", "azure-llm-trace"]
    )
    assert result.exit_code == 0
    assert "# Workload Analysis" in result.output


def test_cli_list_clusters(cache_with_fixtures, tmp_path) -> None:
    store = _ingested_store(tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        cli, ["list-clusters", "--store", str(store), "--source", "azure-llm-trace"]
    )
    assert result.exit_code == 0
    assert "# total:" in result.output
