"""W4 e2e — Azure / Mooncake fixture로 run_cycle full sweep.

흐름: cache에 fixture 미리 배치 → ingest (manifest entry id로) → LabeledCategorizer
     → TraceReplayGenerator → NativeYamlExporter → spec YAML 검증.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from lm_workloads.analysis.labeled import LabeledCategorizer
from lm_workloads.orchestrate.pipeline import run_cycle
from lm_workloads.spec.workload_spec import SourceEndpoint
from lm_workloads.synth.replay import TraceReplayGenerator

FIXTURES = Path(__file__).parent.parent / "fixtures" / "traces"


@pytest.fixture
def cache_with_fixtures(tmp_path, monkeypatch) -> Path:
    cache = tmp_path / "lmw-cache"
    monkeypatch.setenv("LM_WORKLOADS_CACHE", str(cache))

    az_dir = cache / "traces" / "azure-llm-trace-2023-conv"
    az_dir.mkdir(parents=True)
    shutil.copy(FIXTURES / "azure_conv_sample.csv",
                az_dir / "AzureLLMInferenceTrace_conv.csv")

    mc_dir = cache / "traces" / "mooncake-fast25-conv"
    mc_dir.mkdir(parents=True)
    shutil.copy(FIXTURES / "mooncake_conv_sample.jsonl",
                mc_dir / "conversation_trace.jsonl")
    return cache


def _endpoint() -> SourceEndpoint:
    return SourceEndpoint(model="meta-llama/Llama-3.1-8B-Instruct", route="/v1/completions")


def test_e2e_azure_run_cycle(cache_with_fixtures, tmp_path) -> None:
    out = tmp_path / "out"
    result = run_cycle(
        source="azure-llm-trace",
        input_path="azure-llm-trace-2023-conv",
        store_path=tmp_path / "store.duckdb",
        out_dir=out,
        formats=("native",),
        endpoint=_endpoint(),
        categorizer=LabeledCategorizer(),
        generator=TraceReplayGenerator(),
    )
    assert result.request_count == 10
    assert result.cluster_count == 1
    assert result.spec_count == 1
    assert len(result.export_paths) == 1

    spec_path = result.export_paths[0]
    assert spec_path.exists()
    doc = yaml.safe_load(spec_path.read_text())
    assert doc["apiVersion"] == "workloads/v1alpha1"
    assert doc["classification"]["confidence"] == 1.0
    repro = doc["reproduction"]
    assert repro["replay_supported"] is True
    assert repro["preferred"] == "replay"
    assert repro["replay_artifact"]["format"] == "csv"
    assert "AzureLLMInferenceTrace" in repro["replay_artifact"]["uri"]
    assert repro["replay_artifact"]["request_count"] == 10


def test_e2e_mooncake_run_cycle(cache_with_fixtures, tmp_path) -> None:
    out = tmp_path / "out"
    result = run_cycle(
        source="mooncake-trace",
        input_path="mooncake-fast25-conv",
        store_path=tmp_path / "store.duckdb",
        out_dir=out,
        formats=("native",),
        endpoint=_endpoint(),
        categorizer=LabeledCategorizer(),
        generator=TraceReplayGenerator(),
    )
    assert result.request_count == 6
    assert result.cluster_count >= 1

    spec = result.specs[0]
    assert spec.classification.confidence == 1.0
    assert spec.reproduction.replay_supported
    assert spec.reproduction.replay_artifact is not None
    assert spec.reproduction.replay_artifact.format == "jsonl"


def test_e2e_idempotent_second_run(cache_with_fixtures, tmp_path) -> None:
    """같은 입력으로 두 번 호출하면 같은 spec_count + 같은 spec ids."""
    args = dict(
        source="azure-llm-trace",
        input_path="azure-llm-trace-2023-conv",
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        formats=("native",),
        endpoint=_endpoint(),
        categorizer=LabeledCategorizer(),
        generator=TraceReplayGenerator(),
    )
    r1 = run_cycle(**args)
    r2 = run_cycle(**args)
    assert r1.spec_count == r2.spec_count
    ids1 = {s.meta.id for s in r1.specs}
    ids2 = {s.meta.id for s in r2.specs}
    assert ids1 == ids2
