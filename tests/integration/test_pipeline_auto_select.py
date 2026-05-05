"""run_cycle이 source 종류에 따라 categorizer/generator를 자동 선택하는지 검증."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lm_workloads.orchestrate.pipeline import run_cycle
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


def _endpoint() -> SourceEndpoint:
    return SourceEndpoint(model="meta-llama/Llama-3.1-8B-Instruct", route="/v1/completions")


def test_labeled_source_auto_selects_replay(cache_with_fixtures, tmp_path) -> None:
    """source가 labeled adapter면 자동으로 LabeledCategorizer + TraceReplayGenerator."""
    result = run_cycle(
        source="azure-llm-trace",
        input_path="azure-llm-trace-2023-conv",
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        formats=("native",),
        endpoint=_endpoint(),
        # categorizer/generator 미지정 → 자동 선택
    )
    assert result.cluster_count == 1
    spec = result.specs[0]
    assert spec.classification.confidence == 1.0
    assert spec.reproduction.replay_supported
    assert spec.reproduction.preferred == "replay"


def test_non_labeled_source_uses_synthesis(tmp_path) -> None:
    """source가 일반 trace면 자동으로 HybridCategorizer + SyntheticGenerator."""
    sample = tmp_path / "sample.ndjson"
    sample.write_text(
        '{"timestamp": "2025-01-01T00:00:00Z", "request_id": "r1", '
        '"prompt_tokens": 100, "completion_tokens": 50, "ttft_ms": 80, "e2e_ms": 800, '
        '"status": "ok", "model": "test"}\n'
        '{"timestamp": "2025-01-01T00:00:01Z", "request_id": "r2", '
        '"prompt_tokens": 110, "completion_tokens": 60, "ttft_ms": 85, "e2e_ms": 850, '
        '"status": "ok", "model": "test"}\n',
        encoding="utf-8",
    )
    result = run_cycle(
        source="vllm-log",
        input_path=str(sample),
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        formats=("native",),
        endpoint=_endpoint(),
    )
    # vllm-log는 hybrid + synthetic으로 처리 → replay 비활성
    if result.specs:
        for spec in result.specs:
            assert not spec.reproduction.replay_supported
            assert spec.reproduction.preferred == "synthesis"
