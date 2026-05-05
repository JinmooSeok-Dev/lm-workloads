"""TraceReplayGenerator — labeled cluster의 spec.reproduction.replay_artifact 검증."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from lm_workloads.analysis.labeled import LabeledCategorizer
from lm_workloads.datasets.manifest import find as find_entry
from lm_workloads.spec.workload_spec import SourceEndpoint
from lm_workloads.synth.replay import TraceReplayGenerator, _resolve_uri_and_format


def _mk_df(source: str, route: str, n: int) -> pd.DataFrame:
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame([
        {
            "source": source,
            "req_id": f"{source}-{i}",
            "conversation_id": f"conv-{i % 5}",
            "turn_idx": i % 5,
            "started_at": pd.Timestamp(t0 + timedelta(seconds=i)),
            "input_tokens": 200 + i,
            "output_tokens": 100 + i,
            "ttft_ms": 90.0 + i,
            "e2e_ms": 800.0 + i * 3,
            "status": "success",
            "model": "test",
            "route": route,
        }
        for i in range(n)
    ])


def _endpoint() -> SourceEndpoint:
    return SourceEndpoint(model="meta-llama/Llama-3.1-8B-Instruct", route="/v1/completions")


def test_resolve_uri_for_url_dataset() -> None:
    entry = find_entry("azure-llm-trace-2023-conv")
    uri, fmt = _resolve_uri_and_format(entry)
    assert uri == entry.url
    assert fmt == "csv"


def test_resolve_uri_for_jsonl_dataset() -> None:
    entry = find_entry("mooncake-fast25-conv")
    uri, fmt = _resolve_uri_and_format(entry)
    assert fmt == "jsonl"


def test_resolve_uri_for_hf_dataset() -> None:
    entry = find_entry("lmsys-chat-1m")
    uri, fmt = _resolve_uri_and_format(entry)
    assert uri.startswith("hf://lmsys/lmsys-chat-1m")
    assert fmt == "jsonl"


def test_replay_attaches_artifact_for_labeled_cluster() -> None:
    df = _mk_df("huggingface-dataset", "lmsys-chat-1m", 60)
    clusters = LabeledCategorizer().categorize(df)
    gen = TraceReplayGenerator()
    spec = gen.generate(clusters[0], source_endpoint=_endpoint())
    assert spec.reproduction.replay_supported
    assert spec.reproduction.preferred == "replay"
    art = spec.reproduction.replay_artifact
    assert art is not None
    assert art.uri == "hf://lmsys/lmsys-chat-1m"
    assert art.request_count == 60
    assert art.format == "jsonl"


def test_replay_for_csv_dataset_uses_csv_format() -> None:
    df = _mk_df("azure-llm-trace", "azure-llm-trace-2023-conv", 30)
    clusters = LabeledCategorizer().categorize(df)
    spec = TraceReplayGenerator().generate(clusters[0], source_endpoint=_endpoint())
    art = spec.reproduction.replay_artifact
    assert art is not None
    assert art.format == "csv"
    assert "AzureLLMInferenceTrace" in art.uri


def test_replay_skips_for_non_labeled_cluster() -> None:
    """case_source != 'labeled'면 reproduction을 건드리지 않는다."""
    from lm_workloads.analysis.cluster import WorkloadCluster

    cluster = WorkloadCluster(
        cluster_id="x",
        window_id="x",
        captured_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        captured_to=datetime(2025, 1, 1, tzinfo=timezone.utc),
        request_count=10,
        case_id="some-case", case_source="curated", match_score=0.9,
        sample_size=10, time_coverage_sec=10.0,
        input_tokens_p50=100.0, input_tokens_p90=200.0,
        output_tokens_p50=50.0, output_tokens_p90=100.0,
        qps_mean=1.0,
    )
    spec = TraceReplayGenerator().generate(cluster, source_endpoint=_endpoint())
    assert not spec.reproduction.replay_supported
    assert spec.reproduction.preferred == "synthesis"


def test_replay_falls_back_when_entry_missing() -> None:
    """manifest에 없는 window_id면 synthesis 그대로."""
    from lm_workloads.analysis.cluster import WorkloadCluster

    cluster = WorkloadCluster(
        cluster_id="x", window_id="not-in-manifest",
        captured_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        captured_to=datetime(2025, 1, 1, tzinfo=timezone.utc),
        request_count=5,
        case_id="x", case_source="labeled", match_score=1.0,
        sample_size=5, time_coverage_sec=5.0,
        input_tokens_p50=50.0, input_tokens_p90=100.0,
        output_tokens_p50=20.0, output_tokens_p90=50.0,
        qps_mean=1.0,
    )
    spec = TraceReplayGenerator().generate(cluster, source_endpoint=_endpoint())
    assert not spec.reproduction.replay_supported
