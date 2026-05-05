"""LabeledCategorizer — dataset 라벨이 그대로 cluster.case_id로 들어가는지 검증."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from lm_workloads.analysis.labeled import LabeledCategorizer, is_labeled_source


def _mk_df(source: str, route: str, n: int) -> pd.DataFrame:
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        rows.append({
            "source": source,
            "req_id": f"{source}-{i}",
            "conversation_id": f"conv-{i % 10}",
            "turn_idx": i % 10,
            "started_at": pd.Timestamp(t0 + timedelta(seconds=i)),
            "input_tokens": 100 + i,
            "output_tokens": 50 + i,
            "ttft_ms": 80.0 + i,
            "e2e_ms": 800.0 + i * 5,
            "status": "success",
            "model": "test-model",
            "route": route,
        })
    return pd.DataFrame(rows)


def test_is_labeled_source() -> None:
    assert is_labeled_source("huggingface-dataset")
    assert is_labeled_source("azure-llm-trace")
    assert is_labeled_source("mooncake-trace")
    assert not is_labeled_source("vllm-log")


def test_categorize_huggingface_uses_manifest_label() -> None:
    df = _mk_df("huggingface-dataset", "lmsys-chat-1m", 50)
    clusters = LabeledCategorizer().categorize(df)
    assert len(clusters) == 1
    c = clusters[0]
    assert c.case_id == "stage2-chat-generic"
    assert c.case_source == "labeled"
    assert c.match_score == 1.0
    assert c.request_count == 50
    assert c.cluster_id == "labeled::huggingface-dataset::lmsys-chat-1m"
    # 라벨에서 stage 정보가 rationale에 포함
    assert any("stage=2" in r for r in c.rationale)


def test_categorize_azure_label() -> None:
    df = _mk_df("azure-llm-trace", "azure-llm-trace-2023-conv", 30)
    clusters = LabeledCategorizer().categorize(df)
    assert len(clusters) == 1
    # Azure entry는 manifest에 case_id 미설정 → entry id가 fallback case_id
    c = clusters[0]
    assert c.case_source == "labeled"
    assert c.match_score == 1.0


def test_categorize_swebench_stage3() -> None:
    df = _mk_df("huggingface-dataset", "swebench-verified", 40)
    clusters = LabeledCategorizer().categorize(df)
    c = clusters[0]
    assert c.case_id == "stage3-agent-swe"
    assert any("stage=3" in r for r in c.rationale)


def test_categorize_groups_by_source_and_route() -> None:
    df = pd.concat([
        _mk_df("huggingface-dataset", "lmsys-chat-1m", 10),
        _mk_df("huggingface-dataset", "swebench-verified", 12),
        _mk_df("azure-llm-trace", "azure-llm-trace-2023-conv", 8),
    ], ignore_index=True)
    clusters = LabeledCategorizer().categorize(df)
    assert len(clusters) == 3
    case_ids = {c.case_id for c in clusters}
    assert "stage2-chat-generic" in case_ids
    assert "stage3-agent-swe" in case_ids


def test_categorize_ignores_non_labeled_sources() -> None:
    df = _mk_df("vllm-log", "/var/log/vllm.ndjson", 100)
    assert LabeledCategorizer().categorize(df) == []


def test_categorize_empty_df() -> None:
    assert LabeledCategorizer().categorize(pd.DataFrame()) == []


def test_categorize_mixed_labeled_and_log() -> None:
    df = pd.concat([
        _mk_df("vllm-log", "/var/log.ndjson", 50),
        _mk_df("huggingface-dataset", "lmsys-chat-1m", 30),
    ], ignore_index=True)
    clusters = LabeledCategorizer().categorize(df)
    # vllm-log는 무시, huggingface만 cluster화
    assert len(clusters) == 1
    assert clusters[0].case_id == "stage2-chat-generic"
    assert clusters[0].request_count == 30


def test_cluster_carries_input_output_distribution() -> None:
    df = _mk_df("huggingface-dataset", "lmsys-chat-1m", 100)
    c = LabeledCategorizer().categorize(df)[0]
    assert c.input_tokens_p50 > 0
    assert c.input_tokens_p90 > c.input_tokens_p50
    assert c.output_tokens_p50 > 0
    assert len(c.input_token_samples) == 100
