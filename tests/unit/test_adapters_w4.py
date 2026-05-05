"""W4 adapter tests — Azure, Mooncake, HuggingFace.

HF는 datasets 패키지가 없거나 네트워크가 없는 환경에서도 import 가능하도록
streaming iterator를 mock으로 주입해 검증한다.
"""

from __future__ import annotations

from datetime import timezone
from pathlib import Path

import pytest

from lm_workloads.ingestion.azure_llm_trace import AzureLlmTraceAdapter, _parse_ts
from lm_workloads.ingestion.huggingface_dataset import (
    HuggingFaceDatasetAdapter,
    _conversation_length,
    _word_count,
)
from lm_workloads.ingestion.mooncake_trace import MooncakeTraceAdapter

FIXTURES = Path(__file__).parent.parent / "fixtures" / "traces"


# ─── Azure ──────────────────────────────────────────────────────────────────


def test_azure_parse_ts_with_microsecond_overflow() -> None:
    ts = _parse_ts("2023-11-16 18:15:46.6805900")
    assert ts.year == 2023 and ts.month == 11 and ts.day == 16
    assert ts.tzinfo is not None
    assert ts.utcoffset().total_seconds() == 0  # type: ignore[union-attr]


def test_azure_adapter_streams_events_from_local_file() -> None:
    a = AzureLlmTraceAdapter()
    events = list(a.stream_events(FIXTURES / "azure_conv_sample.csv"))
    assert len(events) == 10
    assert events[0].input_tokens == 374
    assert events[0].output_tokens == 44
    assert events[0].status == "success"
    assert events[0].ts.tzinfo == timezone.utc
    # timestamps strictly increasing
    for a_ev, b_ev in zip(events, events[1:], strict=False):
        assert a_ev.ts <= b_ev.ts


def test_azure_adapter_no_metrics() -> None:
    assert list(AzureLlmTraceAdapter().stream_metrics(FIXTURES / "azure_conv_sample.csv")) == []


# ─── Mooncake ───────────────────────────────────────────────────────────────


def test_mooncake_adapter_streams_with_prefix_grouping() -> None:
    a = MooncakeTraceAdapter()
    events = list(a.stream_events(FIXTURES / "mooncake_conv_sample.jsonl"))
    assert len(events) == 6
    # 첫 hash 0인 행은 같은 conversation_id로 묶임
    prefix0 = [e for e in events if e.conversation_id == "prefix-0"]
    assert len(prefix0) == 4
    # 첫 hash 42인 행끼리 묶임
    prefix42 = [e for e in events if e.conversation_id == "prefix-42"]
    assert len(prefix42) == 2


def test_mooncake_cached_tokens_estimate() -> None:
    a = MooncakeTraceAdapter()
    events = list(a.stream_events(FIXTURES / "mooncake_conv_sample.jsonl"))
    # hash_ids=[0,1,...,13] → 13개 prefix block × 16 = 208
    assert events[0].cached_tokens == 208
    assert events[3].cached_tokens == 16  # [42,43] → 1 prefix block × 16


def test_mooncake_input_output_tokens() -> None:
    a = MooncakeTraceAdapter()
    events = list(a.stream_events(FIXTURES / "mooncake_conv_sample.jsonl"))
    assert events[0].input_tokens == 6758
    assert events[0].output_tokens == 500


# ─── HuggingFace ────────────────────────────────────────────────────────────


def test_hf_word_count_simple_string() -> None:
    assert _word_count("hello world foo") == 3
    assert _word_count("") == 0
    assert _word_count(None) is None


def test_hf_word_count_chat_messages() -> None:
    messages = [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "hi back to you"},
    ]
    assert _word_count(messages) == 6


def test_hf_conversation_length() -> None:
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    n_msgs, n_role = _conversation_length(messages)
    assert n_msgs == 3 and n_role == 3


def test_hf_adapter_uses_mocked_dataset(monkeypatch) -> None:
    """datasets.load_dataset을 mock해서 어댑터 흐름만 검증."""
    import sys
    import types

    fake_module = types.ModuleType("datasets")
    sample = [
        {"conversation": [
            {"role": "user", "content": "what is X"},
            {"role": "assistant", "content": "X is something cool"},
        ], "model": "gpt-4"},
        {"conversation": [
            {"role": "user", "content": "tell me a joke please"},
            {"role": "assistant", "content": "ha ha"},
            {"role": "user", "content": "another"},
            {"role": "assistant", "content": "knock knock"},
        ], "model": "gpt-4"},
    ]
    fake_module.load_dataset = lambda **kwargs: iter(sample)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_module)

    a = HuggingFaceDatasetAdapter(max_rows=10)
    events = list(a.stream_events("lmsys-chat-1m"))
    assert len(events) == 2
    assert events[0].model == "gpt-4"
    assert events[0].conversation_id == "lmsys-chat-1m-0"
    assert events[0].input_tokens is not None and events[0].input_tokens > 0
    assert events[0].raw["case_id"] == "stage2-chat-generic"
    assert events[0].raw["turns"] == 2
    assert events[1].raw["turns"] == 4


def test_hf_adapter_max_rows(monkeypatch) -> None:
    import sys
    import types

    fake_module = types.ModuleType("datasets")
    fake_module.load_dataset = lambda **kwargs: iter(  # type: ignore[attr-defined]
        [{"conversation": [{"role": "user", "content": "x"}], "model": "m"}] * 100
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_module)

    a = HuggingFaceDatasetAdapter(max_rows=5)
    events = list(a.stream_events("lmsys-chat-1m"))
    assert len(events) == 5


def test_hf_adapter_rejects_wrong_kind() -> None:
    a = HuggingFaceDatasetAdapter()
    with pytest.raises(ValueError, match="not a huggingface-dataset"):
        list(a.stream_events("azure-llm-trace-2023-conv"))
