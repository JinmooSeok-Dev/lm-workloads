"""W7+ dogfooding: LiteLLM proxy access log adapter — 본문 stripping + tenant 추출."""

from __future__ import annotations

import json
from datetime import timezone
from pathlib import Path

from lm_workloads.ingestion.litellm_proxy import (
    LitellmProxyAdapter,
    _length_words,
    _resolve_otel,
    _strip_bodies,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "traces"


def test_length_words_messages() -> None:
    msgs = [{"role": "user", "content": "hello world foo"},
            {"role": "assistant", "content": "bar baz"}]
    assert _length_words(msgs) == 5


def test_length_words_string_only() -> None:
    assert _length_words("five word string here is") == 5
    assert _length_words("") == 0
    assert _length_words(None) is None


def test_strip_bodies_removes_text() -> None:
    obj = {
        "request_id": "r1",
        "messages": [{"role": "user", "content": "secret"}],
        "completion": "secret response",
        "user": "alice",
        "metadata": {"prompt": "another secret", "endpoint": "/v1/messages"},
    }
    safe = _strip_bodies(obj)
    assert "messages" not in safe
    assert "completion" not in safe
    assert safe["user"] == "alice"
    assert "prompt" not in safe["metadata"]
    assert safe["metadata"]["endpoint"] == "/v1/messages"


def test_resolve_otel_from_metadata() -> None:
    obj = {"metadata": {"traceparent": "00-aabbccddeeff00112233445566778899-1122334455667788-01"}}
    t, s = _resolve_otel(obj)
    assert t == "aabbccddeeff00112233445566778899"
    assert s == "1122334455667788"


def test_adapter_streams_fixture() -> None:
    a = LitellmProxyAdapter()
    events = list(a.stream_events(FIXTURES / "litellm_proxy_sample.jsonl"))
    assert len(events) == 4

    e0 = events[0]
    assert e0.tenant == "engineer-a"
    assert e0.session_id == "sess-100"
    assert e0.conversation_id == "sess-100"  # session을 conversation으로 활용
    assert e0.model == "claude-opus-4-7"
    assert e0.input_tokens == 1200
    assert e0.output_tokens == 350
    assert e0.cached_tokens == 800
    assert e0.e2e_ms == 4200.0
    assert e0.status == "success"
    assert e0.trace_id == "aabbccddeeff00112233445566778899"
    assert e0.ts.tzinfo == timezone.utc

    # 본문 stripping 검증
    assert "messages" not in e0.raw
    assert "prompt" not in e0.raw

    # error 라인
    e3 = events[3]
    assert e3.status == "error"
    # usage 없으면 본문 word count fallback
    assert e3.input_tokens is not None  # "broken request" → 2


def test_adapter_no_metrics() -> None:
    assert list(LitellmProxyAdapter().stream_metrics(FIXTURES / "litellm_proxy_sample.jsonl")) == []


def test_adapter_handles_malformed_lines(tmp_path) -> None:
    p = tmp_path / "mixed.jsonl"
    p.write_text(
        '{"timestamp": "2025-01-01T00:00:00Z", "litellm_call_id": "ok"}\n'
        'this is not json\n'
        '\n'
        '{"timestamp": "2025-01-01T00:00:01Z", "litellm_call_id": "ok2"}\n',
        encoding="utf-8",
    )
    events = list(LitellmProxyAdapter().stream_events(p))
    assert len(events) == 2


def test_adapter_uses_word_count_when_usage_absent(tmp_path) -> None:
    p = tmp_path / "no_usage.jsonl"
    p.write_text(json.dumps({
        "timestamp": "2025-01-01T00:00:00Z",
        "litellm_call_id": "x",
        "user": "u",
        "messages": [{"role": "user", "content": "one two three four five"}],
        "completion": "alpha beta",
    }) + "\n", encoding="utf-8")
    events = list(LitellmProxyAdapter().stream_events(p))
    assert events[0].input_tokens == 5
    assert events[0].output_tokens == 2


def test_adapter_extracts_tenant_from_metadata(tmp_path) -> None:
    p = tmp_path / "meta_user.jsonl"
    p.write_text(json.dumps({
        "timestamp": "2025-01-01T00:00:00Z",
        "litellm_call_id": "y",
        "metadata": {"user_id": "from-metadata", "session_id": "msess"},
        "messages": [],
    }) + "\n", encoding="utf-8")
    events = list(LitellmProxyAdapter().stream_events(p))
    assert events[0].tenant == "from-metadata"
    assert events[0].session_id == "msess"
