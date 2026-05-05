"""W2 어댑터 단위 테스트: llm-d gateway / llm-d EPP / vllm prometheus."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lm_workloads.ingestion import (
    LlmdEppPrometheusAdapter,
    LlmdGatewayLogAdapter,
    VllmPrometheusAdapter,
    parse_prometheus_text,
)
from lm_workloads.ingestion.llmd_gateway import _http_status_to_status

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


# ───────── llm-d gateway ─────────

def test_llmd_gateway_parses_envoy_ndjson() -> None:
    ad = LlmdGatewayLogAdapter()
    events = list(ad.stream_events(EXAMPLES / "llmd_gateway" / "sample.ndjson"))
    assert len(events) == 5

    e0 = events[0]
    assert e0.req_id == "req-aaa-001"
    assert e0.input_tokens == 312
    assert e0.output_tokens == 128
    assert e0.cached_tokens == 0
    assert e0.status == "success"
    assert e0.route == "/v1/chat/completions"
    assert e0.model == "qwen2.5-7b"
    assert e0.conversation_id == "conv-A"
    assert e0.ttft_ms == 120.0
    assert e0.e2e_ms == 820.0


def test_llmd_gateway_504_maps_to_timeout() -> None:
    ad = LlmdGatewayLogAdapter()
    events = list(ad.stream_events(EXAMPLES / "llmd_gateway" / "sample.ndjson"))
    timed_out = [e for e in events if e.status == "timeout"]
    assert len(timed_out) == 1
    assert timed_out[0].req_id == "req-aaa-004"
    assert timed_out[0].output_tokens is None  # 응답 못 받음


def test_llmd_gateway_skips_invalid_lines(tmp_path: Path) -> None:
    p = tmp_path / "log.ndjson"
    p.write_text(
        "\n"
        "not json at all\n"
        '{"start_time":"2026-01-01T00:00:00Z","request_id":"x","response_code":200,"duration":10}\n'
        "[1,2,3]\n",  # JSON이지만 dict 아님
        encoding="utf-8",
    )
    ad = LlmdGatewayLogAdapter()
    events = list(ad.stream_events(p))
    assert len(events) == 1
    assert events[0].req_id == "x"


def test_http_status_mapping() -> None:
    assert _http_status_to_status(200) == "success"
    assert _http_status_to_status(204) == "success"
    assert _http_status_to_status(408) == "timeout"
    assert _http_status_to_status(504) == "timeout"
    assert _http_status_to_status(499) == "cancelled"
    assert _http_status_to_status(500) == "error"
    assert _http_status_to_status(None) is None
    assert _http_status_to_status("invalid") is None


# ───────── prometheus base parser ─────────

def test_prometheus_parser_basics() -> None:
    text = """# HELP foo bar
# TYPE foo counter
foo{label="x"} 42
foo_total 100 1700000000000
ignored_metric 5
"""
    samples = list(parse_prometheus_text(text, name_prefixes=("foo",)))
    names = [s.name for s in samples]
    assert "foo" in names and "foo_total" in names and "ignored_metric" not in names

    foo = next(s for s in samples if s.name == "foo")
    assert foo.labels == {"label": "x"}
    assert foo.value == 42.0


def test_prometheus_parser_special_values() -> None:
    text = "metric_inf +Inf\nmetric_neg_inf -Inf\nmetric_nan NaN\n"
    samples = list(parse_prometheus_text(text))
    assert len(samples) == 3
    by = {s.name: s.value for s in samples}
    assert by["metric_inf"] == float("inf")
    assert by["metric_neg_inf"] == float("-inf")
    assert by["metric_nan"] != by["metric_nan"]  # NaN


# ───────── llm-d EPP prometheus ─────────

def test_llmd_epp_filters_to_relevant_metrics() -> None:
    ad = LlmdEppPrometheusAdapter()
    samples = list(ad.stream_metrics(EXAMPLES / "llmd_epp" / "metrics.txt"))
    names = {s.name for s in samples}
    assert "some_other_metric_we_skip" not in names
    assert "inference_model_request_total" in names
    assert "epp_request_total" in names
    assert len(samples) == 17


def test_llmd_epp_no_events() -> None:
    ad = LlmdEppPrometheusAdapter()
    events = list(ad.stream_events(EXAMPLES / "llmd_epp" / "metrics.txt"))
    assert events == []


# ───────── vllm prometheus filter sanity ─────────

def test_vllm_prom_skips_non_vllm_metrics(tmp_path: Path) -> None:
    p = tmp_path / "metrics.txt"
    p.write_text(
        "vllm:request_prompt_tokens_count 100\n"
        "vllm:e2e_request_latency_seconds_sum 12.5\n"
        "go_gc_duration_seconds 0.001\n"
        "process_resident_memory_bytes 8000000\n",
        encoding="utf-8",
    )
    ad = VllmPrometheusAdapter()
    samples = list(ad.stream_metrics(p))
    names = {s.name for s in samples}
    assert names == {
        "vllm:request_prompt_tokens_count",
        "vllm:e2e_request_latency_seconds_sum",
    }


# ───────── ingest pipeline (e2e: adapter → store) ─────────

def test_ingest_gateway_to_store(tmp_path: Path) -> None:
    from lm_workloads.orchestrate.ingest import ingest

    db = tmp_path / "w.duckdb"
    res = ingest(
        source="llm-d-gateway",
        input_path=EXAMPLES / "llmd_gateway" / "sample.ndjson",
        store_path=db,
    )
    assert res.request_count == 5
    assert res.metric_count == 0


def test_ingest_epp_metrics_to_store(tmp_path: Path) -> None:
    from lm_workloads.orchestrate.ingest import ingest

    db = tmp_path / "w.duckdb"
    res = ingest(
        source="llm-d-epp",
        input_path=EXAMPLES / "llmd_epp" / "metrics.txt",
        store_path=db,
    )
    assert res.request_count == 0
    assert res.metric_count == 17

    # labels가 JSON으로 직렬화되었는지 확인
    import duckdb
    con = duckdb.connect(str(db), read_only=True)
    rows = con.execute(
        "SELECT name, labels FROM metrics_ts WHERE name = 'inference_model_request_total' ORDER BY labels"
    ).fetchall()
    con.close()
    assert len(rows) == 3
    for _, labels in rows:
        decoded = json.loads(labels)
        assert "model" in decoded


@pytest.mark.parametrize("adapter_name", ["llm-d-gateway", "llm-d-epp", "vllm-prom"])
def test_adapter_registered(adapter_name: str) -> None:
    from lm_workloads.ingestion.registry import get_adapter, list_adapters

    assert adapter_name in list_adapters()
    ad = get_adapter(adapter_name)
    assert ad.name == adapter_name
