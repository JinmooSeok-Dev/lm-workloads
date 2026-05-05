"""ProdStack router 어댑터 단위 테스트."""

from __future__ import annotations

from pathlib import Path

import pytest

from lm_workloads.ingestion import (
    ProdStackRouterLogAdapter,
    ProdStackRouterPromAdapter,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "prodstack"


def test_router_log_parses_requests() -> None:
    ad = ProdStackRouterLogAdapter()
    events = list(ad.stream_events(EXAMPLES / "router_log.ndjson"))
    assert len(events) == 4

    e0 = events[0]
    assert e0.req_id == "ps-001"
    assert e0.input_tokens == 420
    assert e0.output_tokens == 140
    assert e0.cached_tokens == 0
    assert e0.status == "success"
    assert e0.ttft_ms == 110.0
    assert e0.e2e_ms == 810.0
    assert e0.route == "/v1/chat/completions"
    assert e0.model == "qwen2.5-7b"
    assert e0.conversation_id == "conv-1"
    # selected_target은 raw에 보존
    assert e0.raw.get("selected_target") == "vllm-pod-0"


def test_router_log_504_maps_to_timeout() -> None:
    ad = ProdStackRouterLogAdapter()
    events = list(ad.stream_events(EXAMPLES / "router_log.ndjson"))
    timed = [e for e in events if e.status == "timeout"]
    assert len(timed) == 1
    assert timed[0].req_id == "ps-004"


def test_router_prom_filters_metrics() -> None:
    ad = ProdStackRouterPromAdapter()
    samples = list(ad.stream_metrics(EXAMPLES / "router_metrics.txt"))
    names = {s.name for s in samples}
    assert "some_unrelated_metric" not in names
    assert "vllm_router_request_total" in names
    assert "vllm_router_request_duration_seconds_bucket" in names
    assert "vllm_router_queue_size_seconds_bucket" in names


@pytest.mark.parametrize("name", ["prodstack-router-log", "prodstack-router-prom"])
def test_router_adapters_registered(name: str) -> None:
    from lm_workloads.ingestion.registry import get_adapter, list_adapters

    assert name in list_adapters()
    assert get_adapter(name).name == name
