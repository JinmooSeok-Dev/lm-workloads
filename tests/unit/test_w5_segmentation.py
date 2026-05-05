"""W5: tenant/session/OTel context segmentation.

vLLM request log adapter가 tenant_id, session_id, traceparent을 인식해서
RawEvent → RequestRow → DuckDB까지 전파되는지 검증.
"""

from __future__ import annotations

import json
from pathlib import Path

from lm_workloads.ingestion.vllm_request_log import (
    VllmRequestLogAdapter,
    _parse_traceparent,
    _resolve_otel_context,
)
from lm_workloads.normalize.derive import to_request_rows
from lm_workloads.normalize.store import DuckDBStore


def test_parse_traceparent_valid() -> None:
    tp = "00-0123456789abcdef0123456789abcdef-fedcba9876543210-01"
    t, s = _parse_traceparent(tp)
    assert t == "0123456789abcdef0123456789abcdef"
    assert s == "fedcba9876543210"


def test_parse_traceparent_invalid() -> None:
    assert _parse_traceparent("not-a-traceparent") == (None, None)
    assert _parse_traceparent("00-short-short-01") == (None, None)
    assert _parse_traceparent(None) == (None, None)


def test_resolve_otel_prefers_traceparent_over_individual_keys() -> None:
    obj = {
        "traceparent": "00-0123456789abcdef0123456789abcdef-fedcba9876543210-01",
        "trace_id": "ignored-fallback",
        "span_id": "ignored",
    }
    t, s = _resolve_otel_context(obj)
    assert t == "0123456789abcdef0123456789abcdef"
    assert s == "fedcba9876543210"


def test_resolve_otel_falls_back_to_individual_keys() -> None:
    obj = {"trace_id": "abc", "x-span-id": "def"}
    t, s = _resolve_otel_context(obj)
    assert t == "abc" and s == "def"


def _write_log(tmp_path: Path, lines: list[dict]) -> Path:
    p = tmp_path / "log.ndjson"
    p.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return p


def test_vllm_log_extracts_tenant_session_trace(tmp_path) -> None:
    log = _write_log(tmp_path, [{
        "timestamp": "2025-01-01T00:00:00Z",
        "request_id": "r1",
        "tenant_id": "acme",
        "session_id": "sess-42",
        "traceparent": "00-aabbccddeeff00112233445566778899-1122334455667788-01",
        "prompt_tokens": 100, "completion_tokens": 50,
        "model": "test",
    }])
    events = list(VllmRequestLogAdapter().stream_events(log))
    assert len(events) == 1
    e = events[0]
    assert e.tenant == "acme"
    assert e.session_id == "sess-42"
    assert e.trace_id == "aabbccddeeff00112233445566778899"
    assert e.span_id == "1122334455667788"


def test_request_row_carries_segmentation_fields(tmp_path) -> None:
    log = _write_log(tmp_path, [{
        "timestamp": "2025-01-01T00:00:00Z",
        "request_id": "r1",
        "x-tenant-id": "tenant-A",
        "x-session-id": "s1",
        "trace_id": "deadbeef",
        "span_id": "cafe",
        "prompt_tokens": 100, "completion_tokens": 50,
        "model": "test",
    }])
    events = list(VllmRequestLogAdapter().stream_events(log))
    rows = list(to_request_rows(events, source="vllm-log"))
    assert len(rows) == 1
    r = rows[0]
    assert r.tenant == "tenant-A"
    assert r.session_id == "s1"
    assert r.trace_id == "deadbeef"
    assert r.span_id == "cafe"


def test_duckdb_store_persists_segmentation(tmp_path) -> None:
    log = _write_log(tmp_path, [{
        "timestamp": "2025-01-01T00:00:00Z",
        "request_id": "r1",
        "tenant": "acme",
        "session_id": "sess",
        "prompt_tokens": 100, "completion_tokens": 50,
        "model": "test",
    }])
    events = list(VllmRequestLogAdapter().stream_events(log))
    rows = list(to_request_rows(events, source="vllm-log"))

    store = DuckDBStore(tmp_path / "store.duckdb")
    store.upsert_requests(rows)
    df = store.query_requests(source="vllm-log")
    store.close()

    assert "tenant" in df.columns
    assert "session_id" in df.columns
    assert df.iloc[0]["tenant"] == "acme"
    assert df.iloc[0]["session_id"] == "sess"


def test_llmd_gateway_extracts_tenant_and_traceparent(tmp_path) -> None:
    from lm_workloads.ingestion.llmd_gateway import LlmdGatewayLogAdapter, _resolve_otel

    log = tmp_path / "envoy.ndjson"
    log.write_text(
        json.dumps({
            "start_time": "2025-01-01T00:00:00Z",
            "request_id": "r1",
            "x-tenant-id": "acme",
            "x-session-id": "s1",
            "traceparent": "00-aabbccddeeff00112233445566778899-1122334455667788-01",
            "response_code": 200,
            "duration": 800,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "model": "test",
            "path": "/v1/completions",
        }) + "\n",
        encoding="utf-8",
    )
    events = list(LlmdGatewayLogAdapter().stream_events(log))
    assert len(events) == 1
    e = events[0]
    assert e.tenant == "acme"
    assert e.session_id == "s1"
    assert e.trace_id == "aabbccddeeff00112233445566778899"
    assert e.span_id == "1122334455667788"

    # 헬퍼 단독 테스트
    t, s = _resolve_otel({"trace_id": "abc", "span_id": "def"})
    assert t == "abc" and s == "def"


def test_legacy_store_migration_adds_columns(tmp_path) -> None:
    """기존에 tenant 컬럼이 없던 store도 ALTER TABLE IF NOT EXISTS로 자동 추가된다."""
    import duckdb
    legacy_path = tmp_path / "legacy.duckdb"
    conn = duckdb.connect(str(legacy_path))
    # 구버전 schema (W5 컬럼 없음)
    conn.execute("""
        CREATE TABLE requests (
          source VARCHAR NOT NULL, req_id VARCHAR NOT NULL,
          conversation_id VARCHAR, turn_idx INTEGER,
          started_at TIMESTAMP NOT NULL, completed_at TIMESTAMP,
          input_tokens INTEGER, output_tokens INTEGER, cached_tokens INTEGER,
          ttft_ms DOUBLE, e2e_ms DOUBLE, itl_ms DOUBLE,
          status VARCHAR, model VARCHAR, route VARCHAR,
          PRIMARY KEY (source, req_id, started_at)
        )
    """)
    conn.close()

    # 새 코드로 같은 store 열기 → ALTER TABLE이 컬럼을 추가해야 함
    store = DuckDBStore(legacy_path)
    cols = store.conn.execute("DESCRIBE requests").fetchall()
    col_names = {row[0] for row in cols}
    store.close()
    assert {"tenant", "session_id", "trace_id", "span_id"} <= col_names
