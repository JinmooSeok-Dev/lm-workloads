"""vLLM request log 파서.

vLLM은 운영 모드에서 요청별 NDJSON 로그를 떨굴 수 있다 (또는 OpenAI access log).
이 어댑터는 NDJSON 1순위, 평문 line 형식 fallback으로 파싱한다.

지원하는 NDJSON 필드 (모두 선택, 알려진 케이스만 매핑):
  ts | timestamp | time         (ISO8601 또는 epoch sec)
  request_id | req_id | id
  conversation_id | session_id
  model
  route | endpoint | path
  prompt_tokens | input_tokens
  completion_tokens | output_tokens | generated_tokens
  cached_tokens | cached_prompt_tokens
  ttft_ms | first_token_ms
  e2e_ms | latency_ms | duration_ms
  itl_ms | inter_token_latency_ms
  status | finish_reason

알려지지 않은 키는 raw 필드에 그대로 보존한다.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

from .base import IngestionAdapter, MetricSample, RawEvent

_TS_KEYS = ("ts", "timestamp", "time", "started_at")
_REQID_KEYS = ("request_id", "req_id", "id")
_CONV_KEYS = ("conversation_id", "conv_id")
_SESSION_KEYS = ("session_id", "x-session-id")
_INPUT_TOK_KEYS = ("prompt_tokens", "input_tokens", "num_prompt_tokens")
_OUTPUT_TOK_KEYS = ("completion_tokens", "output_tokens", "generated_tokens", "num_generated_tokens")
_CACHED_TOK_KEYS = ("cached_tokens", "cached_prompt_tokens", "num_cached_tokens")
_TTFT_KEYS = ("ttft_ms", "first_token_ms", "time_to_first_token_ms")
_E2E_KEYS = ("e2e_ms", "latency_ms", "duration_ms", "request_latency_ms")
_ITL_KEYS = ("itl_ms", "inter_token_latency_ms", "tpot_ms")
_STATUS_KEYS = ("status", "finish_reason", "outcome")
_MODEL_KEYS = ("model", "model_name")
_ROUTE_KEYS = ("route", "endpoint", "path")
# W5: tenant + OTel context
_TENANT_KEYS = ("tenant", "tenant_id", "x-tenant-id", "user_id", "x-user-id", "org_id")
_TRACEPARENT_KEYS = ("traceparent", "x-traceparent", "trace_parent")
_TRACE_ID_KEYS = ("trace_id", "x-trace-id", "trace.id")
_SPAN_ID_KEYS = ("span_id", "x-span-id", "parent_id", "trace.span_id")


def _pick(d: dict[str, Any], keys: Iterable[str]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _parse_ts(v: Any) -> datetime:
    if isinstance(v, (int, float)):
        # 합리적 epoch sec 범위가 아니면 ms로 가정
        if v > 1e12:
            v = v / 1000.0
        return datetime.fromtimestamp(float(v), tz=timezone.utc)
    if isinstance(v, str):
        # 'Z' suffix 호환
        s = v.replace("Z", "+00:00")
        return datetime.fromisoformat(s)
    raise ValueError(f"unsupported timestamp: {v!r}")


def _normalize_status(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).lower()
    if s in {"ok", "success", "stop", "length", "completed"}:
        return "success"
    if s in {"error", "fail", "failed", "exception"}:
        return "error"
    if s in {"timeout", "timed_out"}:
        return "timeout"
    if s in {"cancel", "cancelled", "canceled"}:
        return "cancelled"
    return None


class VllmRequestLogAdapter(IngestionAdapter):
    """vLLM NDJSON request log → RawEvent stream."""

    name: ClassVar[str] = "vllm-log"

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        path = Path(source) if not isinstance(source, dict) else None
        if path is None:
            raise ValueError("VllmRequestLogAdapter expects a file path source")

        with path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # 평문 fallback은 W2에서 추가; 현재는 NDJSON만 지원
                    continue
                if not isinstance(obj, dict):
                    continue

                ts_raw = _pick(obj, _TS_KEYS)
                if ts_raw is None:
                    continue
                ts = _parse_ts(ts_raw)
                req_id = _pick(obj, _REQID_KEYS)
                event_id = f"{path.name}:{lineno}"

                trace_id, span_id = _resolve_otel_context(obj)
                yield RawEvent(
                    event_id=event_id,
                    ts=ts,
                    kind="request_end",
                    req_id=str(req_id) if req_id is not None else None,
                    conversation_id=_pick(obj, _CONV_KEYS),
                    input_tokens=_to_int(_pick(obj, _INPUT_TOK_KEYS)),
                    output_tokens=_to_int(_pick(obj, _OUTPUT_TOK_KEYS)),
                    cached_tokens=_to_int(_pick(obj, _CACHED_TOK_KEYS)),
                    ttft_ms=_to_float(_pick(obj, _TTFT_KEYS)),
                    e2e_ms=_to_float(_pick(obj, _E2E_KEYS)),
                    itl_ms=_to_float(_pick(obj, _ITL_KEYS)),
                    status=_normalize_status(_pick(obj, _STATUS_KEYS)),
                    model=_pick(obj, _MODEL_KEYS),
                    route=_pick(obj, _ROUTE_KEYS),
                    tenant=_pick(obj, _TENANT_KEYS),
                    session_id=_pick(obj, _SESSION_KEYS),
                    trace_id=trace_id,
                    span_id=span_id,
                    raw=obj,
                )

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        # request log 어댑터는 시계열 메트릭을 내지 않는다.
        return iter(())


def _parse_traceparent(value: Any) -> tuple[str | None, str | None]:
    """W3C traceparent ``00-<trace_id>-<span_id>-<flags>`` → (trace_id, span_id)."""
    if not isinstance(value, str):
        return None, None
    parts = value.strip().split("-")
    if len(parts) != 4:
        return None, None
    _version, trace_id, span_id, _flags = parts
    if len(trace_id) != 32 or len(span_id) != 16:
        return None, None
    return trace_id, span_id


def _resolve_otel_context(obj: dict[str, Any]) -> tuple[str | None, str | None]:
    """traceparent / 개별 trace_id+span_id 둘 다 지원."""
    tp = _pick(obj, _TRACEPARENT_KEYS)
    if tp is not None:
        t, s = _parse_traceparent(tp)
        if t is not None:
            return t, s
    return _pick(obj, _TRACE_ID_KEYS), _pick(obj, _SPAN_ID_KEYS)


def _to_int(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
