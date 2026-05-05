"""llm-d gateway envoy access log 어댑터.

Envoy 표준 access log JSON 형식을 따르되, EPP가 응답 처리 시 inject한
사용자 요청 metadata(token count, conversation/tenant ID 등)도 함께 추출.

기대하는 access log 필드 (Envoy 표준 + 권장 custom):

  표준:
    start_time                   ISO8601 또는 epoch
    request_id                   x-request-id 헤더
    method                       HTTP method
    path                         e.g. /v1/chat/completions
    response_code                HTTP status
    duration                     전체 처리 ms
    upstream_host                target vLLM pod

  EPP/운영팀이 inject 권장 (없으면 None):
    prompt_tokens                응답 usage.prompt_tokens
    completion_tokens            응답 usage.completion_tokens
    cached_tokens                응답 usage.prompt_tokens_details.cached_tokens (선택)
    model                        라우팅 결정된 모델
    conversation_id / x-conversation-id
    tenant_id / x-tenant-id      (W2~ multi-tenancy)

운영팀 협조 작업 (1~2일):
  Envoy custom log format에 위 필드를 JSON으로 출력하도록 설정.
  EPP에서 응답 stream을 보고 token count를 ext_authz/ext_proc 단에서 access log에 inject.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from .base import IngestionAdapter, MetricSample, RawEvent
from .vllm_request_log import _normalize_status, _parse_ts, _pick, _to_float, _to_int

_REQ_ID_KEYS = ("request_id", "req_id", "x_request_id", "x-request-id")
_TS_KEYS = ("start_time", "timestamp", "ts", "@timestamp")
_PATH_KEYS = ("path", "request_path", "x_envoy_original_path")
_STATUS_CODE_KEYS = ("response_code", "status", "status_code")
_DURATION_KEYS = ("duration", "response_duration", "duration_ms")
_TTFT_KEYS = ("ttft_ms", "first_token_ms", "x_envoy_response_ttft_ms")
_PROMPT_TOK_KEYS = ("prompt_tokens", "input_tokens", "x_prompt_tokens")
_OUTPUT_TOK_KEYS = ("completion_tokens", "output_tokens", "x_completion_tokens")
_CACHED_TOK_KEYS = ("cached_tokens", "x_cached_tokens", "prompt_tokens_details_cached_tokens")
_CONV_KEYS = ("conversation_id", "x_conversation_id", "x-conversation-id")
_SESSION_KEYS = ("session_id", "x_session_id", "x-session-id")
_MODEL_KEYS = ("model", "x_model", "x-model", "upstream_cluster")
# W5: tenant + OTel
_TENANT_KEYS = ("tenant_id", "x_tenant_id", "x-tenant-id", "x_user_id", "x-user-id", "user_id", "org_id")
_TRACEPARENT_KEYS = ("traceparent", "x_traceparent", "x-traceparent")
_TRACE_ID_KEYS = ("trace_id", "x_trace_id", "x-trace-id")
_SPAN_ID_KEYS = ("span_id", "x_span_id", "x-span-id", "parent_id")


def _http_status_to_status(code: Any) -> str | None:
    if code is None:
        return None
    try:
        c = int(code)
    except (TypeError, ValueError):
        return None
    if 200 <= c < 300:
        return "success"
    if c == 408 or c == 504:
        return "timeout"
    if c == 499:
        return "cancelled"
    return "error"


class LlmdGatewayLogAdapter(IngestionAdapter):
    """Envoy access log NDJSON → RawEvent.

    각 line이 1개 JSON object. 알려지지 않은 필드는 raw에 보존.
    """

    name: ClassVar[str] = "llm-d-gateway"

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        if isinstance(source, dict):
            raise ValueError("LlmdGatewayLogAdapter expects file path source")
        path = Path(source)

        with path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue

                ts_raw = _pick(obj, _TS_KEYS)
                if ts_raw is None:
                    continue
                ts = _parse_ts(ts_raw)

                req_id_raw = _pick(obj, _REQ_ID_KEYS)
                if req_id_raw is None:
                    # 없으면 file:line으로 합성
                    req_id_raw = f"{path.name}:{lineno}"

                # status: HTTP code 우선, 없으면 status string
                http_code = _pick(obj, _STATUS_CODE_KEYS)
                status = (
                    _http_status_to_status(http_code)
                    or _normalize_status(obj.get("outcome"))
                )

                duration = _to_float(_pick(obj, _DURATION_KEYS))

                trace_id, span_id = _resolve_otel(obj)
                yield RawEvent(
                    event_id=f"{path.name}:{lineno}",
                    ts=ts,
                    kind="request_end",
                    req_id=str(req_id_raw),
                    conversation_id=_pick(obj, _CONV_KEYS),
                    input_tokens=_to_int(_pick(obj, _PROMPT_TOK_KEYS)),
                    output_tokens=_to_int(_pick(obj, _OUTPUT_TOK_KEYS)),
                    cached_tokens=_to_int(_pick(obj, _CACHED_TOK_KEYS)),
                    ttft_ms=_to_float(_pick(obj, _TTFT_KEYS)),
                    e2e_ms=duration,
                    status=status,
                    model=_pick(obj, _MODEL_KEYS),
                    route=_pick(obj, _PATH_KEYS),
                    tenant=_pick(obj, _TENANT_KEYS),
                    session_id=_pick(obj, _SESSION_KEYS),
                    trace_id=trace_id,
                    span_id=span_id,
                    raw=obj,
                )

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        return iter(())


def _resolve_otel(obj: dict[str, Any]) -> tuple[str | None, str | None]:
    """W3C traceparent ``00-<trace_id>-<span_id>-<flags>`` 또는 개별 키."""
    tp = _pick(obj, _TRACEPARENT_KEYS)
    if isinstance(tp, str):
        parts = tp.strip().split("-")
        if len(parts) == 4 and len(parts[1]) == 32 and len(parts[2]) == 16:
            return parts[1], parts[2]
    return _pick(obj, _TRACE_ID_KEYS), _pick(obj, _SPAN_ID_KEYS)
