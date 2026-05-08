"""LiteLLM proxy access log → RawEvent stream (W7+ dogfooding 트랙).

LiteLLM proxy(`litellm`)는 모든 외부 LLM 호출을 라우팅하면서 요청별 access log를
NDJSON으로 떨군다. 사내 dogfooding(Claude Code / 사내 agent / 자체 도구가 LLM을 호출)
트래픽을 한 곳에 모아 분석하는 hub로 사용.

보안 정책 (운영 트래픽 어댑터와 다른 점):
  - prompt/response 본문은 *어댑터 메모리 안에서만* 사용해 길이를 측정 후 즉시 폐기
  - RawEvent.raw에는 본문을 절대 보존하지 않는다 (텍스트 키 stripped)
  - 길이는 token 단위가 가장 좋지만 토크나이저 의존성 회피를 위해 word/char count fallback
  - 외부 고객 데이터는 source로 받지 않는다 — proxy 라우팅 단에서 차단되어야 함

지원 NDJSON 필드 (모두 선택, 알려진 케이스만):
  - timestamp / start_time
  - request_id / litellm_call_id
  - user / user_id / metadata.user_id          → tenant
  - session_id / metadata.session_id           → session_id
  - traceparent / metadata.traceparent         → trace context
  - model / proxy_server_request.model
  - usage.prompt_tokens / usage.completion_tokens / usage.cached_tokens
  - response_time_ms / total_time / e2e_ms
  - status / response_status
  - prompt / messages                           → 길이 측정 후 폐기
  - completion / response                       → 길이 측정 후 폐기
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from .base import IngestionAdapter, MetricSample, RawEvent

if TYPE_CHECKING:  # 순환 import 회피 — analysis는 ingestion보다 위 layer
    import numpy as np

    from ..analysis.embedder import Embedder


_TS_KEYS = ("timestamp", "start_time", "ts", "@timestamp")
_REQ_ID_KEYS = ("litellm_call_id", "request_id", "id", "call_id")
_USER_KEYS = ("user", "user_id", "x-user-id")
_SESSION_KEYS = ("session_id", "x-session-id")
_TRACEPARENT_KEYS = ("traceparent", "x-traceparent")
_MODEL_KEYS = ("model",)
_DURATION_KEYS = ("response_time_ms", "total_time", "e2e_ms", "latency_ms")
_STATUS_KEYS = ("status", "response_status", "outcome")

# 본문 키 — 길이 측정 용. 측정 후 raw에서 제거.
_PROMPT_BODY_KEYS = ("prompt", "messages", "input")
_COMPLETION_BODY_KEYS = ("completion", "response", "output", "content")

# usage dict 안의 키 (OpenAI-compatible)
_USAGE_KEY = "usage"
_PROMPT_TOK_KEYS = ("prompt_tokens", "input_tokens")
_COMPLETION_TOK_KEYS = ("completion_tokens", "output_tokens", "generated_tokens")
_CACHED_TOK_KEYS = ("cached_tokens", "prompt_tokens_details_cached_tokens")


def _pick(d: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _parse_ts(v: Any) -> datetime:
    if isinstance(v, (int, float)):
        if v > 1e12:
            v = v / 1000.0
        return datetime.fromtimestamp(float(v), tz=timezone.utc)
    if isinstance(v, str):
        s = v.replace("Z", "+00:00")
        return datetime.fromisoformat(s)
    raise ValueError(f"unsupported timestamp: {v!r}")


def _length_words(value: Any) -> int | None:
    """본문 → naive word count. dict/list는 재귀."""
    if value is None:
        return None
    if isinstance(value, str):
        return len(value.split()) if value else 0
    if isinstance(value, list):
        total = 0
        for v in value:
            n = _length_words(v)
            if n is not None:
                total += n
        return total or None
    if isinstance(value, dict):
        if "content" in value:
            return _length_words(value["content"])
        total = 0
        for v in value.values():
            n = _length_words(v)
            if n is not None:
                total += n
        return total or None
    return None


def _flatten_text(value: Any) -> str:
    """본문(str/dict/list) → embed에 넣을 단일 문자열. 폐기 직전에만 호출."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_flatten_text(v) for v in value)
    if isinstance(value, dict):
        if "content" in value:
            return _flatten_text(value["content"])
        return " ".join(_flatten_text(v) for v in value.values())
    return ""


def _normalize_status(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).lower()
    if s in {"ok", "success", "stop", "length", "completed", "200"}:
        return "success"
    if s in {"error", "fail", "failed", "exception"}:
        return "error"
    if s in {"timeout", "timed_out"}:
        return "timeout"
    if s in {"cancel", "cancelled", "canceled"}:
        return "cancelled"
    if s.isdigit():
        code = int(s)
        if 200 <= code < 300:
            return "success"
        return "error"
    return None


def _resolve_otel(obj: dict[str, Any]) -> tuple[str | None, str | None]:
    tp = _pick(obj, _TRACEPARENT_KEYS)
    if isinstance(tp, str):
        parts = tp.strip().split("-")
        if len(parts) == 4 and len(parts[1]) == 32 and len(parts[2]) == 16:
            return parts[1], parts[2]
    md = obj.get("metadata") or {}
    if isinstance(md, dict):
        tp = _pick(md, _TRACEPARENT_KEYS)
        if isinstance(tp, str):
            parts = tp.strip().split("-")
            if len(parts) == 4 and len(parts[1]) == 32 and len(parts[2]) == 16:
                return parts[1], parts[2]
    return None, None


def _strip_bodies(obj: dict[str, Any]) -> dict[str, Any]:
    """본문 키 제거 후 raw 보존용 dict 반환."""
    safe = {k: v for k, v in obj.items() if k not in _PROMPT_BODY_KEYS + _COMPLETION_BODY_KEYS}
    if "metadata" in safe and isinstance(safe["metadata"], dict):
        safe["metadata"] = {
            k: v for k, v in safe["metadata"].items()
            if k not in _PROMPT_BODY_KEYS + _COMPLETION_BODY_KEYS
        }
    return safe


def _to_int(v: Any) -> int | None:
    if v in (None, ""):
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _to_float(v: Any) -> float | None:
    if v in (None, ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class LitellmProxyAdapter(IngestionAdapter):
    """LiteLLM proxy access log NDJSON → RawEvent.

    본문은 어댑터 메모리 안에서만 사용. raw에 텍스트 보존 안 함.

    `embedder`를 주입하면 prompt 본문을 stream 도중에 embed해 ``self.embeddings``
    딕셔너리(req_id → np.ndarray)에 누적한다. 본문은 embed 직후 폐기되며 raw에도
    저장되지 않는다 — pipeline은 stream 종료 후 ``embeddings``를 ``DuckDBStore.upsert_embeddings``
    로 영속한다.
    """

    name: ClassVar[str] = "litellm-proxy"

    def __init__(self, *, embedder: Embedder | None = None) -> None:
        self.embedder = embedder
        self.embeddings: dict[str, np.ndarray] = {}  # req_id → vec

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        if isinstance(source, dict):
            raise ValueError("LitellmProxyAdapter expects a file path source")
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

                req_id = _pick(obj, _REQ_ID_KEYS) or f"{path.name}:{lineno}"

                # tenant/session: top-level 우선, metadata 보조
                meta = obj.get("metadata") or {}
                if not isinstance(meta, dict):
                    meta = {}
                tenant = _pick(obj, _USER_KEYS) or _pick(meta, _USER_KEYS)
                session = _pick(obj, _SESSION_KEYS) or _pick(meta, _SESSION_KEYS)
                trace_id, span_id = _resolve_otel(obj)

                # token 우선; usage dict 우선 사용, 없으면 본문 길이로 추정
                usage = obj.get(_USAGE_KEY) or {}
                if not isinstance(usage, dict):
                    usage = {}
                input_tok = _to_int(_pick(usage, _PROMPT_TOK_KEYS) or _pick(obj, _PROMPT_TOK_KEYS))
                output_tok = _to_int(_pick(usage, _COMPLETION_TOK_KEYS) or _pick(obj, _COMPLETION_TOK_KEYS))
                cached_tok = _to_int(_pick(usage, _CACHED_TOK_KEYS) or _pick(obj, _CACHED_TOK_KEYS))

                # 본문 한 번만 추출. 길이 측정 + (선택) 임베딩 후 즉시 폐기.
                prompt_body = _pick(obj, _PROMPT_BODY_KEYS)
                completion_body = _pick(obj, _COMPLETION_BODY_KEYS)
                if input_tok is None:
                    input_tok = _length_words(prompt_body)
                if output_tok is None:
                    output_tok = _length_words(completion_body)

                if self.embedder is not None and prompt_body is not None:
                    text = _flatten_text(prompt_body)
                    if text.strip():
                        vec = self.embedder.embed_one(text)
                        self.embeddings[str(req_id)] = vec
                # 본문 변수는 다음 iteration에서 GC 대상 (raw에 저장 안 함)

                duration = _to_float(_pick(obj, _DURATION_KEYS))
                status = _normalize_status(_pick(obj, _STATUS_KEYS))
                model = _pick(obj, _MODEL_KEYS)

                # 본문 제거 후 raw 보존
                safe_raw = _strip_bodies(obj)

                yield RawEvent(
                    event_id=f"{path.name}:{lineno}",
                    ts=ts,
                    kind="request_end",
                    req_id=str(req_id),
                    conversation_id=session,  # session_id를 conversation으로 활용 (multi-turn 추론)
                    input_tokens=input_tok,
                    output_tokens=output_tok,
                    cached_tokens=cached_tok,
                    ttft_ms=None,
                    e2e_ms=duration,
                    itl_ms=None,
                    status=status,
                    model=model,
                    route=str(meta.get("endpoint") or obj.get("api_base") or ""),
                    tenant=tenant,
                    session_id=session,
                    trace_id=trace_id,
                    span_id=span_id,
                    raw=safe_raw,
                )

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        return iter(())
