"""vLLM production-stack router 어댑터.

production-stack의 router 서비스는:
  1. `/metrics` Prometheus endpoint  (vllm_router_*, vllm_proxy_* 메트릭)
  2. NDJSON access log (요청별 metadata, 라우팅 결정 헤더 포함)

본 어댑터는 두 가지 모두 제공:
  - ``prodstack-router-prom`` : 메트릭 추출
  - ``prodstack-router-log``  : 요청 단위 RawEvent 추출

라우팅 결정 자체(KV-aware, prefix-aware 등)는 서버 동작 결과라 본 프로젝트
범위 밖. 사용자 요청 패턴 추출에 의미 있는 메트릭만 필터한다.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from .base import IngestionAdapter, MetricSample, RawEvent
from .llmd_gateway import _http_status_to_status
from .prometheus_base import PrometheusAdapterBase
from .vllm_request_log import (
    _normalize_status,
    _parse_ts,
    _pick,
    _to_float,
    _to_int,
)


# ────────────────────────────────────────────────────────────────────────────
# 1) Prometheus 메트릭 (router 자체)
# ────────────────────────────────────────────────────────────────────────────

class ProdStackRouterPromAdapter(PrometheusAdapterBase):
    name: ClassVar[str] = "prodstack-router-prom"

    METRIC_FILTERS: ClassVar[tuple[str, ...]] = (
        "vllm_router_request",        # 요청 카운트/latency
        "vllm_router_queue",          # router 대기열
        "vllm_proxy_request",         # 일부 빌드는 vllm_proxy_* prefix
        "vllm_proxy_target_qps",
        "router_request",             # 미명시 prefix 폴백
    )


# ────────────────────────────────────────────────────────────────────────────
# 2) NDJSON access log
# ────────────────────────────────────────────────────────────────────────────

_REQ_ID_KEYS = ("request_id", "req_id", "x_request_id", "x-request-id")
_TS_KEYS = ("start_time", "ts", "timestamp", "@timestamp", "time")
_PATH_KEYS = ("path", "endpoint", "request_path")
_STATUS_CODE_KEYS = ("response_code", "status_code", "status")
_DURATION_KEYS = ("duration_ms", "duration", "latency_ms", "e2e_ms")
_TTFT_KEYS = ("ttft_ms", "first_token_ms", "time_to_first_token_ms")
_PROMPT_TOK_KEYS = ("prompt_tokens", "input_tokens", "x_prompt_tokens")
_OUTPUT_TOK_KEYS = ("completion_tokens", "output_tokens", "x_completion_tokens")
_CACHED_TOK_KEYS = ("cached_tokens", "x_cached_tokens", "prompt_tokens_details_cached_tokens")
_CONV_KEYS = ("conversation_id", "x_conversation_id", "x-conversation-id", "session_id")
_MODEL_KEYS = ("model", "x_model", "x-model", "served_model_name")
_UPSTREAM_KEYS = ("upstream_host", "selected_target", "target_pod")


class ProdStackRouterLogAdapter(IngestionAdapter):
    """production-stack router NDJSON access log → RawEvent."""

    name: ClassVar[str] = "prodstack-router-log"

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        if isinstance(source, dict):
            raise ValueError("ProdStackRouterLogAdapter expects file path source")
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

                http_code = _pick(obj, _STATUS_CODE_KEYS)
                status = (
                    _http_status_to_status(http_code)
                    or _normalize_status(obj.get("outcome"))
                )

                # router는 upstream_host도 보존 (분석에 유용한 메타)
                upstream = _pick(obj, _UPSTREAM_KEYS)
                if upstream is not None:
                    obj.setdefault("_upstream_host", upstream)

                yield RawEvent(
                    event_id=f"{path.name}:{lineno}",
                    ts=ts,
                    kind="request_end",
                    req_id=str(req_id),
                    conversation_id=_pick(obj, _CONV_KEYS),
                    input_tokens=_to_int(_pick(obj, _PROMPT_TOK_KEYS)),
                    output_tokens=_to_int(_pick(obj, _OUTPUT_TOK_KEYS)),
                    cached_tokens=_to_int(_pick(obj, _CACHED_TOK_KEYS)),
                    ttft_ms=_to_float(_pick(obj, _TTFT_KEYS)),
                    e2e_ms=_to_float(_pick(obj, _DURATION_KEYS)),
                    status=status,
                    model=_pick(obj, _MODEL_KEYS),
                    route=_pick(obj, _PATH_KEYS),
                    raw=obj,
                )

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        return iter(())
