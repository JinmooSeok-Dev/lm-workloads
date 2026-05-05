"""정규화된 요청/메트릭 row — DuckDB 테이블과 1:1."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

Status = Literal["success", "error", "timeout", "cancelled"]


class RequestRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str                         # adapter name ("vllm-log" 등)
    req_id: str
    conversation_id: str | None = None
    turn_idx: int | None = None

    started_at: datetime
    completed_at: datetime | None = None

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None

    ttft_ms: float | None = None
    e2e_ms: float | None = None
    itl_ms: float | None = None

    status: Status | None = None
    model: str | None = None
    route: str | None = None

    # multi-tenant / session segmentation (W5; optional)
    tenant: str | None = None
    session_id: str | None = None

    # OTel context (W5; optional)
    trace_id: str | None = None
    span_id: str | None = None


class MetricRow(BaseModel):
    """metrics_ts 테이블과 1:1. labels는 JSON 문자열로 직렬화."""

    model_config = ConfigDict(extra="forbid")

    source: str
    ts: datetime
    name: str
    labels: str | None = None       # JSON encoded {label: value}
    value: float
