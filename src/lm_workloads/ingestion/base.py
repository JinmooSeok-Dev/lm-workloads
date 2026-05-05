"""Ingestion 추상 — 모든 어댑터가 구현해야 하는 공통 인터페이스.

새 서빙 시스템(KServe, Dynamo, Triton, TRT-LLM)을 추가할 때는
IngestionAdapter를 서브클래싱하고 pyproject.toml의
[project.entry-points."lm_workloads.adapters"]에 등록한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class RawEvent(BaseModel):
    """단일 요청 또는 요청 라이프사이클 이벤트의 정규화 직전 표현."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    ts: datetime
    kind: Literal["request_start", "request_end", "metric"]
    req_id: str | None = None
    conversation_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    itl_ms: float | None = None
    status: Literal["success", "error", "timeout", "cancelled"] | None = None
    model: str | None = None
    route: str | None = None
    # multi-tenant / session segmentation (W5)
    tenant: str | None = None
    session_id: str | None = None
    # OTel context (W5; W3C traceparent → trace-id / parent-id)
    trace_id: str | None = None
    span_id: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class MetricSample(BaseModel):
    """Prometheus 시계열 1 sample."""

    model_config = ConfigDict(extra="forbid")

    ts: datetime
    name: str
    labels: dict[str, str] = Field(default_factory=dict)
    value: float


class IngestionAdapter(ABC):
    """모든 ingestion 어댑터의 공통 ABC.

    구현체는 둘 중 하나(또는 둘 다)를 의미 있게 반환한다:
      - stream_events: 개별 요청 단위 (request log 어댑터)
      - stream_metrics: Prometheus 시계열 (metrics-only 어댑터)
    """

    name: ClassVar[str]

    @abstractmethod
    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        ...

    @abstractmethod
    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        ...

    def health_check(self) -> bool:
        return True
