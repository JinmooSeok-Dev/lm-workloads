"""RawEvent → RequestRow 정규화 + 휴리스틱.

W1 minimal: RawEvent의 conversation_id/turn_idx가 있으면 그대로 사용,
없으면 None. 추후(W2~) IP/header 기반 conv 휴리스틱 추가.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Iterable, Iterator

from ..ingestion.base import RawEvent
from .schema import RequestRow


def to_request_rows(events: Iterable[RawEvent], *, source: str) -> Iterator[RequestRow]:
    """RawEvent 스트림 → RequestRow 스트림.

    request_end 이벤트만 1행으로 변환한다 (request_start는 보조 정보 또는 trace용).
    """
    for ev in events:
        if ev.kind != "request_end":
            continue
        if ev.req_id is None:
            continue

        completed_at = None
        if ev.e2e_ms is not None:
            completed_at = ev.ts + timedelta(milliseconds=float(ev.e2e_ms))

        yield RequestRow(
            source=source,
            req_id=ev.req_id,
            conversation_id=ev.conversation_id,
            turn_idx=None,
            started_at=ev.ts,
            completed_at=completed_at,
            input_tokens=ev.input_tokens,
            output_tokens=ev.output_tokens,
            cached_tokens=ev.cached_tokens,
            ttft_ms=ev.ttft_ms,
            e2e_ms=ev.e2e_ms,
            itl_ms=ev.itl_ms,
            status=ev.status,
            model=ev.model,
            route=ev.route,
        )
