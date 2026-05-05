"""RawEvent → RequestRow 정규화 + multi-turn 휴리스틱.

turn_idx 부여 정책:
  - conversation_id가 있는 이벤트끼리 그룹화
  - 그룹 내에서 ts(시간) 오름차순으로 정렬 → 0, 1, 2, ... turn_idx 부여
  - conversation_id가 None인 이벤트는 turn_idx=0 (단일 턴 가정)

이 함수는 stream 친화 인터페이스이지만, turn_idx 결정에 그룹 정렬이 필요하므로
구현상 events를 일단 메모리에 모은 뒤 정렬·부여 후 yield 한다 (수십만 행 규모는 무리 없음).
W4+ 대용량 대응 시 store 단계 SQL ROW_NUMBER 후처리로 옮길 수 있다.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import timedelta

from ..ingestion.base import RawEvent
from .schema import RequestRow


def to_request_rows(events: Iterable[RawEvent], *, source: str) -> Iterator[RequestRow]:
    """RawEvent 스트림 → RequestRow 스트림 (turn_idx 부여 포함)."""
    buffered = [ev for ev in events if ev.kind == "request_end" and ev.req_id is not None]

    # conversation 그룹별 ts 정렬 → turn_idx 부여
    turn_idx_map: dict[str, int] = {}
    by_conv: dict[str, list[RawEvent]] = {}
    for ev in buffered:
        if ev.conversation_id:
            by_conv.setdefault(ev.conversation_id, []).append(ev)

    for _conv_id, group in by_conv.items():
        group.sort(key=lambda e: e.ts)
        for i, ev in enumerate(group):
            turn_idx_map[ev.event_id] = i

    for ev in buffered:
        completed_at = None
        if ev.e2e_ms is not None:
            completed_at = ev.ts + timedelta(milliseconds=float(ev.e2e_ms))

        yield RequestRow(
            source=source,
            req_id=ev.req_id,
            conversation_id=ev.conversation_id,
            turn_idx=turn_idx_map.get(ev.event_id, 0 if ev.conversation_id else None),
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
            tenant=ev.tenant,
            session_id=ev.session_id,
            trace_id=ev.trace_id,
            span_id=ev.span_id,
        )
