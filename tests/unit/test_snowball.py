"""turn_idx + snowball 단위 테스트."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from lm_workloads.analysis.snowball import (
    SnowballParams,
    aggregate_snowball,
    detect_snowball,
    inter_turn_delay_ms,
)
from lm_workloads.ingestion.base import RawEvent
from lm_workloads.normalize.derive import to_request_rows


def _make_df_snowball(n_conv=3, turns=10, slope=200, base=500) -> pd.DataFrame:
    rows = []
    for c in range(n_conv):
        for t in range(turns):
            rows.append({
                "conversation_id": f"conv-{c}",
                "turn_idx": t,
                "input_tokens": base + slope * t,
                "started_at": datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=c * 100 + t),
                "completed_at": datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=c * 100 + t, milliseconds=500),
            })
    return pd.DataFrame(rows)


def test_detect_snowball_finds_strong_growth() -> None:
    df = _make_df_snowball(n_conv=3, turns=10, slope=200)
    hits = detect_snowball(df)
    assert len(hits) == 3
    for h in hits:
        assert h.slope > 100
        assert h.r_squared > 0.99  # 노이즈 없으니 거의 완벽


def test_detect_snowball_ignores_flat_conversations() -> None:
    df = _make_df_snowball(n_conv=3, turns=10, slope=0, base=500)
    hits = detect_snowball(df)
    assert hits == []


def test_aggregate_snowball_threshold() -> None:
    hits = detect_snowball(_make_df_snowball(n_conv=3, turns=10, slope=200))
    spec = aggregate_snowball(hits, total_conversations=3)
    assert spec is not None
    assert abs(spec.slope_tokens_per_turn - 200) < 5
    assert spec.r_squared > 0.99


def test_aggregate_snowball_below_hit_ratio() -> None:
    hits = detect_snowball(_make_df_snowball(n_conv=1, turns=10, slope=200))
    # 전체 대화 10개 중 1개만 hit → hit ratio = 0.1 < 0.3 → None
    spec = aggregate_snowball(hits, total_conversations=10)
    assert spec is None


def test_inter_turn_delay() -> None:
    df = _make_df_snowball(n_conv=2, turns=4, slope=100)
    delays = inter_turn_delay_ms(df)
    # 각 conversation 안에서 3개 delay = 2 conversations × 3
    assert len(delays) == 6
    # 모두 양수
    assert all(d >= 0 for d in delays)


def test_to_request_rows_assigns_turn_idx() -> None:
    """RawEvent 스트림에서 conversation_id 기반 turn_idx 자동 부여."""
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events = [
        RawEvent(event_id="a:1", ts=base + timedelta(seconds=10), kind="request_end",
                 req_id="r1", conversation_id="convA", input_tokens=100, output_tokens=50),
        RawEvent(event_id="a:2", ts=base + timedelta(seconds=5), kind="request_end",
                 req_id="r2", conversation_id="convA", input_tokens=80, output_tokens=40),
        RawEvent(event_id="a:3", ts=base + timedelta(seconds=20), kind="request_end",
                 req_id="r3", conversation_id="convA", input_tokens=300, output_tokens=200),
        RawEvent(event_id="a:4", ts=base, kind="request_end",
                 req_id="r4", conversation_id=None, input_tokens=50, output_tokens=20),
    ]
    rows = list(to_request_rows(events, source="test"))
    by_req = {r.req_id: r for r in rows}
    # convA: ts 5→10→20 순으로 turn 0,1,2
    assert by_req["r2"].turn_idx == 0
    assert by_req["r1"].turn_idx == 1
    assert by_req["r3"].turn_idx == 2
    # 단일턴 (conv_id=None)
    assert by_req["r4"].turn_idx is None
