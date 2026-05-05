"""Mooncake conversation_trace.jsonl → RawEvent stream.

Schema: ``{timestamp, input_length, output_length, hash_ids}``
hash_ids는 KV cache prefix block ID. 첫 element가 같은 라인끼리 prefix sharing 추정.

source: manifest entry id (e.g., "mooncake-fast25-conv"). 첫 호출 시 fetch.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, ClassVar

from ..datasets.manifest import ensure_local
from ..datasets.manifest import find as find_dataset
from .base import IngestionAdapter, MetricSample, RawEvent

_EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)


class MooncakeTraceAdapter(IngestionAdapter):
    """Mooncake conversation/toolagent trace JSONL → RawEvent."""

    name: ClassVar[str] = "mooncake-trace"

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        path = self._resolve(source)
        case_id, case_stage = self._labels(source)
        route_label = source if isinstance(source, str) and not Path(source).exists() else str(path.stem)

        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue

                ts_ms = obj.get("timestamp")
                if ts_ms is None:
                    continue
                ts = _EPOCH + timedelta(milliseconds=float(ts_ms))

                hash_ids = obj.get("hash_ids") or []
                # conversation_id를 첫 hash로 정의 → 같은 prefix를 공유하는 행끼리 묶임
                conv_id = f"prefix-{hash_ids[0]}" if isinstance(hash_ids, list) and hash_ids else None
                cached = (len(hash_ids) - 1) * 16 if isinstance(hash_ids, list) and len(hash_ids) > 1 else None

                yield RawEvent(
                    event_id=f"mooncake:{i}",
                    ts=ts,
                    kind="request_end",
                    req_id=f"mooncake-{i}",
                    conversation_id=conv_id,
                    input_tokens=_to_int(obj.get("input_length")),
                    output_tokens=_to_int(obj.get("output_length")),
                    cached_tokens=cached,
                    ttft_ms=None,
                    e2e_ms=None,
                    itl_ms=None,
                    status="success",
                    model=None,
                    route=route_label,
                    raw={
                        "case_id": case_id,
                        "case_stage": case_stage,
                        "n_prefix_blocks": len(hash_ids) if isinstance(hash_ids, list) else 0,
                    },
                )

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        return iter(())

    def _resolve(self, source: str | Path | dict[str, Any]) -> Path:
        if isinstance(source, Path) or (isinstance(source, str) and Path(source).exists()):
            return Path(source)
        entry_id = source if isinstance(source, str) else str(source.get("id", ""))
        entry = find_dataset(entry_id)
        return ensure_local(entry, quiet=True)

    def _labels(self, source: str | Path | dict[str, Any]) -> tuple[str, int]:
        if isinstance(source, str) and not Path(source).exists():
            try:
                e = find_dataset(source)
                return e.case_id, e.case_stage
            except KeyError:
                pass
        return "", 0


def _to_int(v: Any) -> int | None:
    if v in (None, ""):
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None
