"""Azure LLM Inference Trace (Splitwise dataset) → RawEvent stream.

Microsoft가 ISCA 2024 Splitwise 논문과 함께 공개한 trace.
Schema: TIMESTAMP, ContextTokens, GeneratedTokens (메타만, prompt 본문 없음).

source: manifest entry id (e.g., "azure-llm-trace-2023-conv"). 첫 호출 시 fetch.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

from ..datasets.manifest import ensure_local
from ..datasets.manifest import find as find_dataset
from .base import IngestionAdapter, MetricSample, RawEvent


def _parse_ts(s: str) -> datetime:
    s = s.strip()
    # Azure trace의 timestamp는 microsecond+를 가진 ISO8601 변종:
    #   "2023-11-16 18:15:46.6805900"  (7자리 fractional → strip)
    if "T" not in s and " " in s:
        date_part, time_part = s.split(" ", 1)
        s = f"{date_part}T{time_part}"
    if "." in s:
        head, frac = s.rsplit(".", 1)
        # tz suffix 분리
        tz = ""
        for sym in ("+", "-"):
            if sym in frac:
                idx = frac.index(sym)
                tz = frac[idx:]
                frac = frac[:idx]
                break
        if "Z" in frac:
            tz = "+00:00"
            frac = frac.replace("Z", "")
        frac = (frac + "000000")[:6]  # microsecond까지만
        s = f"{head}.{frac}{tz}"
    if not s.endswith("+00:00") and "+" not in s and not s.endswith("Z"):
        s = s + "+00:00"
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class AzureLlmTraceAdapter(IngestionAdapter):
    """Azure Public Dataset의 LLM inference trace CSV → RawEvent."""

    name: ClassVar[str] = "azure-llm-trace"

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        path = self._resolve(source)
        cmap = self._columns(source)
        ts_col = cmap.get("timestamp", "TIMESTAMP")
        in_col = cmap.get("input_tokens", "ContextTokens")
        out_col = cmap.get("output_tokens", "GeneratedTokens")

        case_id, case_stage = self._labels(source)
        route_label = source if isinstance(source, str) and not Path(source).exists() else str(path.stem)

        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                ts_raw = row.get(ts_col)
                if not ts_raw:
                    continue
                try:
                    ts = _parse_ts(ts_raw)
                except (ValueError, IndexError):
                    continue
                yield RawEvent(
                    event_id=f"azure:{i}",
                    ts=ts,
                    kind="request_end",
                    req_id=f"azure-{i}",
                    conversation_id=None,
                    input_tokens=_to_int(row.get(in_col)),
                    output_tokens=_to_int(row.get(out_col)),
                    cached_tokens=None,
                    ttft_ms=None,
                    e2e_ms=None,
                    itl_ms=None,
                    status="success",
                    model=None,
                    route=route_label,
                    raw={"case_id": case_id, "case_stage": case_stage},
                )

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        return iter(())

    def _resolve(self, source: str | Path | dict[str, Any]) -> Path:
        if isinstance(source, Path) or (isinstance(source, str) and Path(source).exists()):
            return Path(source)
        # manifest entry id로 해석
        entry_id = source if isinstance(source, str) else str(source.get("id", ""))
        entry = find_dataset(entry_id)
        return ensure_local(entry, quiet=True)

    def _columns(self, source: str | Path | dict[str, Any]) -> dict[str, str]:
        if isinstance(source, str) and not Path(source).exists():
            try:
                return find_dataset(source).columns
            except KeyError:
                pass
        return {}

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
