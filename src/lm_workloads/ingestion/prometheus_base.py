"""Prometheus exposition 형식 파서 base.

vLLM `/metrics`, llm-d EPP `/metrics` 등 모든 Prometheus 텍스트 source의 공통 base.
서브클래스는 이름 prefix 필터(METRIC_FILTERS)와 어댑터 name만 정의한다.

지원하는 source 형태:
  - http://host/metrics       : HTTP fetch
  - file://path/to/dump       : 파일 path
  - /absolute/path or ./rel   : 파일 path (URL scheme 없으면)

stream_metrics만 의미 있고 stream_events는 빈 iterator (메트릭 only 어댑터).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

from .base import IngestionAdapter, MetricSample, RawEvent


# Prometheus 텍스트 한 줄: name{label1="v1",label2="v2"} value [timestamp_ms]
_METRIC_LINE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[^\s]+)"
    r"(?:\s+(?P<ts>\d+))?$"
)
_LABEL_KV = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def _parse_line(line: str) -> tuple[str, dict[str, str], float, int | None] | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    m = _METRIC_LINE.match(line)
    if not m:
        return None
    name = m.group("name")
    labels: dict[str, str] = {}
    if m.group("labels"):
        for k, v in _LABEL_KV.findall(m.group("labels")):
            labels[k] = v.replace(r"\"", '"').replace(r"\\", "\\")
    raw_value = m.group("value")
    if raw_value in {"+Inf", "Inf"}:
        value = float("inf")
    elif raw_value == "-Inf":
        value = float("-inf")
    elif raw_value == "NaN":
        value = float("nan")
    else:
        try:
            value = float(raw_value)
        except ValueError:
            return None
    ts_ms = int(m.group("ts")) if m.group("ts") else None
    return name, labels, value, ts_ms


def parse_prometheus_text(
    text: str,
    *,
    name_prefixes: tuple[str, ...] = (),
    fetched_at: datetime | None = None,
) -> Iterator[MetricSample]:
    """Prometheus exposition 텍스트 → MetricSample 스트림."""
    fallback_ts = fetched_at or datetime.now(timezone.utc)
    for line in text.splitlines():
        parsed = _parse_line(line)
        if parsed is None:
            continue
        name, labels, value, ts_ms = parsed
        if name_prefixes and not any(name.startswith(p) for p in name_prefixes):
            continue
        ts = (
            datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
            if ts_ms is not None
            else fallback_ts
        )
        yield MetricSample(ts=ts, name=name, labels=labels, value=value)


def _fetch_text(source: str | Path | dict[str, Any]) -> str:
    """source URL/path 에서 Prometheus 텍스트 가져오기."""
    if isinstance(source, dict):
        raise ValueError("dict source는 prometheus 어댑터에서 미지원")
    s = str(source)
    if s.startswith(("http://", "https://")):
        import urllib.request
        with urllib.request.urlopen(s, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")
    if s.startswith("file://"):
        s = s[len("file://"):]
    return Path(s).read_text(encoding="utf-8")


class PrometheusAdapterBase(IngestionAdapter):
    """Prometheus 메트릭 source의 공통 동작.

    서브클래스가 다음을 override:
      - ``name``: 어댑터 식별자 (예: "vllm-prom")
      - ``METRIC_FILTERS``: 추출할 메트릭 이름 prefix 튜플
    """

    name: ClassVar[str] = "prometheus"
    METRIC_FILTERS: ClassVar[tuple[str, ...]] = ()

    def stream_events(self, source: str | Path | dict[str, Any]) -> Iterator[RawEvent]:
        return iter(())

    def stream_metrics(self, source: str | Path | dict[str, Any]) -> Iterator[MetricSample]:
        text = _fetch_text(source)
        yield from parse_prometheus_text(
            text,
            name_prefixes=self.METRIC_FILTERS,
            fetched_at=datetime.now(timezone.utc),
        )
