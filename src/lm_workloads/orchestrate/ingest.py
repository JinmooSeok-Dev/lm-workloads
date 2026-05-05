"""Adapter → Store ingest 헬퍼.

`run_cycle`이 events 한 종류만 다루는 데 비해, ingest 단계는 두 트랙을 처리한다:
  - events 트랙(request log): RawEvent → RequestRow → requests 테이블
  - metrics 트랙(Prometheus 등): MetricSample → MetricRow → metrics_ts 테이블

어댑터는 둘 다 노출하지만 보통 한쪽만 의미 있게 채운다 (다른 쪽은 빈 iterator).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..ingestion.base import IngestionAdapter, MetricSample
from ..ingestion.registry import get_adapter
from ..normalize.derive import to_request_rows
from ..normalize.schema import MetricRow
from ..normalize.store import DuckDBStore, WorkloadStore


@dataclass
class IngestResult:
    source: str
    request_count: int
    metric_count: int


def _to_metric_rows(samples: Iterable[MetricSample], *, source: str) -> Iterable[MetricRow]:
    for s in samples:
        yield MetricRow(
            source=source,
            ts=s.ts,
            name=s.name,
            labels=json.dumps(s.labels, ensure_ascii=False) if s.labels else None,
            value=float(s.value),
        )


def ingest(
    *,
    source: str,
    input_path: str | Path,
    store_path: str | Path = "data/db/workloads.duckdb",
    adapter: IngestionAdapter | None = None,
    store: WorkloadStore | None = None,
    close_store: bool = True,
) -> IngestResult:
    """1개 source에서 events + metrics를 모두 추출해 store에 적재.

    어댑터에 무관하게 두 트랙을 모두 호출한다. 의미 없는 쪽은 빈 iterator라
    no-op으로 끝난다.
    """
    adapter = adapter or get_adapter(source)
    store = store or DuckDBStore(store_path)

    rows = list(to_request_rows(adapter.stream_events(input_path), source=source))
    n_req = store.upsert_requests(rows)

    samples = list(adapter.stream_metrics(input_path))
    metric_rows = list(_to_metric_rows(samples, source=source))
    n_metric = store.insert_metrics(metric_rows)

    if close_store:
        store.close()

    return IngestResult(source=source, request_count=n_req, metric_count=n_metric)
