"""WorkloadStore — 정규화된 요청/메트릭 영속 저장.

ABC는 핵심 메서드 4개만 (upsert/query 2쌍). 백엔드 교체 시 이 ABC만 구현하면 된다.
DuckDB는 1차 구현체.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from .schema import MetricRow, RequestRow

_DDL_PATH = Path(__file__).resolve().parent / "ddl.sql"


class WorkloadStore(ABC):
    """요청/메트릭 저장소 추상."""

    @abstractmethod
    def upsert_requests(self, rows: Iterable[RequestRow]) -> int: ...

    @abstractmethod
    def insert_metrics(self, rows: Iterable[MetricRow]) -> int: ...

    @abstractmethod
    def query_requests(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        source: str | None = None,
    ) -> pd.DataFrame: ...

    @abstractmethod
    def query_metrics(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        source: str | None = None,
        name_prefix: str | None = None,
    ) -> pd.DataFrame: ...

    @abstractmethod
    def close(self) -> None: ...


class DuckDBStore(WorkloadStore):
    """DuckDB 단일 파일 백엔드. 단일 writer 가정."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.path))
        self._init_schema()

    def _init_schema(self) -> None:
        ddl = _DDL_PATH.read_text(encoding="utf-8")
        for stmt in ddl.split(";"):
            s = stmt.strip()
            if s:
                self.conn.execute(s)

    def upsert_requests(self, rows: Iterable[RequestRow]) -> int:
        records = [r.model_dump() for r in rows]
        if not records:
            return 0
        df = pd.DataFrame(records)
        # upsert via INSERT OR REPLACE 키 (source, req_id, started_at)
        self.conn.register("_inbound_requests", df)
        self.conn.execute(
            "INSERT OR REPLACE INTO requests SELECT * FROM _inbound_requests"
        )
        self.conn.unregister("_inbound_requests")
        return len(records)

    def insert_metrics(self, rows: Iterable[MetricRow]) -> int:
        records = [r.model_dump() for r in rows]
        if not records:
            return 0
        df = pd.DataFrame(records)
        self.conn.register("_inbound_metrics", df)
        self.conn.execute(
            "INSERT INTO metrics_ts SELECT * FROM _inbound_metrics"
        )
        self.conn.unregister("_inbound_metrics")
        return len(records)

    def query_requests(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        source: str | None = None,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list = []
        if since is not None:
            clauses.append("started_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append("started_at < ?")
            params.append(until)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM requests {where} ORDER BY started_at"
        return self.conn.execute(sql, params).df()

    def query_metrics(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        source: str | None = None,
        name_prefix: str | None = None,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list = []
        if since is not None:
            clauses.append("ts >= ?")
            params.append(since)
        if until is not None:
            clauses.append("ts < ?")
            params.append(until)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        if name_prefix is not None:
            clauses.append("name LIKE ?")
            params.append(f"{name_prefix}%")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM metrics_ts {where} ORDER BY ts"
        return self.conn.execute(sql, params).df()

    def close(self) -> None:
        self.conn.close()
