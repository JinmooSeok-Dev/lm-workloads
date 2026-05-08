"""WorkloadStore — 정규화된 요청/메트릭 영속 저장.

ABC는 핵심 메서드 4개만 (upsert/query 2쌍). 백엔드 교체 시 이 ABC만 구현하면 된다.
DuckDB는 1차 구현체.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .schema import MetricRow, RequestRow

_DDL_PATH = Path(__file__).resolve().parent / "ddl.sql"


@dataclass(frozen=True)
class EmbeddingRow:
    """prompt_embeddings 테이블 1행 — 텍스트 X, 벡터(BLOB)만."""

    source: str
    req_id: str
    model_id: str
    dim: int
    vec: bytes


class WorkloadStore(ABC):
    """요청/메트릭/임베딩 저장소 추상."""

    @abstractmethod
    def upsert_requests(self, rows: Iterable[RequestRow]) -> int: ...

    @abstractmethod
    def insert_metrics(self, rows: Iterable[MetricRow]) -> int: ...

    @abstractmethod
    def upsert_embeddings(self, rows: Iterable[EmbeddingRow]) -> int: ...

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
    def query_embeddings(
        self,
        *,
        source: str | None = None,
        model_id: str | None = None,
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

    def upsert_embeddings(self, rows: Iterable[EmbeddingRow]) -> int:
        records = list(rows)
        if not records:
            return 0
        n = 0
        # parametrized INSERT OR REPLACE; BLOB은 bytes로 그대로 바인딩
        for r in records:
            self.conn.execute(
                "INSERT OR REPLACE INTO prompt_embeddings(source, req_id, model_id, dim, vec) "
                "VALUES (?, ?, ?, ?, ?)",
                [r.source, r.req_id, r.model_id, int(r.dim), r.vec],
            )
            n += 1
        return n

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

    def query_embeddings(
        self,
        *,
        source: str | None = None,
        model_id: str | None = None,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list = []
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT source, req_id, model_id, dim, vec FROM prompt_embeddings {where}"
        df = self.conn.execute(sql, params).df()
        return df

    def query_embedding_matrix(
        self,
        *,
        source: str | None = None,
        model_id: str | None = None,
    ) -> tuple[list[str], np.ndarray, str | None]:
        """편의 헬퍼 — req_id 리스트와 (N, dim) 벡터 행렬, 사용된 model_id를 반환.

        여러 model_id가 섞여 있으면 가장 흔한 1개만 사용 (semantic clustering은
        같은 임베딩 모델 내에서만 의미 있으므로).
        """
        df = self.query_embeddings(source=source, model_id=model_id)
        if df.empty:
            return [], np.zeros((0, 0), dtype=np.float32), None
        # 가장 흔한 model_id로 필터
        chosen = df["model_id"].value_counts().idxmax()
        sub = df[df["model_id"] == chosen]
        dim = int(sub["dim"].iloc[0])
        mat = np.zeros((len(sub), dim), dtype=np.float32)
        req_ids: list[str] = []
        for i, row in enumerate(sub.itertuples(index=False)):
            arr = np.frombuffer(row.vec, dtype=np.float32)
            if arr.shape[0] != dim:
                continue
            mat[i] = arr
            req_ids.append(str(row.req_id))
        return req_ids, mat[: len(req_ids)], str(chosen)

    def close(self) -> None:
        self.conn.close()
