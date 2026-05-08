"""W7+: LiteLLM proxy + HashEmbedder + SemanticClusterDiscoverer e2e.

prompt 본문 의미 차이로 클러스터가 분리되는지 (token 길이가 비슷하더라도) 확인.
본문은 어댑터/Embedder 메모리 안에서만 사용되어야 하며 raw/store 어디에도 텍스트가
저장되지 않아야 한다.
"""

from __future__ import annotations

import json
from pathlib import Path

from lm_workloads.analysis.embedder import HashEmbedder, pack_vec
from lm_workloads.analysis.semantic_cluster import (
    SemanticClusterDiscoverer,
    SemanticDiscoveryConfig,
)
from lm_workloads.ingestion.litellm_proxy import LitellmProxyAdapter
from lm_workloads.normalize.derive import to_request_rows
from lm_workloads.normalize.store import DuckDBStore, EmbeddingRow


def _write_two_topic_jsonl(path: Path, n: int = 20) -> None:
    lines = []
    for i in range(n):
        if i % 2 == 0:
            text = "explain pagedattention vllm scheduler kv cache memory management"
            in_t, out_t = 200 + i, 80
        else:
            text = "write a haiku about kubernetes pods deployments"
            in_t, out_t = 50 + i, 30
        lines.append(json.dumps({
            "timestamp": f"2025-05-06T10:{i:02d}:00Z",
            "litellm_call_id": f"q{i:02d}",
            "model": "x",
            "messages": [{"role": "user", "content": text}],
            "usage": {"prompt_tokens": in_t, "completion_tokens": out_t},
            "response_time_ms": 1500,
            "status": "success",
        }))
    path.write_text("\n".join(lines), encoding="utf-8")


def test_semantic_cluster_separates_by_intent(tmp_path: Path) -> None:
    src = tmp_path / "litellm.jsonl"
    _write_two_topic_jsonl(src, n=20)

    embedder = HashEmbedder(n_features=128)
    adapter = LitellmProxyAdapter(embedder=embedder)
    events = list(adapter.stream_events(src))
    rows = list(to_request_rows(events, source="litellm-proxy"))

    # raw에 본문 텍스트가 흘러가지 않아야 함
    for ev in events:
        assert "messages" not in ev.raw
        assert "prompt" not in ev.raw

    # 모든 요청에 대해 임베딩이 수집되어야 함
    assert len(adapter.embeddings) == 20

    store = DuckDBStore(tmp_path / "store.duckdb")
    store.upsert_requests(rows)
    erows = [
        EmbeddingRow(
            source="litellm-proxy",
            req_id=k,
            model_id=embedder.model_id,
            dim=embedder.dim,
            vec=pack_vec(v),
        )
        for k, v in adapter.embeddings.items()
    ]
    store.upsert_embeddings(erows)

    ids, mat, model_id = store.query_embedding_matrix(source="litellm-proxy")
    requests_df = store.query_requests(source="litellm-proxy")
    assert mat.shape == (20, 128)
    assert model_id and model_id.startswith("hash:")
    assert len(requests_df) == 20

    discoverer = SemanticClusterDiscoverer(
        SemanticDiscoveryConfig(persist_discovered=False, min_samples=10, k_range=(2, 4))
    )
    report = discoverer.discover(
        req_ids=ids,
        embeddings=mat,
        requests_df=requests_df,
        run_id="t1",
    )

    # 두 개의 의도(pagedattention / kubernetes haiku) → 정확히 2 클러스터
    assert report.n_clusters == 2
    assert report.silhouette_overall is not None
    assert report.silhouette_overall > 0.5
    assert len(report.cases) == 2

    # discovered case ID가 semantic prefix를 가져야 함
    for case in report.cases:
        assert case.id.startswith("discovered.semantic.t1.cluster-")
        assert case.source == "discovered"
        assert "semantic" in case.tags

    store.close()


def test_semantic_cluster_persist_discovered(tmp_path: Path, monkeypatch) -> None:
    """persist_discovered=True면 discovered.jsonl에 append되는지 확인."""
    discovered_path = tmp_path / "discovered.jsonl"
    monkeypatch.setattr(
        "lm_workloads.spec.catalog._DEFAULT_DISCOVERED_JSONL", discovered_path
    )

    src = tmp_path / "litellm.jsonl"
    _write_two_topic_jsonl(src, n=20)

    embedder = HashEmbedder(n_features=128)
    adapter = LitellmProxyAdapter(embedder=embedder)
    events = list(adapter.stream_events(src))
    rows = list(to_request_rows(events, source="litellm-proxy"))

    store = DuckDBStore(tmp_path / "store.duckdb")
    store.upsert_requests(rows)
    erows = [
        EmbeddingRow(
            source="litellm-proxy",
            req_id=k,
            model_id=embedder.model_id,
            dim=embedder.dim,
            vec=pack_vec(v),
        )
        for k, v in adapter.embeddings.items()
    ]
    store.upsert_embeddings(erows)
    ids, mat, _ = store.query_embedding_matrix(source="litellm-proxy")
    requests_df = store.query_requests(source="litellm-proxy")

    discoverer = SemanticClusterDiscoverer(
        SemanticDiscoveryConfig(persist_discovered=True, min_samples=10, k_range=(2, 4))
    )
    report = discoverer.discover(
        req_ids=ids, embeddings=mat, requests_df=requests_df, run_id="t2"
    )
    assert len(report.cases) >= 1

    assert discovered_path.exists()
    written = [
        json.loads(line)
        for line in discovered_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    semantic_rows = [w for w in written if "semantic" in w.get("tags", [])]
    assert len(semantic_rows) == len(report.cases)

    store.close()


def test_embedder_off_does_not_collect_embeddings(tmp_path: Path) -> None:
    """embedder 미주입이면 embeddings 딕셔너리는 비어있고 raw도 깨끗."""
    src = tmp_path / "litellm.jsonl"
    _write_two_topic_jsonl(src, n=4)

    adapter = LitellmProxyAdapter()  # embedder=None
    events = list(adapter.stream_events(src))
    assert len(events) == 4
    assert adapter.embeddings == {}
    for ev in events:
        assert "messages" not in ev.raw
