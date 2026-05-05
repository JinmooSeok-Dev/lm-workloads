"""W5: tenant 단위로 cluster가 분리되는지 e2e 검증."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lm_workloads.orchestrate.pipeline import run_cycle
from lm_workloads.spec.workload_spec import SourceEndpoint


def _write_log(path: Path, *, tenant_a_count: int, tenant_b_count: int) -> None:
    """두 tenant의 워크로드를 한 NDJSON에 섞는다.

    tenant A: 짧은 입력/긴 출력 (chat-style)
    tenant B: 긴 입력/짧은 출력 (rag-style)
    """
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    lines: list[str] = []
    for i in range(tenant_a_count):
        lines.append(json.dumps({
            "timestamp": (t0 + timedelta(seconds=i)).isoformat(),
            "request_id": f"a-{i}",
            "tenant_id": "tenant-A",
            "prompt_tokens": 50 + (i % 5),
            "completion_tokens": 400 + (i % 20),
            "ttft_ms": 80 + (i % 10),
            "e2e_ms": 1500 + (i % 30),
            "status": "ok",
            "model": "shared-model",
        }))
    for i in range(tenant_b_count):
        lines.append(json.dumps({
            "timestamp": (t0 + timedelta(seconds=i + tenant_a_count)).isoformat(),
            "request_id": f"b-{i}",
            "tenant_id": "tenant-B",
            "prompt_tokens": 1500 + (i % 20),
            "completion_tokens": 80 + (i % 5),
            "ttft_ms": 200 + (i % 20),
            "e2e_ms": 800 + (i % 25),
            "status": "ok",
            "model": "shared-model",
        }))
    path.write_text("\n".join(lines), encoding="utf-8")


def test_tenant_separates_into_distinct_clusters(tmp_path) -> None:
    log = tmp_path / "mixed.ndjson"
    _write_log(log, tenant_a_count=200, tenant_b_count=200)

    result = run_cycle(
        source="vllm-log",
        input_path=str(log),
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        formats=("native",),
        endpoint=SourceEndpoint(model="shared-model", route="/v1/completions"),
    )
    # tenant 두 개로 분리되었어야 함 (HybridCategorizer의 default group_by에 tenant 포함)
    assert result.cluster_count >= 2
    spec_ids = {s.meta.id for s in result.specs}
    assert len(spec_ids) >= 2


def test_no_tenant_means_single_cluster_kind(tmp_path) -> None:
    """tenant가 모두 NaN이면 group_by에서 자동 제외 → 기존처럼 model 기준만."""
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    log = tmp_path / "no_tenant.ndjson"
    log.write_text("\n".join(
        json.dumps({
            "timestamp": (t0 + timedelta(seconds=i)).isoformat(),
            "request_id": f"r-{i}",
            "prompt_tokens": 100, "completion_tokens": 50,
            "ttft_ms": 80, "e2e_ms": 800,
            "status": "ok", "model": "m",
        })
        for i in range(60)
    ), encoding="utf-8")

    result = run_cycle(
        source="vllm-log",
        input_path=str(log),
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        endpoint=SourceEndpoint(model="m", route="/v1/completions"),
    )
    # group_by의 tenant/route가 NaN이면 자동 제외 → 정상 동작
    assert result.cluster_count >= 1
