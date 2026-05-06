"""W7 + W6: LiteLLM proxy 입력으로 e2e + run-cycle --auto-promote 동작 검증."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from lm_workloads.orchestrate.pipeline import run_cycle
from lm_workloads.spec.workload_spec import SourceEndpoint

FIXTURES = Path(__file__).parent.parent / "fixtures" / "traces"


def _endpoint() -> SourceEndpoint:
    return SourceEndpoint(model="claude-opus-4-7", route="/v1/messages")


def test_litellm_proxy_e2e_run_cycle(tmp_path) -> None:
    """LiteLLM proxy NDJSON → ingest → store까지의 e2e 흐름 검증.

    HybridCategorizer는 window 단위 min_samples 임계를 가지므로 작은 fixture에서는
    cluster가 만들어지지 않을 수 있다. ingest/store 흐름과 spec 생성 자체만 확인.
    """
    result = run_cycle(
        source="litellm-proxy",
        input_path=str(FIXTURES / "litellm_proxy_sample.jsonl"),
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        formats=("native",),
        endpoint=_endpoint(),
    )
    assert result.request_count == 4
    # cluster가 생기면 P0 필드도 채워졌어야 함 (작은 fixture는 0일 수도)
    for spec in result.specs:
        assert spec.quality.fidelity_grade in {"A", "B", "C"}
        assert spec.execution_hint.preferred_mode in {"closed_loop", "open_loop"}


def test_run_cycle_with_auto_promote(tmp_path, monkeypatch) -> None:
    """run-cycle 후 auto-promote 호출 — discovered jsonl을 mocked로 채워서 검증."""
    yaml_path = tmp_path / "cases.yaml"
    yaml_path.write_text("cases: []\n", encoding="utf-8")
    jsonl = tmp_path / "discovered.jsonl"

    # 같은 signature 5번 = 안정 그룹
    discovered = []
    for i in range(5):
        discovered.append({
            "id": f"discovered.r{i}.cluster-01",
            "group": "discovered",
            "name": f"d-{i}",
            "description": "auto",
            "category": "chat",
            "stage": 2,
            "multi_turn": True,
            "typical_turns": [2, 5],
            "input_tokens": {"typical_min": 100, "typical_max": 1000, "p90_hint": 500},
            "output_tokens": {"typical_min": 50, "typical_max": 500, "p90_hint": 300},
            "typical_role": "unknown",
            "arrival_hint": "poisson",
            "tags": ["discovered"],
            "source": "discovered",
            "confidence": 0.6,
            "discovered_run_id": f"r{i}",
        })
    jsonl.write_text("\n".join(json.dumps(d) for d in discovered) + "\n", encoding="utf-8")

    monkeypatch.setattr("lm_workloads.spec.auto_promote._DEFAULT_CASES_YAML", yaml_path)
    monkeypatch.setattr("lm_workloads.spec.auto_promote._DEFAULT_DISCOVERED_JSONL", jsonl)

    result = run_cycle(
        source="litellm-proxy",
        input_path=str(FIXTURES / "litellm_proxy_sample.jsonl"),
        store_path=tmp_path / "store.duckdb",
        out_dir=tmp_path / "out",
        formats=("native",),
        endpoint=_endpoint(),
        auto_promote=True,
        auto_promote_min_occurrences=3,
        auto_promote_min_confidence=0.4,
    )
    # discovered가 안정 임계 만족 → 1개 promoted
    assert len(result.auto_promoted) == 1
    promoted_id = result.auto_promoted[0]
    catalog = yaml.safe_load(yaml_path.read_text())
    assert any(c["id"] == promoted_id for c in catalog["cases"])
