"""W6-1: 비지도 자동 promote — signature 그룹화 + 안정성 임계 + dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from lm_workloads.cli import cli
from lm_workloads.spec.auto_promote import (
    CaseSignature,
    _bucket,
    _signature,
    auto_promote,
    group_discovered_by_signature,
    list_candidates,
)


def _make_case(*, run_id: str, cluster: int, stage: int, multi_turn: bool,
               in_p90: int, out_p90: int, confidence: float) -> dict:
    return {
        "id": f"discovered.{run_id}.cluster-{cluster:02d}",
        "group": "discovered",
        "name": f"d-{run_id}-{cluster}",
        "description": "auto",
        "category": "chat" if stage == 2 else "agent",
        "stage": stage,
        "multi_turn": multi_turn,
        "typical_turns": [2, 5] if multi_turn else None,
        "input_tokens": {"typical_min": in_p90 // 2, "typical_max": in_p90 * 2,
                         "p90_hint": in_p90},
        "output_tokens": {"typical_min": out_p90 // 2, "typical_max": out_p90 * 2,
                          "p90_hint": out_p90},
        "typical_role": "unknown",
        "arrival_hint": "poisson",
        "tags": ["discovered"],
        "source": "discovered",
        "confidence": confidence,
        "discovered_run_id": run_id,
    }


def _write_jsonl(path: Path, cases: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")


def test_bucket_handles_zero_and_none() -> None:
    assert _bucket(None) == 0
    assert _bucket(0) == 0
    # log10(101) ≈ 2.004
    assert _bucket(100) == 2
    assert _bucket(5000) == 3


def test_signature_groups_similar_cases() -> None:
    a = _make_case(run_id="r1", cluster=1, stage=2, multi_turn=True, in_p90=500, out_p90=300, confidence=0.5)
    b = _make_case(run_id="r2", cluster=3, stage=2, multi_turn=True, in_p90=520, out_p90=290, confidence=0.6)
    assert _signature(a) == _signature(b)


def test_signature_distinguishes_stage() -> None:
    a = _make_case(run_id="r1", cluster=1, stage=2, multi_turn=True, in_p90=500, out_p90=300, confidence=0.5)
    c = _make_case(run_id="r2", cluster=3, stage=3, multi_turn=True, in_p90=500, out_p90=300, confidence=0.5)
    assert _signature(a) != _signature(c)


def test_group_discovered_by_signature(tmp_path) -> None:
    jsonl = tmp_path / "discovered.jsonl"
    _write_jsonl(jsonl, [
        _make_case(run_id="r1", cluster=1, stage=2, multi_turn=True, in_p90=500, out_p90=300, confidence=0.5),
        _make_case(run_id="r2", cluster=2, stage=2, multi_turn=True, in_p90=520, out_p90=290, confidence=0.6),
        _make_case(run_id="r3", cluster=1, stage=3, multi_turn=False, in_p90=8000, out_p90=2000, confidence=0.7),
    ])
    groups = group_discovered_by_signature(jsonl)
    sizes = sorted(g.occurrences for g in groups)
    assert sizes == [1, 2]


def test_auto_promote_dry_run_lists_candidates(tmp_path) -> None:
    jsonl = tmp_path / "discovered.jsonl"
    yaml_path = tmp_path / "cases.yaml"
    yaml_path.write_text("cases: []\n", encoding="utf-8")

    cases = [
        _make_case(run_id=f"r{i}", cluster=1, stage=2, multi_turn=True,
                   in_p90=500, out_p90=300, confidence=0.55)
        for i in range(4)
    ]
    _write_jsonl(jsonl, cases)

    result = auto_promote(
        min_occurrences=3, min_confidence=0.4,
        cases_yaml=yaml_path, discovered_jsonl=jsonl, dry_run=True,
    )
    assert len(result.promoted) == 1
    # dry-run이라 yaml은 비어있어야 함
    assert yaml.safe_load(yaml_path.read_text())["cases"] == []
    # discovered도 그대로
    assert sum(1 for _ in jsonl.read_text().splitlines() if _.strip()) == 4


def test_auto_promote_apply_writes_yaml_and_clears_discovered(tmp_path) -> None:
    jsonl = tmp_path / "discovered.jsonl"
    yaml_path = tmp_path / "cases.yaml"
    yaml_path.write_text("cases: []\n", encoding="utf-8")

    same_sig = [
        _make_case(run_id=f"r{i}", cluster=1, stage=2, multi_turn=True,
                   in_p90=500, out_p90=300, confidence=0.6)
        for i in range(4)
    ]
    other_sig = [
        _make_case(run_id="r9", cluster=2, stage=3, multi_turn=False,
                   in_p90=10000, out_p90=2000, confidence=0.5),
    ]
    _write_jsonl(jsonl, same_sig + other_sig)

    result = auto_promote(
        min_occurrences=3, min_confidence=0.4,
        cases_yaml=yaml_path, discovered_jsonl=jsonl, dry_run=False,
    )
    # 안정 그룹 1개만 승격
    assert len(result.promoted) == 1
    promoted_id = result.promoted[0]
    assert promoted_id.startswith("auto-stage2-mt-")

    catalog = yaml.safe_load(yaml_path.read_text())
    case_ids = [c["id"] for c in catalog["cases"]]
    assert promoted_id in case_ids
    # promoted case의 source는 curated, tags에 auto-promoted
    promoted_case = next(c for c in catalog["cases"] if c["id"] == promoted_id)
    assert promoted_case["source"] == "curated"
    assert "auto-promoted" in promoted_case["tags"]

    # 승격된 signature의 discovered case는 제거됨, 다른 signature는 유지
    remaining = [
        json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()
    ]
    assert len(remaining) == 1
    assert remaining[0]["stage"] == 3


def test_auto_promote_below_threshold_skips(tmp_path) -> None:
    jsonl = tmp_path / "discovered.jsonl"
    yaml_path = tmp_path / "cases.yaml"
    yaml_path.write_text("cases: []\n", encoding="utf-8")

    _write_jsonl(jsonl, [
        _make_case(run_id="r1", cluster=1, stage=2, multi_turn=True,
                   in_p90=500, out_p90=300, confidence=0.55),
        _make_case(run_id="r2", cluster=1, stage=2, multi_turn=True,
                   in_p90=520, out_p90=290, confidence=0.55),
    ])
    result = auto_promote(
        min_occurrences=3, min_confidence=0.4,
        cases_yaml=yaml_path, discovered_jsonl=jsonl, dry_run=False,
    )
    assert result.promoted == []
    assert len(result.skipped) == 1
    # discovered는 그대로
    assert len(jsonl.read_text().strip().splitlines()) == 2


def test_auto_promote_low_confidence_skipped_even_if_frequent(tmp_path) -> None:
    jsonl = tmp_path / "discovered.jsonl"
    yaml_path = tmp_path / "cases.yaml"
    yaml_path.write_text("cases: []\n", encoding="utf-8")

    _write_jsonl(jsonl, [
        _make_case(run_id=f"r{i}", cluster=1, stage=2, multi_turn=True,
                   in_p90=500, out_p90=300, confidence=0.2)
        for i in range(5)
    ])
    result = auto_promote(
        min_occurrences=3, min_confidence=0.4,
        cases_yaml=yaml_path, discovered_jsonl=jsonl, dry_run=False,
    )
    assert result.promoted == []


def test_list_candidates_filters(tmp_path) -> None:
    jsonl = tmp_path / "discovered.jsonl"
    cases = [
        _make_case(run_id=f"r{i}", cluster=1, stage=2, multi_turn=True,
                   in_p90=500, out_p90=300, confidence=0.5)
        for i in range(3)
    ] + [
        _make_case(run_id="r9", cluster=2, stage=3, multi_turn=False,
                   in_p90=10000, out_p90=2000, confidence=0.4),
    ]
    _write_jsonl(jsonl, cases)
    cands = list_candidates(
        min_occurrences=2, min_confidence=0.4, discovered_jsonl=jsonl,
    )
    assert len(cands) == 1
    assert cands[0].signature.stage == 2


def test_cli_auto_promote_dry_run(tmp_path, monkeypatch) -> None:
    jsonl = tmp_path / "discovered.jsonl"
    yaml_path = tmp_path / "cases.yaml"
    yaml_path.write_text("cases: []\n", encoding="utf-8")
    _write_jsonl(jsonl, [
        _make_case(run_id=f"r{i}", cluster=1, stage=2, multi_turn=True,
                   in_p90=500, out_p90=300, confidence=0.5)
        for i in range(3)
    ])

    monkeypatch.setattr("lm_workloads.spec.auto_promote._DEFAULT_CASES_YAML", yaml_path)
    monkeypatch.setattr("lm_workloads.spec.auto_promote._DEFAULT_DISCOVERED_JSONL", jsonl)

    runner = CliRunner()
    result = runner.invoke(cli, ["catalog", "auto-promote", "--min-occurrences", "3"])
    assert result.exit_code == 0, result.output
    assert "dry-run candidates" in result.output
    # dry-run은 파일 안 건드림
    assert yaml.safe_load(yaml_path.read_text())["cases"] == []
