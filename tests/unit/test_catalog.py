"""catalog 로딩/dynamic register/promotion 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path

from lm_workloads.spec.catalog import (
    TokenRange,
    WorkloadCase,
    append_discovered_case,
    load_catalog,
    promote_to_curated,
)


def test_load_curated_yaml():
    reg = load_catalog()
    assert len(reg.groups) >= 5
    assert len(reg.cases) >= 20
    assert len(reg.multi_turn()) >= 5


def test_aiperf_derived_fields():
    reg = load_catalog()
    for c in reg.all():
        if c.multi_turn:
            assert c.aiperf_mode == "user_centric"
        else:
            assert c.aiperf_mode == "concurrency"


def test_register_discovered(tmp_path):
    discovered = tmp_path / "cases.jsonl"
    cases_yaml = tmp_path / "cases.yaml"
    cases_yaml.write_text(
        "apiVersion: workloads/catalog/v1alpha1\n"
        "groups: {test: 'test'}\n"
        "cases: []\n"
        "lmtune_case_hint: []\n"
    )
    case = WorkloadCase(
        id="discovered.test.cluster-01",
        group="discovered",
        name="auto",
        description="",
        category="chat",
        stage=2,
        multi_turn=False,
        input_tokens=TokenRange(100, 500, 250),
        output_tokens=TokenRange(50, 200, 120),
        source="discovered",
        confidence=0.6,
    )
    append_discovered_case(case, discovered_jsonl=discovered)

    reg = load_catalog(cases_yaml=cases_yaml, discovered_jsonl=discovered)
    assert reg.find("discovered.test.cluster-01") is not None
    assert reg.find("discovered.test.cluster-01").source == "discovered"

    # promote
    n = promote_to_curated(
        ["discovered.test.cluster-01"],
        cases_yaml=cases_yaml,
        discovered_jsonl=discovered,
    )
    assert n == 1
    # discovered store가 비었어야 한다
    assert discovered.read_text().strip() == ""

    reg2 = load_catalog(cases_yaml=cases_yaml, discovered_jsonl=discovered)
    promoted = reg2.find("discovered.test.cluster-01")
    assert promoted is not None
    assert promoted.source == "curated"
