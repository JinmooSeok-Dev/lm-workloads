"""run-cycle 스모크 테스트 — 합성 NDJSON 픽스처로 e2e."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lm_workloads.orchestrate.pipeline import run_cycle


SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "vllm_request_log" / "sample.ndjson"


@pytest.fixture
def tmp_outputs(tmp_path):
    return {
        "store": str(tmp_path / "db" / "workloads.duckdb"),
        "out": str(tmp_path / "out"),
    }


def test_run_cycle_e2e(tmp_outputs):
    result = run_cycle(
        source="vllm-log",
        input_path=str(SAMPLE),
        store_path=tmp_outputs["store"],
        out_dir=tmp_outputs["out"],
        formats=("native",),
    )
    assert result.request_count == 15
    assert result.cluster_count >= 1
    assert result.spec_count >= 1
    out = Path(tmp_outputs["out"])
    yaml_files = list(out.joinpath("native").glob("*.yaml"))
    assert yaml_files

    # 생성된 native YAML이 valid WorkloadSpec
    d = yaml.safe_load(yaml_files[0].read_text())
    assert d["apiVersion"] == "workloads/v1alpha1"
    assert "meta" in d and "classification" in d and "traffic" in d


def test_idempotent(tmp_outputs):
    """같은 입력으로 두 번 실행 → spec 수가 일정해야 한다."""
    r1 = run_cycle(
        source="vllm-log",
        input_path=str(SAMPLE),
        store_path=tmp_outputs["store"],
        out_dir=tmp_outputs["out"],
        formats=("native",),
    )
    r2 = run_cycle(
        source="vllm-log",
        input_path=str(SAMPLE),
        store_path=tmp_outputs["store"],
        out_dir=tmp_outputs["out"],
        formats=("native",),
    )
    assert r1.spec_count == r2.spec_count
