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
        formats=("native", "lmtune", "aiperf"),
    )
    assert result.request_count == 15
    assert result.cluster_count >= 1
    assert result.spec_count >= 1
    # 각 format에 최소 1개 파일 생성됨
    out = Path(tmp_outputs["out"])
    assert any(out.joinpath("native").glob("*.yaml"))
    assert any(out.joinpath("lmtune").glob("*.yaml"))
    assert any(out.joinpath("aiperf").glob("*.args"))


def test_lmtune_spec_is_valid_yaml(tmp_outputs):
    run_cycle(
        source="vllm-log",
        input_path=str(SAMPLE),
        store_path=tmp_outputs["store"],
        out_dir=tmp_outputs["out"],
        formats=("lmtune",),
    )
    for p in (Path(tmp_outputs["out"]) / "lmtune").glob("*.yaml"):
        d = yaml.safe_load(p.read_text())
        assert d["apiVersion"] == "lmtune/v1alpha1"
        assert d["runner"] in {"aiperf", "raw_openai"}
        assert d["mode"] in {"concurrency", "user_centric", "rate_sweep"}
        assert "workload" in d
        assert "slo" in d


def test_idempotent(tmp_outputs):
    """같은 입력으로 두 번 실행 → spec 수가 일정해야 한다."""
    r1 = run_cycle(
        source="vllm-log",
        input_path=str(SAMPLE),
        store_path=tmp_outputs["store"],
        out_dir=tmp_outputs["out"],
        formats=("lmtune",),
    )
    r2 = run_cycle(
        source="vllm-log",
        input_path=str(SAMPLE),
        store_path=tmp_outputs["store"],
        out_dir=tmp_outputs["out"],
        formats=("lmtune",),
    )
    assert r1.spec_count == r2.spec_count
