"""P0 보강 필드 단위 테스트 — execution_hint / observed_max / quality / status_breakdown."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lm_workloads.analysis.cluster import WorkloadCluster
from lm_workloads.analysis.stats import fit_to_dist_spec
from lm_workloads.spec.workload_spec import (
    ExecutionHint,
    Quality,
    SLOObservation,
    StatusBreakdown,
)
from lm_workloads.synth.synthetic import (
    _make_execution_hint,
    _make_quality,
    _stat_from_samples,
    _status_breakdown_and_error_rate,
)


def test_dist_spec_observed_max_populated() -> None:
    rng = np.random.default_rng(0)
    samples = rng.lognormal(mean=4.0, sigma=0.5, size=500)
    spec = fit_to_dist_spec(samples)
    assert spec.observed_max is not None
    assert spec.observed_max == pytest.approx(float(samples.max()))


def test_stat_from_samples_observed_max() -> None:
    s = _stat_from_samples([10, 20, 30, 40, 100])
    assert s is not None
    assert s.observed_max == 100.0


def test_status_breakdown_and_error_rate() -> None:
    sb, er = _status_breakdown_and_error_rate(
        {"success": 90, "error": 5, "timeout": 5}
    )
    assert sb is not None
    assert sb.success == 90 and sb.error == 5 and sb.timeout == 5
    assert sb.total == 100
    assert er == pytest.approx(0.10)


def test_status_breakdown_empty() -> None:
    sb, er = _status_breakdown_and_error_rate({})
    assert sb is None and er is None


def test_execution_hint_closed_loop_for_snowball() -> None:
    hint = _make_execution_hint(
        qps_mean=5.0, ttft_p50_ms=200, multi_turn=True, snowball=True, duration_sec=600,
    )
    assert hint.preferred_mode == "closed_loop"
    # Little's Law: 5 × 0.2 = 1
    assert hint.concurrency_hint == 1
    assert "snowball" in hint.rationale.lower()


def test_execution_hint_closed_loop_for_multi_turn() -> None:
    hint = _make_execution_hint(
        qps_mean=10.0, ttft_p50_ms=500, multi_turn=True, snowball=False, duration_sec=300,
    )
    assert hint.preferred_mode == "closed_loop"
    assert hint.concurrency_hint == 5  # 10 × 0.5
    assert hint.duration_sec == 300


def test_execution_hint_open_loop_for_single_turn() -> None:
    hint = _make_execution_hint(
        qps_mean=20.0, ttft_p50_ms=100, multi_turn=False, snowball=False, duration_sec=600,
    )
    assert hint.preferred_mode == "open_loop"
    assert hint.target_rate == 20.0
    assert hint.concurrency_hint is None


def _mk_cluster(*, n: int, missing: tuple = (), time_cov: float = 600.0) -> WorkloadCluster:
    from datetime import datetime, timezone

    return WorkloadCluster(
        cluster_id="c1", window_id="w1",
        captured_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
        captured_to=datetime(2026, 1, 1, tzinfo=timezone.utc),
        request_count=n,
        case_id="x", case_source="curated", match_score=1.0,
        sample_size=n,
        time_coverage_sec=time_cov,
        missing_fields=missing,
    )


def test_quality_grade_a() -> None:
    cluster = _mk_cluster(n=500)
    slo = SLOObservation(
        ttft_ms=_stat_from_samples([100, 110, 120]),
        e2e_ms=_stat_from_samples([800, 900, 1000]),
    )
    q = _make_quality(cluster, slo)
    assert q.fidelity_grade == "A"
    assert q.sample_size == 500


def test_quality_grade_b_when_slo_partial() -> None:
    cluster = _mk_cluster(n=500)
    slo = SLOObservation()  # 다 None
    q = _make_quality(cluster, slo)
    assert q.fidelity_grade == "B"
    assert any("SLO" in n for n in q.notes)


def test_quality_grade_c_when_small_sample() -> None:
    cluster = _mk_cluster(n=10)
    q = _make_quality(cluster, SLOObservation(
        ttft_ms=_stat_from_samples([100, 110]),
        e2e_ms=_stat_from_samples([800, 900]),
    ))
    assert q.fidelity_grade == "C"


def test_quality_grade_demoted_by_missing_fields() -> None:
    cluster = _mk_cluster(n=500, missing=("ttft_ms",))
    q = _make_quality(cluster, SLOObservation(
        ttft_ms=None,
        e2e_ms=_stat_from_samples([800, 900]),
    ))
    # 결측 + SLO 일부 → B 또는 C
    assert q.fidelity_grade in {"B", "C"}
    assert "ttft_ms" in str(q.notes)


def test_status_breakdown_pydantic() -> None:
    sb = StatusBreakdown(success=80, error=10, timeout=5, cancelled=5)
    assert sb.total == 100


def test_execution_hint_pydantic_validation() -> None:
    # concurrency_hint >= 1
    with pytest.raises(Exception):
        ExecutionHint(preferred_mode="closed_loop", concurrency_hint=0)
    # duration > 0
    with pytest.raises(Exception):
        ExecutionHint(duration_sec=0.0)


def test_quality_pydantic_validation() -> None:
    # sample_size >= 0
    with pytest.raises(Exception):
        Quality(sample_size=-1, time_coverage_sec=10.0)
