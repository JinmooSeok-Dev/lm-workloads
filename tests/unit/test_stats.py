"""분포 family fit 단위 테스트."""

from __future__ import annotations

import numpy as np

from lm_workloads.analysis.stats import fit_distribution, fit_to_dist_spec


def test_normal_samples_fit_normal() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(loc=500, scale=80, size=2000)
    fit = fit_distribution(samples)
    assert fit.family == "normal"
    assert abs(fit.mean - 500) < 20
    assert abs(fit.stddev - 80) < 15


def test_lognormal_samples_fit_lognormal() -> None:
    rng = np.random.default_rng(1)
    samples = rng.lognormal(mean=5.0, sigma=0.7, size=2000)
    fit = fit_distribution(samples)
    assert fit.family == "lognormal"
    assert fit.ln_mu is not None and abs(fit.ln_mu - 5.0) < 0.1
    assert fit.ln_sigma is not None and abs(fit.ln_sigma - 0.7) < 0.1


def test_constant_returns_constant_family() -> None:
    fit = fit_distribution([100.0] * 50)
    assert fit.family == "constant"
    assert fit.mean == 100.0
    assert fit.stddev == 0.0


def test_too_few_samples_returns_constant() -> None:
    fit = fit_distribution([1.0, 2.0])
    assert fit.family == "constant"


def test_dist_spec_lognormal_carries_params() -> None:
    rng = np.random.default_rng(2)
    samples = rng.lognormal(mean=4.0, sigma=0.5, size=1000)
    spec = fit_to_dist_spec(samples)
    assert spec.family == "lognormal"
    assert spec.ln_mu is not None
    assert spec.ln_sigma is not None
    assert spec.quantiles  # p1..p999 채워짐
    assert "p99" in spec.quantiles


def test_dist_spec_quantiles_monotone() -> None:
    rng = np.random.default_rng(3)
    samples = rng.lognormal(mean=4.0, sigma=0.5, size=1000)
    spec = fit_to_dist_spec(samples)
    qs = spec.quantiles
    assert qs["p1"] <= qs["p10"] <= qs["p50"] <= qs["p90"] <= qs["p95"] <= qs["p99"] <= qs["p999"]
