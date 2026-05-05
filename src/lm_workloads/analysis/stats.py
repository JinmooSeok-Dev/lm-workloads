"""분포 family 자동 fit (KS-test).

토큰 길이 분포는 long-tail이라 normal 가정이 빈번히 깨진다. KS-test로
normal vs lognormal 두 가설을 비교하고 더 적합한 family + 파라미터를 반환.

W3 범위: normal / lognormal 만. zipf/bimodal/empirical은 후속.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

from ..spec.workload_spec import DistSpec

FittedFamily = Literal["normal", "lognormal", "constant"]


@dataclass(frozen=True)
class FitResult:
    family: FittedFamily
    mean: float
    stddev: float
    ks_stat: float                 # 채택된 family의 KS 통계량
    ln_mu: float | None = None
    ln_sigma: float | None = None
    quantiles: dict[str, float] | None = None
    n_samples: int = 0


def _quantile_dict(arr: np.ndarray) -> dict[str, float]:
    qs = {"p1": 0.01, "p10": 0.10, "p50": 0.50, "p90": 0.90, "p95": 0.95, "p99": 0.99, "p999": 0.999}
    return {k: float(np.quantile(arr, q)) for k, q in qs.items()}


def fit_distribution(samples: Iterable[float], *, units: Literal["tokens", "ms", "bytes", "count"] = "tokens") -> FitResult:
    """샘플 → 더 적합한 분포 family로 fit.

    동작:
      - n < 5 또는 std=0 → constant (mean만 의미)
      - 그 외 → normal vs lognormal 둘 다 KS-test, 더 작은 statistic 채택
      - lognormal 적합 시 ln_mu/ln_sigma 계산
    """
    arr = np.asarray(list(samples), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return FitResult(family="constant", mean=0.0, stddev=0.0, ks_stat=0.0, n_samples=0)

    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n >= 2 else 0.0
    quantiles = _quantile_dict(arr) if n >= 5 else None

    if n < 5 or std < 1e-9:
        return FitResult(
            family="constant", mean=mean, stddev=std, ks_stat=0.0,
            quantiles=quantiles, n_samples=n,
        )

    # normal fit
    ks_normal = stats.kstest(arr, "norm", args=(mean, std)).statistic

    # lognormal fit (양수만)
    ks_lognormal = float("inf")
    ln_mu = ln_sigma = None
    pos = arr[arr > 0]
    if pos.size >= 5:
        log_pos = np.log(pos)
        ln_mu = float(log_pos.mean())
        ln_sigma = float(log_pos.std(ddof=1))
        if ln_sigma > 1e-9:
            # scipy.lognorm: shape=ln_sigma, scale=exp(ln_mu)
            ks_lognormal = stats.kstest(
                pos, "lognorm", args=(ln_sigma, 0.0, np.exp(ln_mu))
            ).statistic

    if ks_lognormal < ks_normal:
        return FitResult(
            family="lognormal", mean=mean, stddev=std, ks_stat=ks_lognormal,
            ln_mu=ln_mu, ln_sigma=ln_sigma, quantiles=quantiles, n_samples=n,
        )
    return FitResult(
        family="normal", mean=mean, stddev=std, ks_stat=ks_normal,
        quantiles=quantiles, n_samples=n,
    )


def fit_to_dist_spec(
    samples: Iterable[float],
    *,
    units: Literal["tokens", "ms", "bytes", "count"] = "tokens",
) -> DistSpec:
    """fit 결과를 그대로 DistSpec으로 변환 (observed_max 포함)."""
    arr = np.asarray(list(samples), dtype=float)
    arr = arr[np.isfinite(arr)]
    fit = fit_distribution(arr, units=units)
    quantiles = fit.quantiles or {}
    obs_max = float(arr.max()) if arr.size > 0 else None

    if fit.family == "lognormal":
        return DistSpec(
            family="lognormal",
            mean=fit.mean,
            stddev=fit.stddev,
            ln_mu=fit.ln_mu,
            ln_sigma=fit.ln_sigma,
            quantiles=quantiles,
            observed_max=obs_max,
            units=units,
        )
    if fit.family == "constant":
        return DistSpec(
            family="constant", mean=fit.mean, stddev=0.0,
            quantiles=quantiles, observed_max=obs_max, units=units,
        )
    return DistSpec(
        family="normal",
        mean=fit.mean,
        stddev=max(fit.stddev, 1.0),
        quantiles=quantiles,
        observed_max=obs_max,
        units=units,
    )
