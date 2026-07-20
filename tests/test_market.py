"""Tests for src/market.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from src.market import (
    MarketParams,
    zt_lognormal_params,
    zt_quantile,
    zt_grid,
    zt_pdf,
    zt_cdf,
    simulate_zt,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def market() -> MarketParams:
    return MarketParams(T=4.0, r=0.0, mu=0.03, sigma=0.2, theta=0.15)


@pytest.fixture()
def nu_tau(market) -> tuple[float, float]:
    return zt_lognormal_params(market)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_zt_lognormal_params(market):
    """nu = -0.5*theta^2*T = -0.045 and tau = theta*sqrt(T) = 0.3."""
    nu, tau = zt_lognormal_params(market)
    assert abs(nu - (-0.045)) < 1e-14, f"nu={nu} expected -0.045"
    assert abs(tau - 0.3) < 1e-14, f"tau={tau} expected 0.3"


def test_zt_quantile_median(market):
    """z_{0.5} = exp(nu + tau*Phi^{-1}(0.5)) = exp(nu) (since Phi^{-1}(0.5)=0)."""
    nu, _ = zt_lognormal_params(market)
    z_half = zt_quantile(0.5, market)
    expected = float(np.exp(nu))
    assert abs(z_half - expected) < 1e-12, f"z_0.5={z_half} expected {expected}"


def test_zt_quantile_boundary(market):
    """z_0 ≈ 0 and z_1 is very large (inf)."""
    z_lo = zt_quantile(0.0, market)    # exp(-inf) = 0
    z_hi = zt_quantile(1.0, market)   # exp(+inf) = inf
    assert z_lo == 0.0 or z_lo < 1e-100, f"z_0 should be 0-ish, got {z_lo}"
    assert z_hi > 1e10 or not np.isfinite(z_hi), f"z_1 should be very large, got {z_hi}"


def test_zt_grid_shape(market):
    """zt_grid with n=500 returns a 1-D array of length 500."""
    grid = zt_grid(market, n=500)
    assert grid.shape == (500,), f"expected shape (500,), got {grid.shape}"
    assert np.all(np.diff(grid) > 0), "Z_T grid must be strictly increasing"


def test_zt_cdf_monotone(market):
    """The CDF of Z_T must be strictly increasing on a sorted grid."""
    grid = zt_grid(market, n=200)
    cdf_vals = zt_cdf(grid, market)
    assert np.all(np.diff(cdf_vals) > 0), "CDF must be strictly increasing"


def test_simulate_zt_positive(market):
    """All simulated Z_T values must be strictly positive."""
    samples = simulate_zt(market, n_paths=5_000, seed=0)
    assert samples.shape == (5_000,)
    assert np.all(samples > 0), "Z_T must always be positive"


def test_simulate_zt_mean(market):
    """E[Z_T] = exp(nu + tau^2/2) = exp(-0.045 + 0.045) = 1 under P."""
    nu, tau = zt_lognormal_params(market)
    theoretical_mean = float(np.exp(nu + 0.5 * tau ** 2))
    assert abs(theoretical_mean - 1.0) < 1e-12, \
        f"theoretical mean should be 1.0, got {theoretical_mean}"

    samples = simulate_zt(market, n_paths=200_000, seed=7)
    mc_mean = float(np.mean(samples))
    assert abs(mc_mean - 1.0) < 0.02, \
        f"MC mean of Z_T = {mc_mean:.4f}, expected close to 1.0"
