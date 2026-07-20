"""Tests for src/insured_sets.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from src.market import MarketParams, zt_lognormal_params, zt_quantile, zt_grid
from src.insured_sets import (
    compute_c2_from_c1,
    make_A2_mask,
    validate_A2_probability,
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


@pytest.fixture()
def ZT(market) -> np.ndarray:
    return zt_grid(market, n=1000)


# ---------------------------------------------------------------------------
# compute_c2_from_c1 tests
# ---------------------------------------------------------------------------

def test_c2_left_tail(nu_tau, market):
    """c1=0 → c2 = z_{alpha} = exp(nu + tau * Phi^{-1}(alpha))."""
    nu, tau = nu_tau
    alpha = 0.2
    c2 = compute_c2_from_c1(0.0, alpha, nu, tau)
    expected = zt_quantile(alpha, market)
    assert abs(c2 - expected) < 1e-12, f"c2={c2} expected {expected}"


def test_c2_interval_probability(nu_tau):
    """For several c1 values, P(c1 <= Z_T <= c2) == alpha exactly.

    Only feasible c1 values are tested: c1 must satisfy
    P(Z_T <= c1) < 1 - alpha, i.e. c1 < z_{1-alpha}.
    For alpha=0.2, z_{0.8} ≈ 1.23, so c1=1.5 is excluded.
    """
    nu, tau = nu_tau
    alpha = 0.2
    for c1 in [0.5, 0.75, 1.0, 1.2]:   # c1=1.5 infeasible: P(ZT<=1.5)>1-alpha
        c2 = compute_c2_from_c1(c1, alpha, nu, tau)
        p_c1 = norm.cdf((np.log(c1) - nu) / tau)
        p_c2 = norm.cdf((np.log(c2) - nu) / tau)
        prob = float(p_c2 - p_c1)
        assert abs(prob - alpha) < 1e-10, \
            f"c1={c1}: P(A)={prob:.8f} should be {alpha}"


# ---------------------------------------------------------------------------
# make_A2_mask tests
# ---------------------------------------------------------------------------

def test_make_A2_mask_left_tail(ZT, nu_tau, market):
    """Left-tail mask: True iff Z_T <= c2."""
    _, tau = nu_tau
    c2 = zt_quantile(0.2, market)
    mask = make_A2_mask(ZT, 0.0, c2)
    expected = ZT <= c2
    np.testing.assert_array_equal(mask, expected)


def test_make_A2_mask_interval(ZT):
    """Interval mask: True iff c1 <= Z_T <= c2."""
    c1, c2 = 0.75, 1.3
    mask = make_A2_mask(ZT, c1, c2)
    expected = (ZT >= c1) & (ZT <= c2)
    np.testing.assert_array_equal(mask, expected)


# ---------------------------------------------------------------------------
# validate_A2_probability tests
# ---------------------------------------------------------------------------

def test_validate_A2_probability_passes(nu_tau, market):
    """Correct (c1=0, c2=z_{0.2}) → True."""
    nu, tau = nu_tau
    c2 = zt_quantile(0.2, market)
    result = validate_A2_probability(0.0, c2, nu, tau, 0.2)
    assert result is True


def test_validate_A2_probability_interval_passes(nu_tau):
    """Interval (c1=0.75, c2 from compute) → True."""
    nu, tau = nu_tau
    alpha = 0.3
    c1 = 0.75
    c2 = compute_c2_from_c1(c1, alpha, nu, tau)
    result = validate_A2_probability(c1, c2, nu, tau, alpha)
    assert result is True


def test_validate_A2_probability_fails(nu_tau, market):
    """Deliberately wrong c2 (multiplied by 1.5) → False."""
    nu, tau = nu_tau
    c2_wrong = zt_quantile(0.2, market) * 1.5
    result = validate_A2_probability(0.0, c2_wrong, nu, tau, 0.2)
    assert result is False
