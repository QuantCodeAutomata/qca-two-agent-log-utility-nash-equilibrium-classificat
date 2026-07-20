"""Tests for src/log_two_agent.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.market import MarketParams, zt_lognormal_params, zt_grid, zt_quantile
from src.insured_sets import make_A2_mask
from src.log_two_agent import (
    TwoAgentLogParams,
    classify_log_two_agent,
    equilibrium_log_two_agent,
    unconstrained_wealth,
    piecewise_coeff_on_Ac,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def market() -> MarketParams:
    return MarketParams(T=4.0, r=0.0, mu=0.03, sigma=0.2, theta=0.15)


@pytest.fixture()
def baseline_params() -> TwoAgentLogParams:
    return TwoAgentLogParams(x1=3.0, x2=2.0, alpha2=0.2, beta1=0.9)


@pytest.fixture()
def ZT(market) -> np.ndarray:
    return zt_grid(market, n=500)


@pytest.fixture()
def baseline_mask(ZT, market, baseline_params) -> np.ndarray:
    """Left-tail A2 = {Z_T <= z_{0.2}}."""
    c2 = zt_quantile(baseline_params.alpha2, market)
    return make_A2_mask(ZT, 0.0, c2)


# ---------------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------------

def test_classify_no_equilibrium():
    """x0_2=0.1 < alpha2*beta1*x0_1=0.54 → no_equilibrium."""
    p = TwoAgentLogParams(x1=3.0, x2=0.1, alpha2=0.2, beta1=0.9)
    assert classify_log_two_agent(p) == "no_equilibrium"


def test_classify_unconstrained():
    """x0_2=3.0 >= beta1*x0_1=2.7 → unconstrained."""
    p = TwoAgentLogParams(x1=3.0, x2=3.0, alpha2=0.2, beta1=0.9)
    assert classify_log_two_agent(p) == "unconstrained"


def test_classify_infinite_equilibrium(baseline_params):
    """Baseline params: alpha2*beta1*x0_1 <= x0_2 < beta1*x0_1 → infinite_equilibrium."""
    assert classify_log_two_agent(baseline_params) == "infinite_equilibrium"


# ---------------------------------------------------------------------------
# Coefficient test
# ---------------------------------------------------------------------------

def test_piecewise_coeff(baseline_params):
    """(x0_2 - alpha2*beta1*x0_1)/(1-alpha2) = (2 - 0.54)/0.8 = 1.825 exactly."""
    coeff = piecewise_coeff_on_Ac(baseline_params)
    expected = (2.0 - 0.2 * 0.9 * 3.0) / (1.0 - 0.2)
    assert abs(expected - 1.825) < 1e-15, "Expected formula value is 1.825"
    assert abs(coeff - 1.825) < 1e-15, f"coeff={coeff} expected 1.825"


# ---------------------------------------------------------------------------
# Equilibrium payoff tests
# ---------------------------------------------------------------------------

def test_X1_star_equals_unconstrained(ZT, baseline_params, baseline_mask):
    """X1_star = x0_1 / Z_T always (agent 1 is unconstrained)."""
    X1_star, _ = equilibrium_log_two_agent(ZT, baseline_params, baseline_mask)
    X1_unc = unconstrained_wealth(ZT, baseline_params.x1)
    np.testing.assert_allclose(X1_star, X1_unc, rtol=1e-14)


def test_X2_star_on_A2(ZT, baseline_params, baseline_mask):
    """On A2: X2_star = beta1 * x0_1 / Z_T = 2.7 / Z_T."""
    _, X2_star = equilibrium_log_two_agent(ZT, baseline_params, baseline_mask)
    b = baseline_params.beta1 * baseline_params.x1   # 2.7
    np.testing.assert_allclose(
        X2_star[baseline_mask],
        b / ZT[baseline_mask],
        rtol=1e-14,
        err_msg="On A2: X2_star must equal 2.7/Z_T",
    )


def test_X2_star_on_A2c(ZT, baseline_params, baseline_mask):
    """On A2^c: X2_star = coeff / Z_T = 1.825 / Z_T."""
    _, X2_star = equilibrium_log_two_agent(ZT, baseline_params, baseline_mask)
    coeff = piecewise_coeff_on_Ac(baseline_params)   # 1.825
    A2c = ~baseline_mask
    np.testing.assert_allclose(
        X2_star[A2c],
        coeff / ZT[A2c],
        rtol=1e-14,
        err_msg="On A2^c: X2_star must equal 1.825/Z_T",
    )


def test_X2_above_benchmark_on_A2(ZT, baseline_params, baseline_mask):
    """On A2: X2_star = 2.7/Z_T > 2/Z_T = X2_benchmark (since 2.7 > 2)."""
    _, X2_star = equilibrium_log_two_agent(ZT, baseline_params, baseline_mask)
    X2_unc = unconstrained_wealth(ZT, baseline_params.x2)
    assert np.all(X2_star[baseline_mask] > X2_unc[baseline_mask]), \
        "X2_star > X2_benchmark everywhere on A2"


def test_X2_below_benchmark_on_A2c(ZT, baseline_params, baseline_mask):
    """On A2^c: X2_star = 1.825/Z_T < 2/Z_T = X2_benchmark (since 1.825 < 2)."""
    _, X2_star = equilibrium_log_two_agent(ZT, baseline_params, baseline_mask)
    X2_unc = unconstrained_wealth(ZT, baseline_params.x2)
    A2c = ~baseline_mask
    assert np.all(X2_star[A2c] < X2_unc[A2c]), \
        "X2_star < X2_benchmark everywhere on A2^c"


def test_budget_analytical(baseline_params):
    """E[Z_T * X2] = b*alpha2 + a*(1-alpha2) = 2.7*0.2 + 1.825*0.8 = 2.0 analytically."""
    b = baseline_params.beta1 * baseline_params.x1      # 2.7
    a = piecewise_coeff_on_Ac(baseline_params)           # 1.825
    alpha2 = baseline_params.alpha2                      # 0.2
    # E[Z_T * X2] = b * P(A2) + a * P(A2^c) = b*alpha2 + a*(1-alpha2)
    budget = b * alpha2 + a * (1.0 - alpha2)
    assert abs(budget - 2.0) < 1e-14, \
        f"Analytical budget = {budget}, expected 2.0 (= x0_2)"
