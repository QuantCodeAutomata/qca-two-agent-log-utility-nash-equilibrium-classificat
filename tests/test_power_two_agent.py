"""Tests for src/power_two_agent.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.market import MarketParams, zt_lognormal_params, zt_quantile, zt_grid
from src.moments import epsilon_gamma
from src.power_two_agent import (
    PowerTwoAgentParams,
    check_condition_36,
    check_condition_37,
    solve_lambda2_gamma_lt1,
    solve_lambda2_gamma_gt1,
    equilibrium_power_two_agent,
    unconstrained_power_wealth,
)
from src.validation import check_budget_grid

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
    return zt_grid(market, n=2000)


@pytest.fixture()
def ZT_wide(market) -> np.ndarray:
    """Wider grid (q_low=1e-6) to reduce lognormal tail-truncation error."""
    return zt_grid(market, q_low=1e-6, q_high=1 - 1e-6, n=5000)


@pytest.fixture()
def baseline_params() -> PowerTwoAgentParams:
    return PowerTwoAgentParams(x1=3.0, x2=2.0, gamma=0.7, alpha2=0.5, beta1=0.9)


# ---------------------------------------------------------------------------
# Condition checks
# ---------------------------------------------------------------------------

def test_check_condition_36_baseline(baseline_params, nu_tau):
    """Condition 3.6 must hold for the baseline (gamma=0.7, alpha2=0.5, beta1=0.9)."""
    nu, tau = nu_tau
    assert check_condition_36(baseline_params, nu, tau) is True


def test_check_condition_36_fails_insufficient_wealth(nu_tau):
    """Condition 3.6 fails when x0_2 is very small."""
    nu, tau = nu_tau
    p = PowerTwoAgentParams(x1=3.0, x2=0.01, gamma=0.7, alpha2=0.5, beta1=0.9)
    assert check_condition_36(p, nu, tau) is False


def test_check_condition_36_fails_no_floor(nu_tau):
    """Condition 3.6 fails when beta1*x0_1 <= x0_2 (no floor binding)."""
    nu, tau = nu_tau
    # x0_2 = 4 > beta1*x0_1 = 0.9*3 = 2.7
    p = PowerTwoAgentParams(x1=3.0, x2=4.0, gamma=0.7, alpha2=0.5, beta1=0.9)
    assert check_condition_36(p, nu, tau) is False


# ---------------------------------------------------------------------------
# Lambda solver
# ---------------------------------------------------------------------------

def test_solve_lambda2_positive(baseline_params, nu_tau):
    """lambda2 must be strictly positive for a valid equilibrium."""
    nu, tau = nu_tau
    lam = solve_lambda2_gamma_lt1(baseline_params, nu, tau)
    assert lam > 0, f"lambda2={lam} must be positive"


# ---------------------------------------------------------------------------
# Equilibrium payoffs
# ---------------------------------------------------------------------------

def test_X1_star_power_formula(ZT, baseline_params, nu_tau):
    """X1_star = (x0_1 / eps_gamma) * Z_T^{-1/gamma}."""
    nu, tau = nu_tau
    gamma = baseline_params.gamma
    eps = epsilon_gamma(gamma, nu, tau)
    X1_star, _ = equilibrium_power_two_agent(ZT, baseline_params, nu, tau)
    X1_expected = (baseline_params.x1 / eps) * ZT ** (-1.0 / gamma)
    np.testing.assert_allclose(X1_star, X1_expected, rtol=1e-13)


def test_X2_star_threshold_gamma_lt1(ZT, baseline_params, nu_tau, market):
    """For gamma<1: insured set is upper tail Z_T >= z_{1-alpha2}.
    On the insured set, X2_star = beta1 * X1_star."""
    nu, tau = nu_tau
    alpha2 = baseline_params.alpha2
    beta1 = baseline_params.beta1
    z_thresh = zt_quantile(1.0 - alpha2, market)

    X1_star, X2_star = equilibrium_power_two_agent(ZT, baseline_params, nu, tau)
    insured_mask = ZT >= z_thresh

    np.testing.assert_allclose(
        X2_star[insured_mask],
        beta1 * X1_star[insured_mask],
        rtol=1e-12,
        err_msg="On insured set (upper tail), X2 must equal beta1 * X1",
    )


def test_X2_star_threshold_gamma_gt1(ZT, nu_tau, market):
    """For gamma>1: insured set is lower tail Z_T <= z_{alpha2}.
    On the insured set, X2_star = beta1 * X1_star."""
    nu, tau = nu_tau
    p = PowerTwoAgentParams(x1=3.0, x2=2.0, gamma=1.3, alpha2=0.5, beta1=0.9)
    if not check_condition_37(p, nu, tau):
        pytest.skip("Condition 3.7 not satisfied for gamma=1.3 with these params")

    alpha2, beta1 = p.alpha2, p.beta1
    z_thresh = zt_quantile(alpha2, market)

    X1_star, X2_star = equilibrium_power_two_agent(ZT, p, nu, tau)
    insured_mask = ZT <= z_thresh

    np.testing.assert_allclose(
        X2_star[insured_mask],
        beta1 * X1_star[insured_mask],
        rtol=1e-12,
        err_msg="On insured set (lower tail), X2 must equal beta1 * X1",
    )


def test_budget_feasibility_gamma_lt1(ZT_wide, baseline_params, nu_tau):
    """E[Z_T * X2_star] = x0_2 = 2.0 (wider grid, tolerance allows quadrature error)."""
    nu, tau = nu_tau
    _, X2_star = equilibrium_power_two_agent(ZT_wide, baseline_params, nu, tau)
    result = check_budget_grid(ZT_wide, X2_star, baseline_params.x2, nu, tau, tol=5e-4)
    assert result["passes"], \
        f"Budget error = {result['budget_error']:.4e} exceeds tolerance"


def test_gamma_flip(ZT, nu_tau, market):
    """Insured set flips from upper tail (gamma<1) to lower tail (gamma>1)."""
    nu, tau = nu_tau
    alpha2, beta1 = 0.5, 0.9
    z_med = zt_quantile(0.5, market)   # median of Z_T

    # gamma < 1: insured = upper tail (Z_T >= z_0.5)
    p_lt = PowerTwoAgentParams(x1=3.0, x2=2.0, gamma=0.7,
                               alpha2=alpha2, beta1=beta1)
    X1_lt, X2_lt = equilibrium_power_two_agent(ZT, p_lt, nu, tau)
    upper_mask = ZT >= z_med
    # On upper tail, X2 = beta1 * X1 (binding)
    assert np.allclose(X2_lt[upper_mask], beta1 * X1_lt[upper_mask], rtol=1e-10), \
        "gamma<1: insured set must be upper tail"

    # gamma > 1: insured = lower tail (Z_T <= z_0.5)
    p_gt = PowerTwoAgentParams(x1=3.0, x2=2.0, gamma=1.3,
                               alpha2=alpha2, beta1=beta1)
    if not check_condition_37(p_gt, nu, tau):
        pytest.skip("Condition 3.7 not satisfied for gamma=1.3")
    X1_gt, X2_gt = equilibrium_power_two_agent(ZT, p_gt, nu, tau)
    lower_mask = ZT <= z_med
    assert np.allclose(X2_gt[lower_mask], beta1 * X1_gt[lower_mask], rtol=1e-10), \
        "gamma>1: insured set must be lower tail"
