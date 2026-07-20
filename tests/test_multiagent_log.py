"""Tests for src/multiagent_log.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import lognorm

from src.market import MarketParams, zt_lognormal_params, zt_grid
from src.multiagent_log import (
    solve_lambda_multi,
    construct_disjoint_A_masks,
    equilibrium_multiagent_log,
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
def four_agent_setup(nu_tau, ZT):
    """Four-agent log-utility symmetric parameters."""
    nu, tau = nu_tau
    x0 = np.array([5.0, 4.0, 3.0, 2.0])
    alpha = np.full(4, 0.2)
    beta_matrix = np.full((4, 4), 0.3)
    np.fill_diagonal(beta_matrix, 0.0)

    A_masks = construct_disjoint_A_masks(ZT, alpha, nu, tau)
    lambda_vec, lambda_beta_vec = solve_lambda_multi(x0, alpha, beta_matrix)
    X_star = equilibrium_multiagent_log(
        ZT, x0, alpha, beta_matrix, A_masks, lambda_vec, lambda_beta_vec
    )
    return {
        "x0": x0, "alpha": alpha, "beta_matrix": beta_matrix,
        "A_masks": A_masks, "lambda_vec": lambda_vec,
        "lambda_beta_vec": lambda_beta_vec, "X_star": X_star,
        "nu": nu, "tau": tau,
    }


# ---------------------------------------------------------------------------
# Fixed-point residual
# ---------------------------------------------------------------------------

def test_solve_lambda_fixed_point_residual():
    """lambda_i satisfies the fixed-point equation to within 1e-10."""
    x0 = np.array([5.0, 4.0, 3.0, 2.0])
    alpha = np.full(4, 0.2)
    beta_matrix = np.full((4, 4), 0.3)
    np.fill_diagonal(beta_matrix, 0.0)

    lambda_vec, lambda_beta_vec = solve_lambda_multi(x0, alpha, beta_matrix)

    for i in range(len(x0)):
        lbm = lambda_beta_vec[i]
        rhs = (x0[i] - alpha[i] * max(x0[i], lbm)) / (1.0 - alpha[i])
        assert abs(lambda_vec[i] - rhs) < 1e-10, \
            f"Agent {i+1}: fixed-point residual {abs(lambda_vec[i]-rhs):.2e}"


# ---------------------------------------------------------------------------
# Disjoint masks
# ---------------------------------------------------------------------------

def test_disjoint_masks(four_agent_setup):
    """All pairs of insured-set masks must have zero intersection on the grid."""
    A_masks = four_agent_setup["A_masks"]
    n = len(A_masks)
    for i in range(n):
        for j in range(i + 1, n):
            overlap = np.sum(A_masks[i] & A_masks[j])
            assert overlap == 0, \
                f"Masks A_{i+1} and A_{j+1} overlap in {overlap} grid points"


# ---------------------------------------------------------------------------
# Mask probabilities
# ---------------------------------------------------------------------------

def test_mask_probabilities(four_agent_setup, ZT):
    """Each insured-set mask integrates to alpha_i under the lognormal PDF."""
    A_masks = four_agent_setup["A_masks"]
    nu, tau = four_agent_setup["nu"], four_agent_setup["tau"]
    alpha = four_agent_setup["alpha"]

    pdf_vals = lognorm.pdf(ZT, s=tau, scale=np.exp(nu))
    for i, mask in enumerate(A_masks):
        prob = float(np.trapz(mask.astype(float) * pdf_vals, ZT))
        assert abs(prob - alpha[i]) < 1e-3, \
            f"A_{i+1}: P(A_i)={prob:.4f} target={alpha[i]}"


# ---------------------------------------------------------------------------
# Richest agent unconstrained
# ---------------------------------------------------------------------------

def test_richest_agent_unconstrained(four_agent_setup, ZT):
    """Agent 1 (x0_1=5) remains unconstrained: X1_star = 5 / Z_T for all Z_T."""
    X_star = four_agent_setup["X_star"]
    x0 = four_agent_setup["x0"]
    X1_unc = x0[0] / ZT
    np.testing.assert_allclose(X_star[0], X1_unc, rtol=1e-12,
                               err_msg="Agent 1 must be unconstrained (X1=5/ZT)")


# ---------------------------------------------------------------------------
# Budget equality
# ---------------------------------------------------------------------------

def test_budget_equality():
    """E[Z_T * X_i^*] = x0_i for each agent — verified analytically.

    The spec says 'analytically':
        E[ZT * X_i] = max(x0_i, lbm_i) * alpha_i + lambda_i * (1-alpha_i)
    which equals x0_i exactly by the fixed-point equation.
    """
    x0 = np.array([5.0, 4.0, 3.0, 2.0])
    alpha = np.full(4, 0.2)
    beta_matrix = np.full((4, 4), 0.3)
    np.fill_diagonal(beta_matrix, 0.0)

    lambda_vec, lambda_beta_vec = solve_lambda_multi(x0, alpha, beta_matrix)

    for i in range(len(x0)):
        insured_coeff = max(float(x0[i]), float(lambda_beta_vec[i]))
        budget = alpha[i] * insured_coeff + (1.0 - alpha[i]) * lambda_vec[i]
        assert abs(budget - float(x0[i])) < 1e-10, \
            f"Agent {i+1}: analytical budget={budget:.12f} expected {x0[i]}"


# ---------------------------------------------------------------------------
# Poorer agents distorted
# ---------------------------------------------------------------------------

def test_poorer_agents_distorted(four_agent_setup, ZT):
    """Agents 3 and 4 are distorted away from their unconstrained benchmark."""
    X_star = four_agent_setup["X_star"]
    x0 = four_agent_setup["x0"]

    # Agent 3 (index 2): X3 != x0_3/ZT in general
    X3_unc = x0[2] / ZT
    assert not np.allclose(X_star[2], X3_unc, rtol=1e-6), \
        "Agent 3 should be distorted from x0_3/ZT"

    # Agent 4 (index 3): X4 != x0_4/ZT in general
    X4_unc = x0[3] / ZT
    assert not np.allclose(X_star[3], X4_unc, rtol=1e-6), \
        "Agent 4 should be distorted from x0_4/ZT"
