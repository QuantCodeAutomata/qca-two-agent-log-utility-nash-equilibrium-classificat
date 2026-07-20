"""Tests for src/validation.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.market import MarketParams, zt_lognormal_params, zt_grid, simulate_zt
from src.validation import (
    check_budget_mc,
    check_budget_grid,
    check_prob_constraint_mc,
    check_prob_constraint_grid,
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
def ZT_samples(market) -> np.ndarray:
    return simulate_zt(market, n_paths=50_000, seed=99)


@pytest.fixture()
def ZT_grid(market) -> np.ndarray:
    return zt_grid(market, n=2000)


@pytest.fixture()
def ZT_grid_wide(market) -> np.ndarray:
    """Wider grid (q_low=1e-6) to reduce lognormal tail-truncation error."""
    return zt_grid(market, q_low=1e-6, q_high=1 - 1e-6, n=5000)


# ---------------------------------------------------------------------------
# check_budget_mc
# ---------------------------------------------------------------------------

def test_budget_mc_passes_known(ZT_samples):
    """X = x0 / Z_T implies Z_T * X = x0 exactly for every sample."""
    x0 = 3.0
    X_samples = x0 / ZT_samples    # Z_T * X = x0 for each sample
    result = check_budget_mc(ZT_samples, X_samples, x0)
    assert result["budget_error"] < 1e-12, \
        f"budget_error={result['budget_error']:.2e} should be ~0"
    assert result["passes"] is True


def test_budget_mc_fails_wrong_x0(ZT_samples):
    """Wrong x0 (2× true value) gives a large budget error that fails."""
    x0_true = 3.0
    X_samples = x0_true / ZT_samples
    wrong_x0 = x0_true * 2.0    # deliberately wrong
    result = check_budget_mc(ZT_samples, X_samples, wrong_x0, tol=1e-3)
    # Budget error = |x0_true - wrong_x0| = x0_true
    assert result["budget_error"] > 1e-3, \
        f"Expected large budget error, got {result['budget_error']:.4f}"
    assert result["passes"] is False


# ---------------------------------------------------------------------------
# check_budget_grid
# ---------------------------------------------------------------------------

def test_budget_grid_passes_known(ZT_grid_wide, nu_tau):
    """X = x0 / Z_T satisfies E[Z_T * X] = x0 on a wider dense grid.

    The wider grid (q_low=1e-6) keeps lognormal tail-truncation error
    well below 1e-4, allowing a tight tolerance.
    """
    nu, tau = nu_tau
    x0 = 2.0
    X_grid = x0 / ZT_grid_wide
    result = check_budget_grid(ZT_grid_wide, X_grid, x0, nu, tau, tol=1e-4)
    assert result["passes"] is True, \
        f"budget_error={result['budget_error']:.2e}"


def test_budget_grid_fails_wrong_x0(ZT_grid, nu_tau):
    """X = x0/ZT with wrong target fails the budget check."""
    nu, tau = nu_tau
    x0_true = 2.0
    X_grid = x0_true / ZT_grid
    wrong_x0 = 5.0
    result = check_budget_grid(ZT_grid, X_grid, wrong_x0, nu, tau, tol=1e-5)
    assert result["passes"] is False


# ---------------------------------------------------------------------------
# check_prob_constraint_mc
# ---------------------------------------------------------------------------

def test_prob_constraint_known(ZT_samples):
    """P(X1 >= beta * X2) = 1.0 when X1 = 3/ZT, X2 = 2/ZT, beta = 1.2.
    Condition: 3 >= 1.2 * 2 = 2.4 holds always.
    """
    X1 = 3.0 / ZT_samples
    X2 = 2.0 / ZT_samples
    beta, alpha = 1.2, 0.8
    result = check_prob_constraint_mc(ZT_samples, X1, X2, beta, alpha)
    assert abs(result["prob_value"] - 1.0) < 1e-12, \
        f"Expected P=1.0, got {result['prob_value']}"
    assert result["passes"] is True


def test_prob_constraint_mc_fails_never_satisfied(ZT_samples):
    """P(X1 >= beta * X2) = 0.0 when X1 = 1/ZT, X2 = 3/ZT, beta = 1.0.
    Condition: 1 >= 3 is always False.
    """
    X1 = 1.0 / ZT_samples
    X2 = 3.0 / ZT_samples
    result = check_prob_constraint_mc(ZT_samples, X1, X2, beta=1.0, alpha=0.5, tol=0.01)
    assert result["prob_value"] < 1e-12, \
        f"Expected P=0, got {result['prob_value']}"
    assert result["passes"] is False


# ---------------------------------------------------------------------------
# check_prob_constraint_grid
# ---------------------------------------------------------------------------

def test_prob_constraint_grid_always_true(ZT_grid, nu_tau):
    """P(X1 >= beta * X2) = 1.0 when X1/X2 = const > beta holds everywhere."""
    nu, tau = nu_tau
    X1 = 3.0 / ZT_grid
    X2 = 2.0 / ZT_grid
    beta, alpha = 1.0, 0.9     # 3 >= 1.0*2 always
    result = check_prob_constraint_grid(ZT_grid, X1, X2, beta, alpha, nu, tau)
    assert result["prob_value"] > 0.99, \
        f"Expected P~1.0, got {result['prob_value']:.4f}"
    assert result["passes"] is True
