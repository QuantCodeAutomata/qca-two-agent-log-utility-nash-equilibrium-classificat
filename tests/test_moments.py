"""Tests for src/moments.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import lognorm

from src.moments import (
    epsilon_gamma,
    upper_tail_moment,
    lower_tail_moment,
    truncated_budget_upper_tail,
)

# Standard market parameters (nu = -0.045, tau = 0.3).
NU = -0.045
TAU = 0.3


def _lognormal_pdf(z: float, nu: float = NU, tau: float = TAU) -> float:
    """Evaluate lognormal PDF at z."""
    return float(lognorm.pdf(z, s=tau, scale=np.exp(nu)))


# ---------------------------------------------------------------------------
# epsilon_gamma
# ---------------------------------------------------------------------------

def test_epsilon_gamma_formula():
    """epsilon_gamma = exp(k*nu + 0.5*k^2*tau^2) with k = 1 - 1/gamma."""
    for gamma in [0.5, 0.7, 1.5, 2.0]:
        k = 1.0 - 1.0 / gamma
        expected = float(np.exp(k * NU + 0.5 * k ** 2 * TAU ** 2))
        result = epsilon_gamma(gamma, NU, TAU)
        assert abs(result - expected) < 1e-14, \
            f"gamma={gamma}: eps={result} expected={expected}"


def test_epsilon_gamma_formula_vs_quad():
    """epsilon_gamma matches numerical integration E[Z_T^k]."""
    gamma = 0.7
    k = 1.0 - 1.0 / gamma
    integral, _ = quad(
        lambda z: z ** k * _lognormal_pdf(z), 1e-8, 100.0
    )
    result = epsilon_gamma(gamma, NU, TAU)
    assert abs(result - integral) < 1e-6, \
        f"eps={result} quad={integral}"


def test_epsilon_gamma_special_case():
    """For gamma=2: eps = exp(0.5*nu + 0.5*(0.5)^2*tau^2) = exp(-0.01125)."""
    gamma = 2.0
    k = 0.5
    expected = float(np.exp(k * NU + 0.5 * k ** 2 * TAU ** 2))
    # Verify the exact value
    assert abs(expected - np.exp(-0.01125)) < 1e-14, \
        f"Expected exp(-0.01125) for gamma=2, got {expected}"
    result = epsilon_gamma(gamma, NU, TAU)
    assert abs(result - expected) < 1e-14, \
        f"epsilon_gamma(2, ...)={result} expected {expected}"


# ---------------------------------------------------------------------------
# upper_tail_moment
# ---------------------------------------------------------------------------

def test_upper_tail_moment_formula():
    """upper_tail_moment matches E[Z_T^k * 1{Z_T >= z}] from numerical quad."""
    gamma = 0.7
    z_thresh = 1.0
    k = 1.0 - 1.0 / gamma
    integral, _ = quad(
        lambda z: z ** k * _lognormal_pdf(z), z_thresh, 100.0
    )
    result = upper_tail_moment(gamma, NU, TAU, z_thresh)
    assert abs(result - integral) < 1e-6, \
        f"upper_tail={result} quad={integral}"


def test_upper_tail_moment_decreases_with_threshold():
    """Upper-tail moment must decrease as z_threshold increases."""
    gamma = 0.7
    thresholds = [0.5, 0.8, 1.0, 1.5]
    vals = [upper_tail_moment(gamma, NU, TAU, z) for z in thresholds]
    assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)), \
        "upper_tail_moment must be decreasing in z_threshold"


# ---------------------------------------------------------------------------
# lower_tail_moment
# ---------------------------------------------------------------------------

def test_lower_tail_plus_upper_tail_equals_epsilon():
    """lower_tail + upper_tail == epsilon_gamma for any threshold."""
    for gamma in [0.5, 0.7, 1.5, 2.0]:
        eps = epsilon_gamma(gamma, NU, TAU)
        for z_thresh in [0.5, 1.0, 2.0]:
            lo = lower_tail_moment(gamma, NU, TAU, z_thresh)
            hi = upper_tail_moment(gamma, NU, TAU, z_thresh)
            assert abs(lo + hi - eps) < 1e-14, \
                f"gamma={gamma}, z={z_thresh}: lo+hi={lo+hi} eps={eps}"


# ---------------------------------------------------------------------------
# truncated_budget_upper_tail
# ---------------------------------------------------------------------------

def test_truncated_budget_sign():
    """truncated_budget_upper_tail must be strictly positive."""
    gamma, lambda2, z_thresh = 0.7, 1.5, 0.9
    val = truncated_budget_upper_tail(gamma, NU, TAU, z_thresh, lambda2)
    assert val > 0, f"truncated_budget must be positive, got {val}"


def test_truncated_budget_formula():
    """truncated_budget = lambda2^{-1/gamma} * lower_tail_moment."""
    gamma, lambda2 = 0.7, 2.0
    z_thresh = 0.8
    lo = lower_tail_moment(gamma, NU, TAU, z_thresh)
    expected = float(lambda2 ** (-1.0 / gamma) * lo)
    result = truncated_budget_upper_tail(gamma, NU, TAU, z_thresh, lambda2)
    assert abs(result - expected) < 1e-14, \
        f"result={result} expected={expected}"
