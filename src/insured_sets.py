"""Insured set geometry utilities (Experiment 2)."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def compute_c2_from_c1(
    c1: float,
    alpha: float,
    nu: float,
    tau: float,
) -> float:
    """Compute the upper boundary c2 of the insured interval [c1, c2] given c1.

    The insured set A has lognormal probability alpha:
      P(c1 <= Z_T <= c2) = alpha.

    For a left-tail set (c1 = 0):
      c2 = exp(nu + tau * Phi^{-1}(alpha))

    For an interval set (c1 > 0):
      c2 = exp(nu + tau * Phi^{-1}(alpha + Phi((ln(c1) - nu) / tau)))

    Parameters
    ----------
    c1 : float
        Lower boundary of the insured set (0 for a left-tail set).
    alpha : float
        Target probability P(Z_T in A) = alpha.
    nu : float
        Mean parameter of ln(Z_T).
    tau : float
        Std-dev parameter of ln(Z_T).

    Returns
    -------
    float
        Upper boundary c2 such that P(c1 <= Z_T <= c2) = alpha.
    """
    if c1 == 0.0:
        return float(np.exp(nu + tau * norm.ppf(alpha)))

    p_below_c1 = norm.cdf((np.log(c1) - nu) / tau)
    return float(np.exp(nu + tau * norm.ppf(alpha + p_below_c1)))


def make_A2_mask(
    ZT: np.ndarray,
    c1: float,
    c2: float,
) -> np.ndarray:
    """Return a boolean mask for the insured set A = {c1 <= Z_T <= c2}.

    Parameters
    ----------
    ZT : np.ndarray
        Array of Z_T values.
    c1 : float
        Lower boundary of the insured set.
    c2 : float
        Upper boundary of the insured set.

    Returns
    -------
    np.ndarray
        Boolean array; ``True`` where ``c1 <= ZT <= c2``.
    """
    ZT = np.asarray(ZT, dtype=float)
    return (ZT >= c1) & (ZT <= c2)


def validate_A2_probability(
    c1: float,
    c2: float,
    nu: float,
    tau: float,
    alpha: float,
    tol: float = 1e-6,
) -> bool:
    """Check that the lognormal probability of [c1, c2] equals alpha.

    Computes  P(c1 <= Z_T <= c2) = Phi((ln(c2)-nu)/tau) - Phi((ln(c1)-nu)/tau)
    (with Phi(-inf) = 0 for c1 = 0) and verifies it is within *tol* of alpha.

    Parameters
    ----------
    c1 : float
        Lower boundary of the insured set (0 for a left-tail set).
    c2 : float
        Upper boundary of the insured set.
    nu : float
        Mean parameter of ln(Z_T).
    tau : float
        Std-dev parameter of ln(Z_T).
    alpha : float
        Expected probability level.
    tol : float
        Absolute tolerance (default 1e-6).

    Returns
    -------
    bool
        ``True`` if |P(A) - alpha| <= tol.
    """
    p_c2 = norm.cdf((np.log(c2) - nu) / tau)
    p_c1 = 0.0 if c1 == 0.0 else norm.cdf((np.log(c1) - nu) / tau)
    prob = p_c2 - p_c1
    return bool(abs(prob - alpha) <= tol)
