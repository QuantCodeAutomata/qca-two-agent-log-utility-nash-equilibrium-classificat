"""Budget and probability constraint validation utilities."""

from __future__ import annotations

import numpy as np

from src.market import zt_pdf


def check_budget_mc(
    ZT_samples: np.ndarray,
    X_samples: np.ndarray,
    x0: float,
    tol: float = 1e-3,
) -> dict:
    """Validate the budget constraint E[Z_T * X] = x0 via Monte Carlo.

    Parameters
    ----------
    ZT_samples : np.ndarray
        Shape (n,). Simulated Z_T values.
    X_samples : np.ndarray
        Shape (n,). Corresponding optimal terminal wealth values.
    x0 : float
        Initial wealth (the target budget).
    tol : float
        Absolute tolerance for declaring the constraint satisfied
        (default 1e-3).

    Returns
    -------
    dict
        ``{'budget_error': float, 'passes': bool}`` where ``budget_error``
        is |E[Z_T * X] - x0| estimated by the sample mean.
    """
    ZT_samples = np.asarray(ZT_samples, dtype=float)
    X_samples = np.asarray(X_samples, dtype=float)
    budget_mc = float(np.mean(ZT_samples * X_samples))
    error = abs(budget_mc - x0)
    return {"budget_error": error, "passes": bool(error <= tol)}


def check_budget_grid(
    ZT_grid: np.ndarray,
    X_grid: np.ndarray,
    x0: float,
    nu: float,
    tau: float,
    tol: float = 1e-6,
) -> dict:
    """Validate the budget constraint via numerical integration on a grid.

    Approximates E[Z_T * X] = integral Z * X(Z) * f_{Z_T}(Z) dZ using the
    trapezoidal rule weighted by the lognormal PDF.

    Parameters
    ----------
    ZT_grid : np.ndarray
        Shape (n,). Dense, sorted grid of Z_T values.
    X_grid : np.ndarray
        Shape (n,). Optimal terminal wealth evaluated on ZT_grid.
    x0 : float
        Initial wealth (target budget).
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).
    tol : float
        Absolute tolerance (default 1e-6).

    Returns
    -------
    dict
        ``{'budget_error': float, 'passes': bool}``.
    """
    from scipy.stats import lognorm as _lognorm

    ZT_grid = np.asarray(ZT_grid, dtype=float)
    X_grid = np.asarray(X_grid, dtype=float)

    # lognormal PDF: Z_T ~ LN(nu, tau^2)
    sigma_ln = tau
    scale_ln = np.exp(nu)
    pdf_vals = _lognorm.pdf(ZT_grid, s=sigma_ln, scale=scale_ln)

    integrand = ZT_grid * X_grid * pdf_vals
    budget_num = float(np.trapz(integrand, ZT_grid))
    error = abs(budget_num - x0)
    return {"budget_error": error, "passes": bool(error <= tol)}


def check_prob_constraint_mc(
    ZT_samples: np.ndarray,
    X_samples: np.ndarray,
    ref_samples: np.ndarray,
    beta: float,
    alpha: float,
    tol: float = 1e-2,
) -> dict:
    """Validate the probability constraint P(X >= beta * ref) >= alpha via MC.

    Parameters
    ----------
    ZT_samples : np.ndarray
        Shape (n,). Simulated Z_T values (unused directly, kept for API
        symmetry with the grid version).
    X_samples : np.ndarray
        Shape (n,). Constrained agent's optimal terminal wealth.
    ref_samples : np.ndarray
        Shape (n,). Reference agent's optimal terminal wealth.
    beta : float
        Floor fraction.
    alpha : float
        Required probability level.
    tol : float
        Tolerance below alpha that is still considered passing (default 1e-2).

    Returns
    -------
    dict
        ``{'prob_value': float, 'alpha': float, 'passes': bool}``.
    """
    X_samples = np.asarray(X_samples, dtype=float)
    ref_samples = np.asarray(ref_samples, dtype=float)
    prob = float(np.mean(X_samples >= beta * ref_samples))
    return {
        "prob_value": prob,
        "alpha": alpha,
        "passes": bool(prob >= alpha - tol),
    }


def check_prob_constraint_grid(
    ZT_grid: np.ndarray,
    X_grid: np.ndarray,
    ref_grid: np.ndarray,
    beta: float,
    alpha: float,
    nu: float,
    tau: float,
    tol: float = 1e-6,
) -> dict:
    """Validate the probability constraint P(X >= beta * ref) >= alpha analytically.

    Integrates the lognormal PDF over the region where X_grid >= beta * ref_grid
    using the trapezoidal rule.

    Parameters
    ----------
    ZT_grid : np.ndarray
        Shape (n,). Dense, sorted grid of Z_T values.
    X_grid : np.ndarray
        Shape (n,). Constrained agent's optimal terminal wealth on the grid.
    ref_grid : np.ndarray
        Shape (n,). Reference agent's optimal terminal wealth on the grid.
    beta : float
        Floor fraction.
    alpha : float
        Required probability level.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).
    tol : float
        Absolute tolerance (default 1e-6).

    Returns
    -------
    dict
        ``{'prob_value': float, 'alpha': float, 'passes': bool}``.
    """
    from scipy.stats import lognorm as _lognorm

    ZT_grid = np.asarray(ZT_grid, dtype=float)
    X_grid = np.asarray(X_grid, dtype=float)
    ref_grid = np.asarray(ref_grid, dtype=float)

    sigma_ln = tau
    scale_ln = np.exp(nu)
    pdf_vals = _lognorm.pdf(ZT_grid, s=sigma_ln, scale=scale_ln)

    indicator = (X_grid >= beta * ref_grid).astype(float)
    prob = float(np.trapz(indicator * pdf_vals, ZT_grid))
    return {
        "prob_value": prob,
        "alpha": alpha,
        "passes": bool(prob >= alpha - tol),
    }
