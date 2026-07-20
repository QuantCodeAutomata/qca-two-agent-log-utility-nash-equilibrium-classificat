"""Power utility moments for the pricing kernel Z_T (Experiment 3)."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def epsilon_gamma(gamma: float, nu: float, tau: float) -> float:
    """Compute E[Z_T^{1 - 1/gamma}] for lognormal Z_T ~ LN(nu, tau^2).

    Since Z_T is lognormal,

        E[Z_T^k] = exp(k * nu + 0.5 * k^2 * tau^2)

    with k = 1 - 1/gamma.

    Parameters
    ----------
    gamma : float
        Risk-aversion parameter (gamma != 1).
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    float
        E[Z_T^{1 - 1/gamma}].
    """
    k = 1.0 - 1.0 / gamma
    return float(np.exp(k * nu + 0.5 * k ** 2 * tau ** 2))


def upper_tail_moment(
    gamma: float,
    nu: float,
    tau: float,
    z_threshold: float,
) -> float:
    """Compute E[Z_T^{1 - 1/gamma} * 1{Z_T >= z_threshold}].

    For lognormal Z_T with parameters (nu, tau):

        E[Z_T^k * 1{Z_T >= z}]
            = eps_gamma * Phi(-(ln(z) - nu - tau^2 * k) / tau)

    where k = 1 - 1/gamma and eps_gamma = E[Z_T^k].

    Parameters
    ----------
    gamma : float
        Risk-aversion parameter.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).
    z_threshold : float
        Lower threshold z for the indicator 1{Z_T >= z}.

    Returns
    -------
    float
        E[Z_T^{1-1/gamma} * 1{Z_T >= z_threshold}].
    """
    k = 1.0 - 1.0 / gamma
    eps = epsilon_gamma(gamma, nu, tau)
    arg = -(np.log(z_threshold) - nu - tau ** 2 * k) / tau
    return float(eps * norm.cdf(arg))


def lower_tail_moment(
    gamma: float,
    nu: float,
    tau: float,
    z_threshold: float,
) -> float:
    """Compute E[Z_T^{1 - 1/gamma} * 1{Z_T <= z_threshold}].

    Uses the complement:
        E[Z_T^k * 1{Z_T <= z}] = eps_gamma - E[Z_T^k * 1{Z_T >= z}].

    Parameters
    ----------
    gamma : float
        Risk-aversion parameter.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).
    z_threshold : float
        Upper threshold z for the indicator 1{Z_T <= z}.

    Returns
    -------
    float
        E[Z_T^{1-1/gamma} * 1{Z_T <= z_threshold}].
    """
    eps = epsilon_gamma(gamma, nu, tau)
    return float(eps - upper_tail_moment(gamma, nu, tau, z_threshold))


def truncated_budget_upper_tail(
    gamma: float,
    nu: float,
    tau: float,
    z_threshold: float,
    lambda2: float,
) -> float:
    """Compute E[Z_T * (lambda2 * Z_T)^{-1/gamma} * 1{Z_T < z_threshold}].

    Simplifies to

        lambda2^{-1/gamma} * E[Z_T^{1-1/gamma} * 1{Z_T < z_threshold}]
        = lambda2^{-1/gamma} * lower_tail_moment(gamma, nu, tau, z_threshold).

    Parameters
    ----------
    gamma : float
        Risk-aversion parameter.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).
    z_threshold : float
        Upper threshold for the indicator 1{Z_T < z_threshold}.
    lambda2 : float
        Lagrange multiplier (must be > 0).

    Returns
    -------
    float
        E[Z_T * (lambda2 * Z_T)^{-1/gamma} * 1{Z_T < z_threshold}].
    """
    return float(lambda2 ** (-1.0 / gamma) * lower_tail_moment(gamma, nu, tau, z_threshold))
