"""Replicating wealth process and hedging strategy (Theorem 3.5)."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def f_func(
    c: float,
    t: float,
    Zt: np.ndarray,
    theta: float,
    T: float,
) -> np.ndarray:
    """Compute the argument of the normal CDF that appears in the replication formula.

    f(c, t) = [ln(c) - ln(Z_t) + 0.5 * theta^2 * (T - t)] / (theta * sqrt(T - t))

    Boundary conventions:
    * c = 0   -> f = +inf  (so that Phi(f) = 1).
    * c = inf -> f = -inf  (so that Phi(f) = 0).
    * t near T (T - t < 1e-10) -> f = +inf if Z_t < c, -inf otherwise.

    Parameters
    ----------
    c : float
        Threshold value (boundary of the insured set).
    t : float
        Current time.
    Zt : np.ndarray
        Array of Z_t values at time t.
    theta : float
        Market price of risk.
    T : float
        Terminal time.

    Returns
    -------
    np.ndarray
        Array of f-values with the same shape as Zt.
    """
    Zt = np.asarray(Zt, dtype=float)
    remaining = T - t

    if c == 0.0:
        return np.full_like(Zt, np.inf)
    if np.isinf(c):
        return np.full_like(Zt, -np.inf)

    if remaining < 1e-10:
        return np.where(Zt < c, np.inf, -np.inf).astype(float)

    return (np.log(c) - np.log(Zt) + 0.5 * theta ** 2 * remaining) / (
        theta * np.sqrt(remaining)
    )


def compute_Y_components(
    t: float,
    Zt: np.ndarray,
    c1: float,
    c2: float,
    theta: float,
    T: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the three Y-components of the replicating wealth.

    Y1(t) = Z_t^{-1} * Phi( f(c1, t))   [pure lower-tail piece]
    Y2(t) = Z_t^{-1} * [Phi(f(c2, t)) - Phi(f(c1, t))]   [interval piece]
    Y3(t) = Z_t^{-1} * Phi(-f(c2, t))   [upper-tail piece]

    For c1 = 0:  Phi(f(c1, t)) = 1  so  Y1 = Z_t^{-1}.

    Parameters
    ----------
    t : float
        Current time.
    Zt : np.ndarray
        Array of Z_t values.
    c1 : float
        Lower boundary of insured set.
    c2 : float
        Upper boundary of insured set.
    theta : float
        Market price of risk.
    T : float
        Terminal time.

    Returns
    -------
    Y1, Y2, Y3 : tuple of np.ndarray
        Each array has the same shape as Zt.
    """
    Zt = np.asarray(Zt, dtype=float)

    f1 = f_func(c1, t, Zt, theta, T)
    f2 = f_func(c2, t, Zt, theta, T)

    Phi_f1 = norm.cdf(f1)
    Phi_f2 = norm.cdf(f2)

    inv_Zt = 1.0 / Zt
    Y1 = inv_Zt * Phi_f1
    Y2 = inv_Zt * (Phi_f2 - Phi_f1)
    Y3 = inv_Zt * norm.cdf(-f2)
    return Y1, Y2, Y3


def compute_phi_components(
    t: float,
    Zt: np.ndarray,
    c1: float,
    c2: float,
    theta: float,
    T: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the three varphi-components of the replicating strategy.

    The portfolio weight (fraction of wealth in the risky asset) for each
    component equals

        varphi_j = (mu / sigma^2) * [Y_j + correction_j / (Z_t * theta * sqrt(T-t))]

    where the corrections use the standard normal PDF phi:

        varphi1 correction: +phi(f(c1,t))
        varphi2 correction: phi(f(c2,t)) - phi(f(c1,t))
        varphi3 correction: -phi(f(c2,t))

    At t near T (T - t < 1e-10) the corrections vanish and the varphi_j
    values are set to (mu/sigma^2) * Y_j directly.

    Parameters
    ----------
    t : float
        Current time.
    Zt : np.ndarray
        Array of Z_t values.
    c1 : float
        Lower boundary of insured set.
    c2 : float
        Upper boundary of insured set.
    theta : float
        Market price of risk.
    T : float
        Terminal time.

    Returns
    -------
    varphi1, varphi2, varphi3 : tuple of np.ndarray
        Each array has the same shape as Zt.
    """
    Zt = np.asarray(Zt, dtype=float)
    mu_over_sigma2 = 0.75  # mu / sigma^2 = 0.03 / 0.04

    Y1, Y2, Y3 = compute_Y_components(t, Zt, c1, c2, theta, T)
    remaining = T - t

    if remaining < 1e-10:
        varphi1 = mu_over_sigma2 * Y1
        varphi2 = mu_over_sigma2 * Y2
        varphi3 = mu_over_sigma2 * Y3
        return varphi1, varphi2, varphi3

    f1 = f_func(c1, t, Zt, theta, T)
    f2 = f_func(c2, t, Zt, theta, T)

    phi1 = norm.pdf(f1)  # phi(f(c1, t))
    phi2 = norm.pdf(f2)  # phi(f(c2, t))

    denom = Zt * theta * np.sqrt(remaining)

    varphi1 = mu_over_sigma2 * (Y1 + phi1 / denom)
    varphi2 = mu_over_sigma2 * (Y2 + (phi2 - phi1) / denom)
    varphi3 = mu_over_sigma2 * (Y3 - phi2 / denom)
    return varphi1, varphi2, varphi3


def compute_constrained_wealth_and_strategy(
    t: float,
    Zt: np.ndarray,
    c1: float,
    c2: float,
    a: float,
    b: float,
    theta: float,
    T: float,
    mu_sigma2_ratio: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the constrained replicating wealth and portfolio strategy.

    The constrained optimal terminal payoff for agent 2 is of the form

        X2^*(T) = a * 1_{Z_T < c1 or Z_T > c2}  +  b * 1_{c1 <= Z_T <= c2}

    whose replicating process at time t is

        X2^*(t) = a * (Y1 + Y3)  +  b * Y2
        pi2^*(t) = a * (varphi1 + varphi3)  +  b * varphi2

    Parameters
    ----------
    t : float
        Current time.
    Zt : np.ndarray
        Array of Z_t values.
    c1 : float
        Lower boundary of insured set.
    c2 : float
        Upper boundary of insured set.
    a : float
        Coefficient on the unconstrained region (outside [c1, c2]).
    b : float
        Coefficient on the insured region [c1, c2].
    theta : float
        Market price of risk.
    T : float
        Terminal time.
    mu_sigma2_ratio : float
        mu / sigma^2 ratio (default 0.75 for mu=0.03, sigma=0.2).

    Returns
    -------
    X2_star_t : np.ndarray
        Replicating wealth of agent 2 at time t.
    pi2_star_t : np.ndarray
        Replicating portfolio strategy (fraction in risky asset) at time t.
    """
    Zt = np.asarray(Zt, dtype=float)
    Y1, Y2, Y3 = compute_Y_components(t, Zt, c1, c2, theta, T)
    varphi1, varphi2, varphi3 = compute_phi_components(t, Zt, c1, c2, theta, T)

    X2_star_t = a * (Y1 + Y3) + b * Y2
    pi2_star_t = a * (varphi1 + varphi3) + b * varphi2
    return X2_star_t, pi2_star_t


def compute_benchmark_strategy(
    Zt: np.ndarray,
    x0: float,
    mu_sigma2_ratio: float = 0.75,
) -> np.ndarray:
    """Compute the Merton (unconstrained log-utility) portfolio strategy.

    The unconstrained optimal wealth is X^*(t) = x0 / Z_t, and the
    corresponding fraction of wealth invested in the risky asset is

        pi^*(t) = (x0 / Z_t) * (mu / sigma^2).

    Parameters
    ----------
    Zt : np.ndarray
        Array of Z_t values.
    x0 : float
        Initial wealth.
    mu_sigma2_ratio : float
        mu / sigma^2 (default 0.75).

    Returns
    -------
    np.ndarray
        Portfolio strategy pi^*(t) = (x0 / Z_t) * (mu / sigma^2).
    """
    return (x0 / np.asarray(Zt, dtype=float)) * mu_sigma2_ratio
