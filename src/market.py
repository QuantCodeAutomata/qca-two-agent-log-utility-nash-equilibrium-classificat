"""Black-Scholes market model parameters and Z_T (pricing kernel) utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class MarketParams:
    """Parameters for the Black-Scholes market model.

    Attributes
    ----------
    r : float
        Risk-free interest rate.
    mu : float
        Drift of the risky asset.
    sigma : float
        Volatility of the risky asset.
    theta : float
        Market price of risk, theta = (mu - r) / sigma.
    T : float
        Terminal time horizon.
    """

    r: float = 0.0
    mu: float = 0.03
    sigma: float = 0.2
    theta: float = 0.15
    T: float = 4.0


def zt_lognormal_params(params: MarketParams) -> tuple[float, float]:
    """Return the lognormal distribution parameters (nu, tau) for Z_T.

    Z_T = exp(-theta * W_T - 0.5 * theta^2 * T) is lognormal with
    ln(Z_T) ~ N(nu, tau^2) where nu = -0.5*theta^2*T and tau = theta*sqrt(T).

    Parameters
    ----------
    params : MarketParams
        Market model parameters.

    Returns
    -------
    nu : float
        Mean of ln(Z_T).  nu = -0.5 * theta^2 * T.
    tau : float
        Std-dev of ln(Z_T).  tau = theta * sqrt(T).
    """
    nu = -0.5 * params.theta ** 2 * params.T
    tau = params.theta * np.sqrt(params.T)
    return nu, tau


def zt_quantile(p: float, params: MarketParams) -> float:
    """Return the p-th quantile of the Z_T distribution.

    z_p = exp(nu + tau * Phi^{-1}(p))

    Parameters
    ----------
    p : float
        Probability level in (0, 1).
    params : MarketParams
        Market model parameters.

    Returns
    -------
    float
        The p-th quantile of Z_T.
    """
    nu, tau = zt_lognormal_params(params)
    return float(np.exp(nu + tau * norm.ppf(p)))


def zt_grid(
    params: MarketParams,
    q_low: float = 0.001,
    q_high: float = 0.999,
    n: int = 2000,
) -> np.ndarray:
    """Return a dense grid of Z_T values spanning quantiles [q_low, q_high].

    Parameters
    ----------
    params : MarketParams
        Market model parameters.
    q_low : float
        Lower quantile bound (default 0.001).
    q_high : float
        Upper quantile bound (default 0.999).
    n : int
        Number of grid points (default 2000).

    Returns
    -------
    np.ndarray
        1-D array of length n with Z_T values in ascending order.
    """
    z_lo = zt_quantile(q_low, params)
    z_hi = zt_quantile(q_high, params)
    return np.linspace(z_lo, z_hi, n)


def zt_pdf(z: np.ndarray, params: MarketParams) -> np.ndarray:
    """Evaluate the lognormal PDF of Z_T at values z.

    Parameters
    ----------
    z : np.ndarray
        Array of positive Z_T values.
    params : MarketParams
        Market model parameters.

    Returns
    -------
    np.ndarray
        PDF values at each element of z.
    """
    nu, tau = zt_lognormal_params(params)
    z = np.asarray(z, dtype=float)
    log_z = np.log(z)
    return (1.0 / (z * tau * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * ((log_z - nu) / tau) ** 2
    )


def zt_cdf(z: np.ndarray, params: MarketParams) -> np.ndarray:
    """Evaluate the lognormal CDF of Z_T at values z.

    Parameters
    ----------
    z : np.ndarray
        Array of positive Z_T values.
    params : MarketParams
        Market model parameters.

    Returns
    -------
    np.ndarray
        CDF values at each element of z.
    """
    nu, tau = zt_lognormal_params(params)
    z = np.asarray(z, dtype=float)
    return norm.cdf((np.log(z) - nu) / tau)


def simulate_zt(
    params: MarketParams,
    n_paths: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Simulate terminal pricing-kernel values Z_T.

    Z_T = exp(-theta * sqrt(T) * N - 0.5 * theta^2 * T)  with  N ~ N(0,1).

    Parameters
    ----------
    params : MarketParams
        Market model parameters.
    n_paths : int
        Number of Monte Carlo paths (default 10 000).
    seed : int
        Random seed for reproducibility (default 42).

    Returns
    -------
    np.ndarray
        1-D array of length n_paths containing simulated Z_T values.
    """
    rng = np.random.default_rng(seed)
    N = rng.standard_normal(n_paths)
    return np.exp(-params.theta * np.sqrt(params.T) * N - 0.5 * params.theta ** 2 * params.T)
