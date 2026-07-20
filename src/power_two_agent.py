"""Power utility two-agent Nash equilibrium (Theorem 3.6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from src.market import zt_quantile, MarketParams
from src.moments import (
    epsilon_gamma,
    upper_tail_moment,
    lower_tail_moment,
)


@dataclass
class PowerTwoAgentParams:
    """Parameters for the two-agent power-utility Nash equilibrium.

    Attributes
    ----------
    x1 : float
        Initial wealth of agent 1.
    x2 : float
        Initial wealth of agent 2.
    gamma : float
        Relative risk-aversion parameter (gamma != 1, typically 0 < gamma < 2).
    alpha1 : float
        Probability level for agent 1's insured set.
    alpha2 : float
        Probability level for agent 2's insured set.
    beta1 : float
        Floor fraction: agent 2 is guaranteed at least beta1 * X1^*(T) on her
        insured set.
    """

    x1: float = 3.0
    x2: float = 2.0
    gamma: float = 0.7
    alpha1: float = 0.2
    alpha2: float = 0.5
    beta1: float = 0.9


# ---------------------------------------------------------------------------
# Condition checks
# ---------------------------------------------------------------------------

def check_condition_36(
    params: PowerTwoAgentParams,
    nu: float,
    tau: float,
) -> bool:
    """Check Condition 3.6 for the case 0 < gamma < 1.

    The condition requires:
    (i)  beta1 * x0_1 > x0_2
    (ii) x0_2 >= (beta1 * x0_1 / eps_gamma) * E[Z_T^{1-1/gamma} * 1{Z_T >= z_{1-alpha2}}]

    where eps_gamma = E[Z_T^{1-1/gamma}] and z_{1-alpha2} is the (1-alpha2)-quantile
    of Z_T.

    Parameters
    ----------
    params : PowerTwoAgentParams
        Model parameters.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    bool
        True if both sub-conditions hold.
    """
    x0_1 = params.x1
    x0_2 = params.x2
    beta1 = params.beta1
    gamma = params.gamma
    alpha2 = params.alpha2

    if not (beta1 * x0_1 > x0_2):
        return False

    eps = epsilon_gamma(gamma, nu, tau)
    z_thresh = _quantile(1.0 - alpha2, nu, tau)
    upper = upper_tail_moment(gamma, nu, tau, z_thresh)
    rhs = (beta1 * x0_1 / eps) * upper
    return bool(x0_2 >= rhs)


def check_condition_37(
    params: PowerTwoAgentParams,
    nu: float,
    tau: float,
) -> bool:
    """Check Condition 3.7 for the case gamma > 1.

    The condition requires:
    (i)  beta1 * x0_1 > x0_2
    (ii) x0_2 >= (beta1 * x0_1 / eps_gamma) * E[Z_T^{1-1/gamma} * 1{Z_T <= z_{alpha2}}]

    where z_{alpha2} is the alpha2-quantile of Z_T.

    Parameters
    ----------
    params : PowerTwoAgentParams
        Model parameters.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    bool
        True if both sub-conditions hold.
    """
    x0_1 = params.x1
    x0_2 = params.x2
    beta1 = params.beta1
    gamma = params.gamma
    alpha2 = params.alpha2

    if not (beta1 * x0_1 > x0_2):
        return False

    eps = epsilon_gamma(gamma, nu, tau)
    z_thresh = _quantile(alpha2, nu, tau)
    lower = lower_tail_moment(gamma, nu, tau, z_thresh)
    rhs = (beta1 * x0_1 / eps) * lower
    return bool(x0_2 >= rhs)


# ---------------------------------------------------------------------------
# Lambda solvers
# ---------------------------------------------------------------------------

def solve_lambda2_gamma_lt1(
    params: PowerTwoAgentParams,
    nu: float,
    tau: float,
) -> float:
    """Solve for the Lagrange multiplier lambda2 when 0 < gamma < 1.

    Explicit formula:

        lambda2 = lower_tail_moment(z_{1-alpha2})^gamma
                  / [x0_2 - (beta1*x0_1/eps)*upper_tail_moment(z_{1-alpha2})]^gamma

    where the moments are computed for k = 1 - 1/gamma.

    Parameters
    ----------
    params : PowerTwoAgentParams
        Model parameters.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    float
        Lagrange multiplier lambda2 > 0.
    """
    x0_1 = params.x1
    x0_2 = params.x2
    beta1 = params.beta1
    gamma = params.gamma
    alpha2 = params.alpha2

    eps = epsilon_gamma(gamma, nu, tau)
    z_thresh = _quantile(1.0 - alpha2, nu, tau)

    upper = upper_tail_moment(gamma, nu, tau, z_thresh)
    lower = lower_tail_moment(gamma, nu, tau, z_thresh)

    numerator = lower ** gamma
    denominator = (x0_2 - (beta1 * x0_1 / eps) * upper) ** gamma
    return float(numerator / denominator)


def solve_lambda2_gamma_gt1(
    params: PowerTwoAgentParams,
    nu: float,
    tau: float,
) -> float:
    """Solve for the Lagrange multiplier lambda2 when gamma > 1.

    For gamma > 1 the insured region is {Z_T <= z_{alpha2}} and the free
    region is {Z_T > z_{alpha2}}.

    The budget constraint for agent 2 reads:

        lambda2^{-1/gamma} * lower_tail_moment(z_{alpha2})
        + (beta1*x0_1/eps) * upper_tail_moment(z_{alpha2})
        = x0_2

    which is solved by Brent's method.

    Parameters
    ----------
    params : PowerTwoAgentParams
        Model parameters.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    float
        Lagrange multiplier lambda2 > 0.
    """
    x0_1 = params.x1
    x0_2 = params.x2
    beta1 = params.beta1
    gamma = params.gamma
    alpha2 = params.alpha2

    eps = epsilon_gamma(gamma, nu, tau)
    z_thresh = _quantile(alpha2, nu, tau)

    lower = lower_tail_moment(gamma, nu, tau, z_thresh)
    upper = upper_tail_moment(gamma, nu, tau, z_thresh)
    insured_contrib = (beta1 * x0_1 / eps) * upper

    def budget_error(lam: float) -> float:
        return lam ** (-1.0 / gamma) * lower + insured_contrib - x0_2

    # bracket: for large lambda the free-region contribution vanishes
    lam_lo, lam_hi = 1e-12, 1e12
    return float(brentq(budget_error, lam_lo, lam_hi, xtol=1e-14, rtol=1e-12))


# ---------------------------------------------------------------------------
# Equilibrium payoffs
# ---------------------------------------------------------------------------

def equilibrium_power_two_agent(
    ZT: np.ndarray,
    params: PowerTwoAgentParams,
    nu: float,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Nash equilibrium terminal wealths for the two-agent power problem.

    Agent 1 always holds the unconstrained power-utility portfolio:

        X1^*(T) = (x0_1 / eps_gamma) * Z_T^{-1/gamma}

    For 0 < gamma < 1 (insured set is upper tail {Z_T >= z_{1-alpha2}}):

        X2^*(T) = (lambda2 * Z_T)^{-1/gamma}     if Z_T < z_{1-alpha2}
                = beta1 * X1^*(T)                 if Z_T >= z_{1-alpha2}

    For gamma > 1 (insured set is lower tail {Z_T <= z_{alpha2}}):

        X2^*(T) = (lambda2 * Z_T)^{-1/gamma}     if Z_T > z_{alpha2}
                = beta1 * X1^*(T)                 if Z_T <= z_{alpha2}

    Parameters
    ----------
    ZT : np.ndarray
        Array of Z_T values.
    params : PowerTwoAgentParams
        Model parameters.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    X1_star : np.ndarray
        Optimal terminal wealth of agent 1.
    X2_star : np.ndarray
        Optimal terminal wealth of agent 2.
    """
    ZT = np.asarray(ZT, dtype=float)
    x0_1 = params.x1
    gamma = params.gamma
    alpha2 = params.alpha2
    beta1 = params.beta1

    eps = epsilon_gamma(gamma, nu, tau)
    X1_base = (x0_1 / eps) * ZT ** (-1.0 / gamma)
    X1_star = X1_base.copy()

    if 0.0 < gamma < 1.0:
        lambda2 = solve_lambda2_gamma_lt1(params, nu, tau)
        z_thresh = _quantile(1.0 - alpha2, nu, tau)
        free_mask = ZT < z_thresh
        X2_star = np.where(
            free_mask,
            (lambda2 * ZT) ** (-1.0 / gamma),
            beta1 * X1_base,
        )
    elif gamma > 1.0:
        lambda2 = solve_lambda2_gamma_gt1(params, nu, tau)
        z_thresh = _quantile(alpha2, nu, tau)
        free_mask = ZT > z_thresh
        X2_star = np.where(
            free_mask,
            (lambda2 * ZT) ** (-1.0 / gamma),
            beta1 * X1_base,
        )
    else:
        raise ValueError("gamma == 1 is the log-utility case; use log_two_agent module.")

    return X1_star, X2_star


def unconstrained_power_wealth(
    ZT: np.ndarray,
    x0: float,
    gamma: float,
    eps_gamma: float,
) -> np.ndarray:
    """Compute the unconstrained power-utility optimal terminal wealth.

    X^*(T) = (x0 / eps_gamma) * Z_T^{-1/gamma}

    Parameters
    ----------
    ZT : np.ndarray
        Array of Z_T values.
    x0 : float
        Initial wealth.
    gamma : float
        Risk-aversion parameter.
    eps_gamma : float
        E[Z_T^{1-1/gamma}] for the given distribution.

    Returns
    -------
    np.ndarray
        Optimal terminal wealth array.
    """
    return (x0 / eps_gamma) * np.asarray(ZT, dtype=float) ** (-1.0 / gamma)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _quantile(p: float, nu: float, tau: float) -> float:
    """Return the p-th quantile of LN(nu, tau^2) without needing MarketParams."""
    from scipy.stats import norm as _norm
    return float(np.exp(nu + tau * _norm.ppf(p)))
