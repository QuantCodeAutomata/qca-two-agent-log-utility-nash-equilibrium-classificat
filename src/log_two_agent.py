"""Two-agent log-utility Nash equilibrium (Theorem 3.3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TwoAgentLogParams:
    """Parameters for the two-agent log-utility Nash equilibrium.

    Attributes
    ----------
    x1 : float
        Initial wealth of agent 1.
    x2 : float
        Initial wealth of agent 2.
    alpha1 : float
        Probability level for agent 1's insured set.
    alpha2 : float
        Probability level for agent 2's insured set.
    beta1 : float
        Fraction of agent 1's wealth used as the floor for agent 2.
    beta2 : float
        Fraction of agent 2's wealth used as the floor for agent 1
        (not actively used in the two-agent log case but included for
        symmetry).
    """

    x1: float = 3.0
    x2: float = 2.0
    alpha1: float = 0.2
    alpha2: float = 0.2
    beta1: float = 0.9
    beta2: float = 0.9


def classify_log_two_agent(params: TwoAgentLogParams) -> str:
    """Classify the type of Nash equilibrium for the two-agent log problem.

    Applies the case analysis of Theorem 3.3 using the shorthand
    x0_1 = params.x1, x0_2 = params.x2.

    Parameters
    ----------
    params : TwoAgentLogParams
        Model parameters.

    Returns
    -------
    str
        One of:
        ``'no_equilibrium'``            – no equilibrium exists,
        ``'unconstrained'``             – both agents hold unconstrained
                                          Merton portfolios,
        ``'infinite_equilibrium'``      – a continuum of equilibria exists
                                          (alpha2 < 1 case),
        ``'unique_unconstrained_alpha2_1'`` – unique equilibrium when
                                              alpha2 == 1 and
                                              alpha1*beta1*beta2 < 1.
    """
    x0_1 = params.x1
    x0_2 = params.x2
    alpha1 = params.alpha1
    alpha2 = params.alpha2
    beta1 = params.beta1
    beta2 = params.beta2

    # Necessary condition: x0_2 >= alpha2 * beta1 * x0_1
    if x0_2 < alpha2 * beta1 * x0_1:
        return "no_equilibrium"

    # Special case: alpha2 == 1
    if alpha2 == 1:
        if alpha1 * beta1 * beta2 < 1:
            return "unique_unconstrained_alpha2_1"
        return "no_equilibrium"

    # alpha2 < 1 cases
    if x0_2 >= beta1 * x0_1:
        return "unconstrained"

    if alpha2 * beta1 * x0_1 <= x0_2 < beta1 * x0_1:
        return "infinite_equilibrium"

    return "no_equilibrium"


def equilibrium_log_two_agent(
    ZT: np.ndarray,
    params: TwoAgentLogParams,
    A2_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Nash equilibrium terminal wealths for the two-agent log problem.

    Parameters
    ----------
    ZT : np.ndarray
        Array of Z_T values (pricing kernel at terminal time).
    params : TwoAgentLogParams
        Model parameters.
    A2_mask : np.ndarray
        Boolean array of shape ``(len(ZT),)``; ``True`` where the Z_T value
        belongs to the insured set A_2.

    Returns
    -------
    X1_star : np.ndarray
        Optimal terminal wealth of agent 1.
    X2_star : np.ndarray
        Optimal terminal wealth of agent 2.
    """
    ZT = np.asarray(ZT, dtype=float)
    A2_mask = np.asarray(A2_mask, dtype=bool)
    case = classify_log_two_agent(params)

    x0_1 = params.x1
    x0_2 = params.x2
    alpha2 = params.alpha2
    beta1 = params.beta1

    if case in ("unconstrained", "unique_unconstrained_alpha2_1"):
        X1_star = unconstrained_wealth(ZT, x0_1)
        X2_star = unconstrained_wealth(ZT, x0_2)
        return X1_star, X2_star

    if case == "infinite_equilibrium":
        X1_star = unconstrained_wealth(ZT, x0_1)
        coeff_Ac = piecewise_coeff_on_Ac(params)
        X2_star = np.where(A2_mask, beta1 * x0_1 / ZT, coeff_Ac / ZT)
        return X1_star, X2_star

    raise ValueError(
        f"No equilibrium exists for given parameters (case='{case}'). "
        "Check that the necessary conditions of Theorem 3.3 are satisfied."
    )


def unconstrained_wealth(ZT: np.ndarray, x0: float) -> np.ndarray:
    """Compute the unconstrained (Merton) log-utility terminal wealth.

    The optimal terminal wealth is X^* = x0 / Z_T.

    Parameters
    ----------
    ZT : np.ndarray
        Array of Z_T values.
    x0 : float
        Initial wealth.

    Returns
    -------
    np.ndarray
        Optimal terminal wealth x0 / Z_T.
    """
    return x0 / np.asarray(ZT, dtype=float)


def piecewise_coeff_on_Ac(params: TwoAgentLogParams) -> float:
    """Return the constant coefficient for agent 2's wealth on A_2^c.

    In the ``'infinite_equilibrium'`` case the optimal terminal wealth of
    agent 2 on the complement of her insured set is

        X2_star|_{A_2^c} = coeff / Z_T

    where  coeff = (x0_2 - alpha2 * beta1 * x0_1) / (1 - alpha2).

    Parameters
    ----------
    params : TwoAgentLogParams
        Model parameters.

    Returns
    -------
    float
        The coefficient (x0_2 - alpha2*beta1*x0_1) / (1 - alpha2).
    """
    x0_1 = params.x1
    x0_2 = params.x2
    alpha2 = params.alpha2
    beta1 = params.beta1
    return (x0_2 - alpha2 * beta1 * x0_1) / (1.0 - alpha2)
