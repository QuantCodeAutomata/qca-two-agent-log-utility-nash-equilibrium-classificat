"""Multi-agent log-utility Nash equilibrium (Theorem 4.2)."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def solve_lambda_multi(
    x0: np.ndarray,
    alpha: np.ndarray,
    beta_matrix: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the fixed-point system for multi-agent log-utility equilibrium.

    Each agent i satisfies the fixed-point condition:

        lambda_i = [x0_i - alpha_i * max(x0_i, lambda_beta_minus_i)] / (1 - alpha_i)

    where  lambda_beta_minus_i = sum_{j != i} beta_{ij} * lambda_j.

    Fixed-point iteration is initialised with lambda_i = x0_i.

    Parameters
    ----------
    x0 : np.ndarray
        Shape (n,). Initial wealth of each agent.
    alpha : np.ndarray
        Shape (n,). Probability level of each agent's insured set.
    beta_matrix : np.ndarray
        Shape (n, n). beta_matrix[i, j] is the floor fraction that agent i
        must guarantee relative to agent j (diagonal entries are ignored).
    max_iter : int
        Maximum number of fixed-point iterations (default 1000).
    tol : float
        Convergence tolerance on the sup-norm of successive iterates
        (default 1e-10).

    Returns
    -------
    lambda_vec : np.ndarray
        Shape (n,). Converged lambda_i values.
    lambda_beta_vec : np.ndarray
        Shape (n,). lambda_beta_minus_i = sum_{j!=i} beta_{ij} * lambda_j
        for each agent i.
    """
    x0 = np.asarray(x0, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    beta_matrix = np.asarray(beta_matrix, dtype=float)
    n = len(x0)

    lambda_vec = x0.copy()

    for _ in range(max_iter):
        # For each agent i, compute sum_{j!=i} beta_{ij} * lambda_j
        # beta_matrix[i, :] with diagonal zeroed contributes only j != i
        beta_no_diag = beta_matrix.copy()
        np.fill_diagonal(beta_no_diag, 0.0)
        lambda_beta = beta_no_diag @ lambda_vec  # shape (n,)

        lambda_new = np.empty(n, dtype=float)
        for i in range(n):
            alpha_i = alpha[i]
            if alpha_i == 1.0:
                # Limit case: agent i's insured set covers everything
                lambda_new[i] = lambda_vec[i]
            else:
                lbm = lambda_beta[i]
                lambda_new[i] = (x0[i] - alpha_i * max(x0[i], lbm)) / (1.0 - alpha_i)

        if np.max(np.abs(lambda_new - lambda_vec)) < tol:
            lambda_vec = lambda_new
            break
        lambda_vec = lambda_new

    # Recompute lambda_beta with converged values
    beta_no_diag = beta_matrix.copy()
    np.fill_diagonal(beta_no_diag, 0.0)
    lambda_beta_vec = beta_no_diag @ lambda_vec
    return lambda_vec, lambda_beta_vec


def construct_disjoint_A_masks(
    ZT: np.ndarray,
    alpha: np.ndarray,
    nu: float,
    tau: float,
) -> list[np.ndarray]:
    """Build disjoint insured sets A_1, ..., A_n as boolean masks on ZT.

    The sets partition [0, infty) into n+1 intervals by quantiles:

        A_i = (z_{p_{i-1}}, z_{p_i}]

    where p_i = sum_{j=1}^{i} alpha_j and z_p = exp(nu + tau * Phi^{-1}(p)).

    The leftmost boundary is 0 (z_0 = 0) and the rightmost is infinity.

    Parameters
    ----------
    ZT : np.ndarray
        Array of Z_T values.
    alpha : np.ndarray
        Shape (n,). Probability level of each agent's insured set.
        Must satisfy sum(alpha) <= 1.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    list of np.ndarray
        List of n boolean masks, one per agent.
    """
    ZT = np.asarray(ZT, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    n = len(alpha)

    cumulative = np.concatenate([[0.0], np.cumsum(alpha)])
    masks: list[np.ndarray] = []

    for i in range(n):
        p_lo = cumulative[i]
        p_hi = cumulative[i + 1]

        if p_lo == 0.0:
            z_lo = 0.0
        else:
            z_lo = float(np.exp(nu + tau * norm.ppf(p_lo)))

        if p_hi >= 1.0:
            z_hi = np.inf
        else:
            z_hi = float(np.exp(nu + tau * norm.ppf(p_hi)))

        mask = (ZT > z_lo) & (ZT <= z_hi)
        masks.append(mask)

    return masks


def equilibrium_multiagent_log(
    ZT: np.ndarray,
    x0: np.ndarray,
    alpha: np.ndarray,
    beta_matrix: np.ndarray,
    A_masks: list[np.ndarray],
    lambda_vec: np.ndarray,
    lambda_beta_vec: np.ndarray,
) -> np.ndarray:
    """Compute Nash equilibrium terminal wealths for the multi-agent log problem.

    On the insured set A_i the optimal wealth is:

        X_i^*(T) = max(x0_i, lambda_beta_minus_i) / Z_T

    On the complement A_i^c:

        X_i^*(T) = lambda_i / Z_T

    Parameters
    ----------
    ZT : np.ndarray
        Shape (m,). Array of Z_T values.
    x0 : np.ndarray
        Shape (n,). Initial wealth of each agent.
    alpha : np.ndarray
        Shape (n,). Probability levels (not directly used here, included for
        API symmetry).
    beta_matrix : np.ndarray
        Shape (n, n). Floor fraction matrix (not directly used here).
    A_masks : list of np.ndarray
        Length n. Boolean mask arrays; A_masks[i] is True on agent i's insured
        set.
    lambda_vec : np.ndarray
        Shape (n,). Lagrange multipliers from :func:`solve_lambda_multi`.
    lambda_beta_vec : np.ndarray
        Shape (n,). Cross-agent lambda sums from :func:`solve_lambda_multi`.

    Returns
    -------
    np.ndarray
        Shape (n, m). Row i contains X_i^*(T) evaluated at each Z_T value.
    """
    ZT = np.asarray(ZT, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    lambda_vec = np.asarray(lambda_vec, dtype=float)
    lambda_beta_vec = np.asarray(lambda_beta_vec, dtype=float)

    n = len(x0)
    m = len(ZT)
    X_star = np.empty((n, m), dtype=float)

    for i in range(n):
        mask_i = np.asarray(A_masks[i], dtype=bool)
        insured_coeff = max(x0[i], lambda_beta_vec[i])
        free_coeff = lambda_vec[i]

        X_star[i] = np.where(mask_i, insured_coeff / ZT, free_coeff / ZT)

    return X_star
