"""Restricted piecewise-constant strategy search (Theorem 4.4, Section 4.2)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import norm


def build_equiprobable_partition(
    m: int,
    nu: float,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an equiprobable quantile partition of the Z_T support.

    Divides the Z_T support into m bins of equal lognormal probability 1/m:

        B_k = (z_{(k-1)/m}, z_{k/m}]   for k = 1, ..., m

    where z_p = exp(nu + tau * Phi^{-1}(p)).  The first lower bound is set to
    0 and the last upper bound is set to infinity.

    Parameters
    ----------
    m : int
        Number of bins.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).

    Returns
    -------
    lower_bounds : np.ndarray
        Shape (m,). Lower boundary of each bin.
    upper_bounds : np.ndarray
        Shape (m,). Upper boundary of each bin.
    """
    lower_bounds = np.empty(m, dtype=float)
    upper_bounds = np.empty(m, dtype=float)

    lower_bounds[0] = 0.0
    upper_bounds[-1] = np.inf

    for k in range(1, m):
        p = k / m
        z_p = float(np.exp(nu + tau * norm.ppf(p)))
        upper_bounds[k - 1] = z_p
        lower_bounds[k] = z_p

    return lower_bounds, upper_bounds


def best_response_agent(
    agent_idx: int,
    lambda_matrix: np.ndarray,
    x0: np.ndarray,
    alpha: np.ndarray,
    beta_matrix: np.ndarray,
    m: int,
) -> np.ndarray:
    """Compute the best-response piecewise-constant strategy for one agent.

    Solves the discrete optimisation problem (PD_i) for agent *agent_idx*:

        maximise   sum_{k=1}^{m} ln(lambda_{k,i})
        subject to sum_{k=1}^{m} lambda_{k,i} = m * x0_i
                   lambda_{k,i} >= sum_{j != i} beta_{ij} * lambda_{k,j}
                       for exactly ell_i = round(alpha_i * m) cells (insured)

    The set of insured cells is chosen to maximise the objective by brute-force
    enumeration over C(m, ell_i) patterns (feasible for small m).  For each
    candidate insured set pattern the constrained cells are set to the floor
    value and the remaining budget is distributed equally among the free cells.

    Parameters
    ----------
    agent_idx : int
        Index of the agent (0-based).
    lambda_matrix : np.ndarray
        Shape (m, n).  Current lambda values; column j holds the strategy of
        agent j across the m bins.
    x0 : np.ndarray
        Shape (n,). Initial wealth of each agent.
    alpha : np.ndarray
        Shape (n,). Probability levels (insured set sizes as fractions).
    beta_matrix : np.ndarray
        Shape (n, n). Floor fraction matrix.
    m : int
        Number of equiprobable bins.

    Returns
    -------
    np.ndarray
        Shape (m,). Optimal lambda values for agent *agent_idx* across bins.
    """
    i = agent_idx
    n = len(x0)
    alpha_i = alpha[i]
    budget_i = m * x0[i]
    ell_i = int(round(alpha_i * m))

    # Floor values for each bin: sum_{j != i} beta_{ij} * lambda_{k,j}
    floors = np.zeros(m, dtype=float)
    for j in range(n):
        if j != i:
            floors += beta_matrix[i, j] * lambda_matrix[:, j]

    best_obj = -np.inf
    best_lambda = np.ones(m, dtype=float) * (budget_i / m)

    if ell_i == 0:
        # No insured cells: equal-budget free solution
        lam = np.full(m, budget_i / m)
        return lam

    for insured_cells in combinations(range(m), ell_i):
        insured_set = set(insured_cells)
        free_cells = [k for k in range(m) if k not in insured_set]

        # Constrained cells receive exactly their floor value
        insured_sum = sum(floors[k] for k in insured_cells)
        remaining = budget_i - insured_sum

        if remaining < 0:
            # Infeasible pattern: floors already exceed budget
            continue

        n_free = len(free_cells)
        if n_free > 0:
            equal_share = remaining / n_free
        elif abs(remaining) > 1e-10:
            # No free cells but remaining budget leftover – infeasible
            continue
        else:
            equal_share = 0.0

        lam = np.empty(m, dtype=float)
        for k in insured_cells:
            lam[k] = floors[k]
        for k in free_cells:
            lam[k] = equal_share

        # Objective = sum ln(lambda_k); skip if any lambda <= 0
        if np.any(lam <= 0.0):
            continue
        obj = float(np.sum(np.log(lam)))
        if obj > best_obj:
            best_obj = obj
            best_lambda = lam.copy()

    return best_lambda


def solve_restricted_fixed_point(
    n: int,
    m: int,
    x0: np.ndarray,
    alpha: np.ndarray,
    beta_matrix: np.ndarray,
    nu: float,
    tau: float,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict:
    """Iterate best-responses until convergence to a restricted Nash equilibrium.

    Starting from the equal-budget initialisation, each agent plays their
    best response in turn until the sup-norm change in the lambda matrix falls
    below *tol*.

    Parameters
    ----------
    n : int
        Number of agents.
    m : int
        Number of equiprobable bins.
    x0 : np.ndarray
        Shape (n,). Initial wealth of each agent.
    alpha : np.ndarray
        Shape (n,). Probability levels.
    beta_matrix : np.ndarray
        Shape (n, n). Floor fraction matrix.
    nu : float
        Mean of ln(Z_T).
    tau : float
        Std-dev of ln(Z_T).
    max_iter : int
        Maximum number of full-cycle iterations (default 100).
    tol : float
        Convergence tolerance on sup-norm of lambda changes (default 1e-6).

    Returns
    -------
    dict
        ``{'lambda_matrix': ndarray shape (m, n), 'converged': bool,
        'n_iter': int}``.
    """
    x0 = np.asarray(x0, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    beta_matrix = np.asarray(beta_matrix, dtype=float)

    # Initialise: every agent spreads budget equally
    lambda_matrix = np.column_stack([np.full(m, x0[i]) for i in range(n)])

    converged = False
    iteration = 0

    for iteration in range(1, max_iter + 1):
        lambda_old = lambda_matrix.copy()
        for i in range(n):
            lambda_matrix[:, i] = best_response_agent(
                i, lambda_matrix, x0, alpha, beta_matrix, m
            )
        delta = float(np.max(np.abs(lambda_matrix - lambda_old)))
        if delta < tol:
            converged = True
            break

    return {
        "lambda_matrix": lambda_matrix,
        "converged": converged,
        "n_iter": iteration,
    }
