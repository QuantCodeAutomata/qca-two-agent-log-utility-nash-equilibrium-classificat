"""General fixed-point iteration utilities."""

from __future__ import annotations

from typing import Callable

import numpy as np


def fixed_point_iteration(
    f: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-10,
    verbose: bool = False,
) -> tuple[np.ndarray, bool, int]:
    """Find a fixed point of f using successive substitution.

    Iterates  x_{n+1} = f(x_n)  until  ||x_{n+1} - x_n||_inf < tol.

    Parameters
    ----------
    f : Callable
        The map x -> f(x) whose fixed point is sought.  Must accept and
        return np.ndarray of the same shape as x0.
    x0 : np.ndarray
        Initial guess.
    max_iter : int
        Maximum number of iterations (default 1000).
    tol : float
        Convergence tolerance on the infinity-norm of successive iterates
        (default 1e-10).
    verbose : bool
        If True, print the residual at each iteration (default False).

    Returns
    -------
    solution : np.ndarray
        Last iterate, which satisfies the convergence criterion if
        *converged* is True.
    converged : bool
        True if the tolerance was met within *max_iter* steps.
    n_iter : int
        Number of iterations performed.
    """
    x = np.asarray(x0, dtype=float).copy()
    converged = False
    n_iter = 0

    for n_iter in range(1, max_iter + 1):
        x_new = f(x)
        residual = float(np.max(np.abs(x_new - x)))
        if verbose:
            print(f"Iter {n_iter:4d}  residual = {residual:.3e}")
        x = x_new
        if residual < tol:
            converged = True
            break

    return x, converged, n_iter


def check_fixed_point_residual(
    f: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
) -> float:
    """Compute the infinity-norm residual ||f(x) - x||_inf.

    Parameters
    ----------
    f : Callable
        The map whose fixed-point residual is evaluated.
    x : np.ndarray
        Point at which to evaluate the residual.

    Returns
    -------
    float
        ||f(x) - x||_inf.
    """
    x = np.asarray(x, dtype=float)
    return float(np.max(np.abs(f(x) - x)))
