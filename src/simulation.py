"""Brownian motion and pricing-kernel path simulation."""

from __future__ import annotations

import numpy as np


def simulate_paths(
    T: float,
    n_steps: int,
    n_paths: int,
    theta: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate Brownian motion paths and the corresponding pricing-kernel paths.

    The standard Brownian motion W_t is built by cumulative summation of
    i.i.d. N(0, dt) increments.  The pricing kernel is

        Z_t = exp(-theta * W_t - 0.5 * theta^2 * t).

    Parameters
    ----------
    T : float
        Terminal time.
    n_steps : int
        Number of time steps; the time grid has n_steps + 1 points
        including t = 0.
    n_paths : int
        Number of Monte Carlo paths.
    theta : float
        Market price of risk.
    seed : int
        Random seed for reproducibility (default 42).

    Returns
    -------
    t_grid : np.ndarray
        Shape (n_steps + 1,).  Time points from 0 to T.
    W_paths : np.ndarray
        Shape (n_paths, n_steps + 1).  Brownian motion paths; W_0 = 0.
    Z_paths : np.ndarray
        Shape (n_paths, n_steps + 1).  Pricing-kernel paths; Z_0 = 1.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)

    # Increments: shape (n_paths, n_steps)
    increments = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)

    # Prepend zeros for W_0 = 0, then cumsum along time axis
    W_paths = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1
    )

    # Z_t = exp(-theta * W_t - 0.5 * theta^2 * t)
    Z_paths = np.exp(-theta * W_paths - 0.5 * theta ** 2 * t_grid[np.newaxis, :])
    return t_grid, W_paths, Z_paths


def get_path(paths: np.ndarray, idx: int) -> np.ndarray:
    """Extract a single path from a paths array.

    Parameters
    ----------
    paths : np.ndarray
        Shape (n_paths, n_steps + 1).
    idx : int
        Path index to extract.

    Returns
    -------
    np.ndarray
        Shape (n_steps + 1,).  The idx-th path.
    """
    return paths[idx]
