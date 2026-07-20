"""Experiment 5: Restricted Best-Response Search (sum alpha > 1).

When sum(alpha_i) > 1 an exact log-utility Nash equilibrium need not exist.
This script applies the restricted piecewise-constant best-response search
of Theorem 4.4 / Section 4.2 to find an approximate equilibrium.

NOTE: This is a methodological reproduction.  The restricted search finds the
best piecewise-constant strategy on m equiprobable bins; it does NOT provide
a full equilibrium characterisation.

Parameters: n=2, alpha=[0.7, 0.7] (sum=1.4>1), x0=[3, 2],
            beta_matrix=[[0,0.5],[0.5,0]], m=10 bins.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from src.market import MarketParams, zt_lognormal_params, zt_grid
from src.restricted_search import (
    build_equiprobable_partition,
    solve_restricted_fixed_point,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _ensure_results():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp5():
    _ensure_results()

    # ------------------------------------------------------------------
    # 1. Market parameters
    # ------------------------------------------------------------------
    market = MarketParams(T=4.0, r=0.0, mu=0.03, sigma=0.2, theta=0.15)
    nu, tau = zt_lognormal_params(market)
    ZT = zt_grid(market, n=2000)

    # ------------------------------------------------------------------
    # 2. Agent parameters (sum alpha > 1 → outside Theorem 4.2 regime)
    # ------------------------------------------------------------------
    n = 2
    m = 10
    x0 = np.array([3.0, 2.0])
    alpha = np.array([0.7, 0.7])
    beta_matrix = np.array([[0.0, 0.5], [0.5, 0.0]])

    sum_alpha = float(np.sum(alpha))
    ell = [int(round(a * m)) for a in alpha]

    print("=" * 60)
    print("Exp 5 – Restricted Search (sum alpha > 1)")
    print("=" * 60)
    print(f"  n={n}, m={m}, x0={x0.tolist()}")
    print(f"  alpha={alpha.tolist()}  sum(alpha)={sum_alpha:.2f}  (> 1)")
    print(f"  beta_matrix =\n{beta_matrix}")
    print(f"  ell_i (insured cells) = {ell}")
    print(f"  budget_i = m * x0_i = {[m*float(xi) for xi in x0]}")
    print()
    print("DISCLAIMER: sum(alpha)>1 means Theorem 4.2 does not apply.")
    print("This is a methodological illustration of the restricted search.")

    # ------------------------------------------------------------------
    # 3. Build equiprobable partition
    # ------------------------------------------------------------------
    lower_bounds, upper_bounds = build_equiprobable_partition(m, nu, tau)
    print("\nEquiprobable partition (m=10 bins):")
    for k in range(m):
        lo = lower_bounds[k]
        hi = upper_bounds[k]
        print(f"  B_{k+1}: ({lo:.4f}, {hi:.4f}]")

    # ------------------------------------------------------------------
    # 4. Run restricted fixed-point search
    # ------------------------------------------------------------------
    result = solve_restricted_fixed_point(
        n=n, m=m, x0=x0, alpha=alpha,
        beta_matrix=beta_matrix, nu=nu, tau=tau,
        max_iter=200, tol=1e-6,
    )
    lambda_matrix = result["lambda_matrix"]   # shape (m, n)
    converged = result["converged"]
    n_iter = result["n_iter"]

    # ------------------------------------------------------------------
    # 5. Transparency report
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TRANSPARENCY REPORT")
    print("=" * 60)
    print(f"  Solver:       best-response iteration (brute-force C({m},{ell[0]}))")
    print(f"  Max iter:     200")
    print(f"  Tolerance:    1e-6")
    print(f"  Converged:    {converged}")
    print(f"  n_iter:       {n_iter}")
    if not converged:
        print("  NOTE: Did not converge — best-response cycles are expected")
        print("        for sum(alpha)>1 games.  Showing last iterate.")

    print("\nLambda matrix (rows=bins, cols=agents):")
    header = "  " + "  ".join(f"{'Agent '+str(i+1):>10}" for i in range(n))
    print(header)
    for k in range(m):
        row_str = "  ".join(f"{lambda_matrix[k, i]:>10.4f}" for i in range(n))
        print(f"  B_{k+1:<2}  {row_str}")

    # ------------------------------------------------------------------
    # 6. Budget validation: sum_k lambda_{k,i} == m * x0_i
    # ------------------------------------------------------------------
    print("\nBudget validation (sum_k lambda_{k,i} should equal m*x0_i):")
    for i in range(n):
        total = float(np.sum(lambda_matrix[:, i]))
        target = m * float(x0[i])
        err = abs(total - target)
        print(f"  Agent {i+1}: sum lambda = {total:.4f}  target = {target:.1f}  "
              f"err = {err:.4e}")

    # ------------------------------------------------------------------
    # 7. Probability constraint validation
    # ------------------------------------------------------------------
    print("\nProbability constraint validation:")
    print("  (fraction of m bins where lambda_{k,i} >= beta*lambda_{k,j})")
    for i in range(n):
        count_satisfied = 0
        for k in range(m):
            j = 1 - i   # the other agent
            if lambda_matrix[k, i] >= beta_matrix[i, j] * lambda_matrix[k, j]:
                count_satisfied += 1
        frac = count_satisfied / m
        print(f"  Agent {i+1}: {count_satisfied}/{m} bins satisfied  "
              f"(fraction={frac:.2f}, target alpha={alpha[i]:.1f})")

    # ------------------------------------------------------------------
    # 8. Compute terminal wealth X_i(ZT) = lambda_{k,i} / ZT on each bin
    # ------------------------------------------------------------------
    X_func = np.full((n, len(ZT)), np.nan)
    for k in range(m):
        lo = lower_bounds[k]
        hi = upper_bounds[k] if not np.isinf(upper_bounds[k]) else ZT[-1] * 10
        bin_mask = (ZT >= lo) & (ZT <= hi)
        if k == m - 1:
            bin_mask = ZT >= lo
        for i in range(n):
            X_func[i, bin_mask] = lambda_matrix[k, i] / ZT[bin_mask]

    X_unc = np.array([x0[i] / ZT for i in range(n)])

    # ------------------------------------------------------------------
    # 9. Figure 11: X_i vs Z_T (step function)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i in range(n):
        ax = axes[i]
        ax.plot(ZT, X_func[i], linewidth=2, label=rf"$X_{i+1}^*$ (restricted)")
        ax.plot(ZT, X_unc[i], "--", linewidth=1.5, color="k",
                label=rf"$X_{i+1}^0 = {x0[i]:.0f}/Z_T$")
        # Bin boundaries
        for k in range(1, m):
            ax.axvline(upper_bounds[k - 1], color="gray", linestyle=":",
                       linewidth=0.8)
        ax.set_xlabel(r"$Z_T$")
        ax.set_ylabel("Terminal Wealth")
        ax.set_title(
            rf"Fig 11 – Agent {i+1} Restricted Strategy ($\alpha_{i+1}=0.7$)"
        )
        ax.legend()
    fig.suptitle(
        "Restricted Best-Response Search  "
        r"($\sum\alpha_i=1.4>1$, $m=10$ bins)"
    )
    fig.tight_layout()
    p11 = os.path.join(RESULTS_DIR, "fig11_restricted_search.png")
    fig.savefig(p11, dpi=120)
    plt.close(fig)
    print(f"\nSaved: {p11}")

    print("\nExp 5 complete.")


if __name__ == "__main__":
    run_exp5()
