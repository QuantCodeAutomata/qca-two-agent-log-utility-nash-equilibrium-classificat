"""Experiment 4: Multi-Agent Log-Utility Nash Equilibrium (n=4 agents).

Four log-utility agents compete with symmetric cross-insurance constraints.
The disjoint insured sets partition the Z_T support into four equiprobable
left-to-right intervals.

Parameters: n=4, alpha_i=0.2 (all i), beta_ij=0.3 (all i≠j), x0=(5,4,3,2).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.market import MarketParams, zt_lognormal_params, zt_quantile, zt_grid
from src.multiagent_log import (
    solve_lambda_multi,
    construct_disjoint_A_masks,
    equilibrium_multiagent_log,
)
from src.validation import check_budget_grid, check_prob_constraint_grid

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _ensure_results():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp4():
    _ensure_results()

    # ------------------------------------------------------------------
    # 1. Market parameters
    # ------------------------------------------------------------------
    market = MarketParams(T=4.0, r=0.0, mu=0.03, sigma=0.2, theta=0.15)
    nu, tau = zt_lognormal_params(market)
    ZT = zt_grid(market, n=2000)

    # ------------------------------------------------------------------
    # 2. Multi-agent parameters
    # ------------------------------------------------------------------
    n = 4
    x0 = np.array([5.0, 4.0, 3.0, 2.0])
    alpha = np.full(n, 0.2)
    beta_matrix = np.full((n, n), 0.3)
    np.fill_diagonal(beta_matrix, 0.0)

    print("Multi-agent log utility parameters:")
    print(f"  n = {n}")
    print(f"  x0 = {x0}")
    print(f"  alpha = {alpha}")
    print(f"  beta (off-diag) = {beta_matrix[0,1]}")

    # Check Theorem 4.2 applicability: sum(alpha) <= 1
    sum_alpha = float(np.sum(alpha))
    print(f"\nsum(alpha) = {sum_alpha:.4f}  (Theorem 4.2 requires <= 1)")
    assert sum_alpha <= 1.0, f"sum(alpha)={sum_alpha} must be <= 1 for Theorem 4.2"

    # ------------------------------------------------------------------
    # 3. Build disjoint insured sets A_i = (z_{(i-1)*0.2}, z_{i*0.2}]
    # ------------------------------------------------------------------
    A_masks = construct_disjoint_A_masks(ZT, alpha, nu, tau)
    print("\nInsured-set boundaries (quantiles):")
    cumulative = np.concatenate([[0.0], np.cumsum(alpha)])
    for i in range(n):
        p_lo, p_hi = float(cumulative[i]), float(cumulative[i + 1])
        z_lo = 0.0 if p_lo == 0.0 else zt_quantile(p_lo, market)
        z_hi = zt_quantile(p_hi, market)
        prob = float(np.mean(A_masks[i]))   # approximate using grid
        print(f"  A_{i+1}: ({z_lo:.4f}, {z_hi:.4f}]   "
              f"mask fraction on grid = {prob:.4f}")

    # ------------------------------------------------------------------
    # 4. Solve lambda fixed-point system
    # ------------------------------------------------------------------
    lambda_vec, lambda_beta_vec = solve_lambda_multi(x0, alpha, beta_matrix)
    print("\nConverged lambda values:")
    for i in range(n):
        print(f"  lambda_{i+1} = {lambda_vec[i]:.6f}  "
              f"(x0_{i+1} = {x0[i]:.1f},  "
              f"lambda_beta_{i+1} = {lambda_beta_vec[i]:.6f})")

    # ------------------------------------------------------------------
    # 5. Compute equilibrium wealths for all agents
    # ------------------------------------------------------------------
    X_star = equilibrium_multiagent_log(
        ZT, x0, alpha, beta_matrix, A_masks, lambda_vec, lambda_beta_vec
    )  # shape (n, len(ZT))

    X_unc = np.array([x0[i] / ZT for i in range(n)])   # unconstrained benchmarks

    # ------------------------------------------------------------------
    # 6. Verify richest agent remains unconstrained: X1_star = 5/ZT
    # ------------------------------------------------------------------
    max_rel_err_X1 = float(np.max(np.abs(X_star[0] - X_unc[0]) / X_unc[0]))
    print(f"\nMax relative error for X1_star vs 5/ZT: {max_rel_err_X1:.2e}")
    assert max_rel_err_X1 < 1e-10, "Agent 1 should be unconstrained"

    # ------------------------------------------------------------------
    # 7. Figure 10: all agents' equilibrium and unconstrained wealth
    # ------------------------------------------------------------------
    colors = ["C0", "C1", "C2", "C3"]
    fig, ax = plt.subplots(figsize=(9, 6))
    for i in range(n):
        ax.plot(ZT, X_star[i], color=colors[i], linewidth=2,
                label=rf"$X_{i+1}^*$ (constrained)")
        ax.plot(ZT, X_unc[i], color=colors[i], linewidth=1.2,
                linestyle="--", alpha=0.6, label=rf"$X_{i+1}^0 = {x0[i]:.0f}/Z_T$")

    # Add vertical lines at insured-set boundaries
    for k in range(1, n):
        p_k = float(cumulative[k])
        z_k = zt_quantile(p_k, market)
        ax.axvline(z_k, color="gray", linestyle=":", linewidth=0.8)

    ax.set_xlabel(r"$Z_T$")
    ax.set_ylabel("Terminal Wealth")
    ax.set_title(
        "Fig 10 – Multi-Agent Log Equilibrium ($n=4$,\n"
        r"$\alpha_i=0.2$, $\beta_{ij}=0.3$, $x_0=(5,4,3,2)$)"
    )
    ax.legend(ncol=2, fontsize=8)
    ax.set_xlim(ZT[0], ZT[-1])
    fig.tight_layout()
    p10 = os.path.join(RESULTS_DIR, "fig10_multiagent_log.png")
    fig.savefig(p10, dpi=120)
    plt.close(fig)
    print(f"\nSaved: {p10}")

    # ------------------------------------------------------------------
    # 8. Validation: budget and probability constraints for each agent
    # ------------------------------------------------------------------
    rows = []
    for i in range(n):
        r_b = check_budget_grid(ZT, X_star[i], float(x0[i]), nu, tau)

        # Probability constraint: P(Z_T in A_i) = alpha_i
        # Compute via lognormal integration of the mask indicator
        from scipy.stats import lognorm as _lognorm
        sigma_ln, scale_ln = tau, float(np.exp(nu))
        pdf_vals = _lognorm.pdf(ZT, s=sigma_ln, scale=scale_ln)
        prob_A_i = float(np.trapz(A_masks[i].astype(float) * pdf_vals, ZT))
        prob_err = abs(prob_A_i - alpha[i])

        # Verify agents 3 and 4 are distorted
        is_distorted = not np.allclose(X_star[i], X_unc[i], rtol=1e-6)

        rows.append({
            "Agent": f"Agent {i+1}",
            "x0_i": x0[i],
            "Budget Error": f"{r_b['budget_error']:.2e}",
            "P(A_i)": f"{prob_A_i:.4f}",
            "Target alpha_i": alpha[i],
            "Prob Error": f"{prob_err:.2e}",
            "Distorted from unc.": is_distorted,
        })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("VALIDATION TABLE (Multi-Agent Log)")
    print("=" * 80)
    print(df.to_string(index=False))

    # Check that agents 3 and 4 are distorted
    assert rows[2]["Distorted from unc."], "Agent 3 should be distorted"
    assert rows[3]["Distorted from unc."], "Agent 4 should be distorted"
    print("\nAgents 3 and 4 are distorted from unconstrained. ✓")

    csv_path = os.path.join(RESULTS_DIR, "exp4_validation.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    print("\nExp 4 complete.")


if __name__ == "__main__":
    run_exp4()
