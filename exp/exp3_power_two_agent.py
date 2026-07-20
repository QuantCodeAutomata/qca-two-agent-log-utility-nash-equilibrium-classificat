"""Experiment 3: Power-Utility Two-Agent Nash Equilibrium.

Demonstrates the equilibrium structure for power-utility agents and the
"tail-location flip" that occurs as gamma crosses 1.

Baseline: gamma=0.7, alpha2=0.5, beta1=0.9, x0_1=3, x0_2=2.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.market import MarketParams, zt_lognormal_params, zt_quantile, zt_grid, simulate_zt
from src.moments import epsilon_gamma
from src.power_two_agent import (
    PowerTwoAgentParams,
    check_condition_36,
    check_condition_37,
    solve_lambda2_gamma_lt1,
    solve_lambda2_gamma_gt1,
    equilibrium_power_two_agent,
    unconstrained_power_wealth,
)
from src.validation import check_budget_grid, check_prob_constraint_grid

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _ensure_results():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _compute_and_plot_equilibrium(
    ax, ZT, params: PowerTwoAgentParams, nu: float, tau: float,
    label_suffix: str = "", show_legend: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute equilibrium and add both agents' wealth to ax; return (X1, X2)."""
    eps = epsilon_gamma(params.gamma, nu, tau)
    X1_star, X2_star = equilibrium_power_two_agent(ZT, params, nu, tau)
    X2_unc = unconstrained_power_wealth(ZT, params.x2, params.gamma, eps)

    ax.plot(ZT, X1_star, label=rf"$X_1^*${label_suffix}", linewidth=2)
    ax.plot(ZT, X2_star, label=rf"$X_2^*${label_suffix}", linewidth=2)
    ax.plot(ZT, X2_unc, "--", linewidth=1.5, label=rf"$X_2^0${label_suffix}")
    if show_legend:
        ax.legend()
    return X1_star, X2_star


def run_exp3():
    _ensure_results()

    # ------------------------------------------------------------------
    # 1. Market parameters
    # ------------------------------------------------------------------
    market = MarketParams(T=4.0, r=0.0, mu=0.03, sigma=0.2, theta=0.15)
    nu, tau = zt_lognormal_params(market)
    ZT = zt_grid(market, n=2000)

    # ------------------------------------------------------------------
    # 2. Baseline power-utility parameters
    # ------------------------------------------------------------------
    x0_1, x0_2 = 3.0, 2.0
    gamma_base = 0.7
    alpha2_base = 0.5
    beta1_base = 0.9

    base_params = PowerTwoAgentParams(
        x1=x0_1, x2=x0_2, gamma=gamma_base,
        alpha2=alpha2_base, beta1=beta1_base,
    )

    # ------------------------------------------------------------------
    # 3. Compute epsilon_gamma and verify condition 3.6
    # ------------------------------------------------------------------
    eps_base = epsilon_gamma(gamma_base, nu, tau)
    print(f"epsilon_gamma({gamma_base}, {nu}, {tau}) = {eps_base:.6f}")

    cond36 = check_condition_36(base_params, nu, tau)
    print(f"Condition 3.6 satisfied: {cond36}")
    assert cond36, "Condition 3.6 must hold for baseline"

    # ------------------------------------------------------------------
    # 4. Solve lambda2 for baseline
    # ------------------------------------------------------------------
    lambda2_base = solve_lambda2_gamma_lt1(base_params, nu, tau)
    print(f"lambda2 (gamma={gamma_base}) = {lambda2_base:.6f}")
    assert lambda2_base > 0, "lambda2 must be positive"

    # ------------------------------------------------------------------
    # 5. Compute equilibrium terminal wealths
    # ------------------------------------------------------------------
    X1_star, X2_star = equilibrium_power_two_agent(ZT, base_params, nu, tau)
    X2_unc = unconstrained_power_wealth(ZT, x0_2, gamma_base, eps_base)

    # ------------------------------------------------------------------
    # 6. Figure 8: X1_star, X2_star, X2^0 vs Z_T (baseline)
    # ------------------------------------------------------------------
    z_thresh_base = zt_quantile(1.0 - alpha2_base, market)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ZT, X1_star, label=rf"$X_1^*(Z_T)$  ($\gamma={gamma_base}$)", linewidth=2)
    ax.plot(ZT, X2_star, label=rf"$X_2^*(Z_T)$  constrained", linewidth=2)
    ax.plot(ZT, X2_unc, "--", linewidth=1.5,
            label=rf"$X_2^0(Z_T)$  unconstrained")
    ax.axvline(z_thresh_base, color="gray", linestyle=":", linewidth=1.2,
               label=rf"$z_{{1-\alpha_2}} = {z_thresh_base:.3f}$")
    ax.set_xlabel(r"$Z_T$")
    ax.set_ylabel("Terminal Wealth")
    ax.set_title(
        rf"Fig 8 – Power Utility Equilibrium ($\gamma={gamma_base}$, "
        rf"$\alpha_2={alpha2_base}$, $\beta_1={beta1_base}$)"
    )
    ax.legend()
    fig.tight_layout()
    p8 = os.path.join(RESULTS_DIR, "fig8_power_utility.png")
    fig.savefig(p8, dpi=120)
    plt.close(fig)
    print(f"\nSaved: {p8}")

    # ------------------------------------------------------------------
    # 7. Figure 9a: beta1=0.9, alpha2 in {0.5, 0.9}, gamma=0.7
    # ------------------------------------------------------------------
    alpha2_list = [0.5, 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, a2 in enumerate(alpha2_list):
        p = PowerTwoAgentParams(x1=x0_1, x2=x0_2, gamma=gamma_base,
                                alpha2=a2, beta1=beta1_base)
        ok = check_condition_36(p, nu, tau)
        print(f"Fig 9a: alpha2={a2}, beta1={beta1_base}, cond36={ok}")
        if not ok:
            axes[i].text(0.5, 0.5, "Condition 3.6 not satisfied",
                         ha="center", va="center", transform=axes[i].transAxes)
            continue
        eps = epsilon_gamma(gamma_base, nu, tau)
        X1_a, X2_a = equilibrium_power_two_agent(ZT, p, nu, tau)
        X2_u = unconstrained_power_wealth(ZT, x0_2, gamma_base, eps)
        zt_ = zt_quantile(1.0 - a2, market)
        axes[i].plot(ZT, X1_a, linewidth=2, label=r"$X_1^*$")
        axes[i].plot(ZT, X2_a, linewidth=2, label=r"$X_2^*$")
        axes[i].plot(ZT, X2_u, "--", linewidth=1.5, label=r"$X_2^0$")
        axes[i].axvline(zt_, color="gray", linestyle=":", linewidth=1.2)
        axes[i].set_title(rf"$\alpha_2={a2}$, $\beta_1={beta1_base}$, $\gamma={gamma_base}$")
        axes[i].set_xlabel(r"$Z_T$")
        axes[i].set_ylabel("Terminal Wealth")
        axes[i].legend()
    fig.suptitle(r"Fig 9a – Sensitivity to $\alpha_2$ (power utility, $\gamma=0.7$)")
    fig.tight_layout()
    p9a = os.path.join(RESULTS_DIR, "fig9a_alpha2_sensitivity.png")
    fig.savefig(p9a, dpi=120)
    plt.close(fig)
    print(f"Saved: {p9a}")

    # ------------------------------------------------------------------
    # 8. Figure 9b: alpha2=0.2, beta1 in {0.7, 0.9}, gamma=0.7
    # ------------------------------------------------------------------
    beta1_list = [0.7, 0.9]
    alpha2_9b = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, b1 in enumerate(beta1_list):
        p = PowerTwoAgentParams(x1=x0_1, x2=x0_2, gamma=gamma_base,
                                alpha2=alpha2_9b, beta1=b1)
        ok = check_condition_36(p, nu, tau)
        print(f"Fig 9b: alpha2={alpha2_9b}, beta1={b1}, cond36={ok}")
        if not ok:
            axes[i].text(0.5, 0.5, "Condition 3.6 not satisfied",
                         ha="center", va="center", transform=axes[i].transAxes)
            continue
        eps = epsilon_gamma(gamma_base, nu, tau)
        X1_b, X2_b = equilibrium_power_two_agent(ZT, p, nu, tau)
        X2_u = unconstrained_power_wealth(ZT, x0_2, gamma_base, eps)
        zt_ = zt_quantile(1.0 - alpha2_9b, market)
        axes[i].plot(ZT, X1_b, linewidth=2, label=r"$X_1^*$")
        axes[i].plot(ZT, X2_b, linewidth=2, label=r"$X_2^*$")
        axes[i].plot(ZT, X2_u, "--", linewidth=1.5, label=r"$X_2^0$")
        axes[i].axvline(zt_, color="gray", linestyle=":", linewidth=1.2)
        axes[i].set_title(rf"$\beta_1={b1}$, $\alpha_2={alpha2_9b}$, $\gamma={gamma_base}$")
        axes[i].set_xlabel(r"$Z_T$")
        axes[i].set_ylabel("Terminal Wealth")
        axes[i].legend()
    fig.suptitle(r"Fig 9b – Sensitivity to $\beta_1$ (power utility, $\gamma=0.7$)")
    fig.tight_layout()
    p9b = os.path.join(RESULTS_DIR, "fig9b_beta1_sensitivity.png")
    fig.savefig(p9b, dpi=120)
    plt.close(fig)
    print(f"Saved: {p9b}")

    # ------------------------------------------------------------------
    # 9. Gamma sweep: {0.7, 0.9, 1.1, 1.3} — tail-location flip
    # ------------------------------------------------------------------
    gamma_sweep = [0.7, 0.9, 1.1, 1.3]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for gi, gam in enumerate(gamma_sweep):
        p = PowerTwoAgentParams(x1=x0_1, x2=x0_2, gamma=gam,
                                alpha2=alpha2_base, beta1=beta1_base)
        if 0.0 < gam < 1.0:
            ok = check_condition_36(p, nu, tau)
            tail_label = rf"insured = upper tail $Z_T\geq z_{{{1-alpha2_base}}}$"
        else:
            ok = check_condition_37(p, nu, tau)
            tail_label = rf"insured = lower tail $Z_T\leq z_{{{alpha2_base}}}$"

        print(f"Gamma sweep gamma={gam}: condition_ok={ok}")
        ax = axes[gi]
        if not ok:
            ax.text(0.5, 0.5, f"Condition not satisfied\n(gamma={gam})",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(rf"$\gamma={gam}$")
            continue

        eps_g = epsilon_gamma(gam, nu, tau)
        X1_g, X2_g = equilibrium_power_two_agent(ZT, p, nu, tau)
        X2_ug = unconstrained_power_wealth(ZT, x0_2, gam, eps_g)
        ax.plot(ZT, X1_g, linewidth=2, label=r"$X_1^*$")
        ax.plot(ZT, X2_g, linewidth=2, label=r"$X_2^*$")
        ax.plot(ZT, X2_ug, "--", linewidth=1.5, label=r"$X_2^0$")
        if gam < 1.0:
            zt_v = zt_quantile(1.0 - alpha2_base, market)
        else:
            zt_v = zt_quantile(alpha2_base, market)
        ax.axvline(zt_v, color="gray", linestyle=":", linewidth=1.2)
        ax.set_title(rf"$\gamma={gam}$  ({tail_label})")
        ax.set_xlabel(r"$Z_T$")
        ax.set_ylabel("Terminal Wealth")
        ax.legend(fontsize=8)

    fig.suptitle(r"Fig – Gamma Sweep: Tail-Location Flip at $\gamma=1$")
    fig.tight_layout()
    p_gs = os.path.join(RESULTS_DIR, "fig_gamma_sweep.png")
    fig.savefig(p_gs, dpi=120)
    plt.close(fig)
    print(f"Saved: {p_gs}")

    # ------------------------------------------------------------------
    # 10. Validation: budget and probability constraints (baseline)
    # ------------------------------------------------------------------
    rows = []

    for gam in [gamma_base] + gamma_sweep:
        p = PowerTwoAgentParams(x1=x0_1, x2=x0_2, gamma=gam,
                                alpha2=alpha2_base, beta1=beta1_base)
        if 0.0 < gam < 1.0:
            ok = check_condition_36(p, nu, tau)
        else:
            ok = check_condition_37(p, nu, tau)
        if not ok:
            rows.append({
                "gamma": gam, "alpha2": alpha2_base, "beta1": beta1_base,
                "cond_ok": False, "Budget Error X1": "N/A", "Budget Error X2": "N/A",
                "P(X2>=b1*X1)": "N/A", "Target alpha2": alpha2_base,
            })
            continue

        X1_v, X2_v = equilibrium_power_two_agent(ZT, p, nu, tau)
        r1 = check_budget_grid(ZT, X1_v, x0_1, nu, tau)
        r2 = check_budget_grid(ZT, X2_v, x0_2, nu, tau)
        rp = check_prob_constraint_grid(ZT, X2_v, X1_v, beta1_base, alpha2_base, nu, tau)
        rows.append({
            "gamma": gam, "alpha2": alpha2_base, "beta1": beta1_base,
            "cond_ok": True,
            "Budget Error X1": f"{r1['budget_error']:.2e}",
            "Budget Error X2": f"{r2['budget_error']:.2e}",
            "P(X2>=b1*X1)": f"{rp['prob_value']:.4f}",
            "Target alpha2": alpha2_base,
        })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("VALIDATION TABLE (Power Utility)")
    print("=" * 80)
    print(df.to_string(index=False))

    csv_path = os.path.join(RESULTS_DIR, "exp3_validation.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    print("\nExp 3 complete.")


if __name__ == "__main__":
    run_exp3()
