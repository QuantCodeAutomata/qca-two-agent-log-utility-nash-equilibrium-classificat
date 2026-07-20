"""Experiment 1: Two-Agent Log-Utility Nash Equilibrium Classification.

Baseline parameters: T=4, r=0, mu=0.03, sigma=0.2, theta=0.15,
x0_1=3, x0_2=2, alpha2=0.2, beta1=0.9.

Regime: infinite_equilibrium (alpha2*beta1*x0_1 <= x0_2 < beta1*x0_1)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.market import MarketParams, zt_lognormal_params, zt_quantile, zt_grid, simulate_zt
from src.log_two_agent import (
    TwoAgentLogParams,
    classify_log_two_agent,
    equilibrium_log_two_agent,
    unconstrained_wealth,
    piecewise_coeff_on_Ac,
)
from src.insured_sets import compute_c2_from_c1, make_A2_mask, validate_A2_probability
from src.validation import check_budget_grid, check_prob_constraint_grid

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _ensure_results():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp1():
    _ensure_results()

    # ------------------------------------------------------------------
    # 1. Market parameters
    # ------------------------------------------------------------------
    market = MarketParams(T=4.0, r=0.0, mu=0.03, sigma=0.2, theta=0.15)
    nu, tau = zt_lognormal_params(market)
    print(f"Market: nu={nu:.4f}, tau={tau:.4f}")
    assert abs(nu - (-0.045)) < 1e-12, f"nu mismatch: {nu}"
    assert abs(tau - 0.3) < 1e-12, f"tau mismatch: {tau}"

    ZT = zt_grid(market, n=2000)

    # ------------------------------------------------------------------
    # 2. Baseline agent parameters and regime classification
    # ------------------------------------------------------------------
    x0_1, x0_2, alpha2, beta1 = 3.0, 2.0, 0.2, 0.9
    log_params = TwoAgentLogParams(x1=x0_1, x2=x0_2, alpha2=alpha2, beta1=beta1)
    regime = classify_log_two_agent(log_params)

    print(f"\nRegime: {regime}")
    assert regime == "infinite_equilibrium", f"Expected infinite_equilibrium, got {regime}"

    # ------------------------------------------------------------------
    # 3. Verify threshold inequalities (step 6 in spec)
    # ------------------------------------------------------------------
    lower = alpha2 * beta1 * x0_1   # 0.2 * 0.9 * 3 = 0.54
    upper = beta1 * x0_1             # 0.9 * 3 = 2.7
    print(f"\nalpha2*beta1*x0_1 = {lower:.4f},  x0_2 = {x0_2},  beta1*x0_1 = {upper:.4f}")
    assert abs(lower - 0.54) < 1e-12, f"lower mismatch: {lower}"
    assert abs(upper - 2.7) < 1e-12, f"upper mismatch: {upper}"
    assert lower <= x0_2 < upper, "Regime check failed"

    # ------------------------------------------------------------------
    # 4. Build A2 mask: left-tail {Z_T <= z_{0.2}}
    # ------------------------------------------------------------------
    c2_base = zt_quantile(alpha2, market)
    A2_mask = make_A2_mask(ZT, 0.0, c2_base)
    print(f"\nA2 left-tail boundary c2 = {c2_base:.6f}")
    prob_ok = validate_A2_probability(0.0, c2_base, nu, tau, alpha2)
    assert prob_ok, "A2 probability validation failed"

    # ------------------------------------------------------------------
    # 5. Compute equilibrium terminal wealths
    # ------------------------------------------------------------------
    X1_star, X2_star = equilibrium_log_two_agent(ZT, log_params, A2_mask)
    X2_unc = unconstrained_wealth(ZT, x0_2)

    # ------------------------------------------------------------------
    # 6. Coefficient on A2^c and verify it equals 1.825
    # ------------------------------------------------------------------
    coeff_Ac = piecewise_coeff_on_Ac(log_params)
    expected_coeff = (x0_2 - alpha2 * beta1 * x0_1) / (1.0 - alpha2)
    print(f"\nCoeff on A2^c = ({x0_2} - {alpha2}*{beta1}*{x0_1}) / (1-{alpha2})")
    print(f"             = ({x0_2} - {alpha2*beta1*x0_1:.4f}) / {1-alpha2:.4f}")
    print(f"             = {x0_2 - alpha2*beta1*x0_1:.4f} / {1-alpha2:.4f}")
    print(f"             = {expected_coeff:.4f}")
    assert abs(coeff_Ac - 1.825) < 1e-12, f"Coeff mismatch: {coeff_Ac}"

    # ------------------------------------------------------------------
    # 7. Figure 1: equilibrium terminal wealth profiles
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ZT, X1_star, label=r"$X_1^*(Z_T) = 3/Z_T$", linewidth=2)
    ax.plot(ZT, X2_star, label=r"$X_2^*(Z_T)$ constrained", linewidth=2)
    ax.plot(ZT, X2_unc, label=r"$X_2^0(Z_T) = 2/Z_T$ unconstrained",
            linestyle="--", linewidth=1.5)
    ax.axvline(c2_base, color="gray", linestyle=":", linewidth=1.2,
               label=rf"$z_{{0.2}} = {c2_base:.3f}$")
    ax.set_xlabel(r"$Z_T$")
    ax.set_ylabel("Terminal Wealth")
    ax.set_title("Fig 1 – Log Two-Agent Equilibrium Terminal Wealth")
    ax.legend()
    ax.set_xlim(ZT[0], ZT[-1])
    ax.set_ylim(0, max(X1_star.max(), X2_star.max()) * 1.05)
    fig.tight_layout()
    path1 = os.path.join(RESULTS_DIR, "fig1_log_two_agent.png")
    fig.savefig(path1, dpi=120)
    plt.close(fig)
    print(f"\nSaved: {path1}")

    # ------------------------------------------------------------------
    # 8. Figure 2a: vary alpha2 with beta1=0.9
    # ------------------------------------------------------------------
    alpha2_vals = [0.1, 0.3, 0.5, 0.7]
    fig, ax = plt.subplots(figsize=(8, 5))
    for a2 in alpha2_vals:
        p = TwoAgentLogParams(x1=x0_1, x2=x0_2, alpha2=a2, beta1=beta1)
        c2_a = compute_c2_from_c1(0.0, a2, nu, tau)
        mask_a = make_A2_mask(ZT, 0.0, c2_a)
        _, X2_a = equilibrium_log_two_agent(ZT, p, mask_a)
        ax.plot(ZT, X2_a, label=rf"$\alpha_2={a2}$", linewidth=1.8)
    ax.plot(ZT, X2_unc, label=r"unconstrained $2/Z_T$", linestyle="--",
            color="k", linewidth=1.2)
    ax.set_xlabel(r"$Z_T$")
    ax.set_ylabel("$X_2^*(Z_T)$")
    ax.set_title(r"Fig 2a – $X_2^*$ vs $Z_T$: varying $\alpha_2$, $\beta_1=0.9$")
    ax.legend()
    ax.set_xlim(ZT[0], ZT[-1])
    fig.tight_layout()
    path2a = os.path.join(RESULTS_DIR, "fig2a_alpha2_sensitivity.png")
    fig.savefig(path2a, dpi=120)
    plt.close(fig)
    print(f"Saved: {path2a}")

    # ------------------------------------------------------------------
    # 9. Figure 2b: vary beta1 with alpha2=0.2
    # ------------------------------------------------------------------
    beta1_vals = [0.7, 0.8, 0.9, 0.999]
    c2_base_b = compute_c2_from_c1(0.0, alpha2, nu, tau)
    fig, ax = plt.subplots(figsize=(8, 5))
    for b1 in beta1_vals:
        p = TwoAgentLogParams(x1=x0_1, x2=x0_2, alpha2=alpha2, beta1=b1)
        mask_b = make_A2_mask(ZT, 0.0, c2_base_b)
        _, X2_b = equilibrium_log_two_agent(ZT, p, mask_b)
        ax.plot(ZT, X2_b, label=rf"$\beta_1={b1}$", linewidth=1.8)
    ax.plot(ZT, X2_unc, label=r"unconstrained $2/Z_T$", linestyle="--",
            color="k", linewidth=1.2)
    ax.set_xlabel(r"$Z_T$")
    ax.set_ylabel("$X_2^*(Z_T)$")
    ax.set_title(r"Fig 2b – $X_2^*$ vs $Z_T$: varying $\beta_1$, $\alpha_2=0.2$")
    ax.legend()
    ax.set_xlim(ZT[0], ZT[-1])
    fig.tight_layout()
    path2b = os.path.join(RESULTS_DIR, "fig2b_beta1_sensitivity.png")
    fig.savefig(path2b, dpi=120)
    plt.close(fig)
    print(f"Saved: {path2b}")

    # ------------------------------------------------------------------
    # 10. Validation: budget and probability constraints
    # ------------------------------------------------------------------
    rows = []

    # Baseline
    res_b1 = check_budget_grid(ZT, X1_star, x0_1, nu, tau)
    res_b2 = check_budget_grid(ZT, X2_star, x0_2, nu, tau)
    res_p = check_prob_constraint_grid(ZT, X2_star, X1_star, beta1, alpha2, nu, tau)
    rows.append({
        "Parameter Set": f"baseline a2={alpha2} b1={beta1}",
        "Regime": regime,
        "Budget Error X1": f"{res_b1['budget_error']:.2e}",
        "Budget Error X2": f"{res_b2['budget_error']:.2e}",
        "P(X2>=beta1*X1)": f"{res_p['prob_value']:.4f}",
        "Target alpha2": alpha2,
    })

    # Sensitivity: vary alpha2
    for a2 in alpha2_vals:
        p = TwoAgentLogParams(x1=x0_1, x2=x0_2, alpha2=a2, beta1=beta1)
        c2_a = compute_c2_from_c1(0.0, a2, nu, tau)
        mask_a = make_A2_mask(ZT, 0.0, c2_a)
        X1_a, X2_a = equilibrium_log_two_agent(ZT, p, mask_a)
        r1 = check_budget_grid(ZT, X1_a, x0_1, nu, tau)
        r2 = check_budget_grid(ZT, X2_a, x0_2, nu, tau)
        rp = check_prob_constraint_grid(ZT, X2_a, X1_a, beta1, a2, nu, tau)
        rows.append({
            "Parameter Set": f"a2={a2} b1={beta1}",
            "Regime": classify_log_two_agent(p),
            "Budget Error X1": f"{r1['budget_error']:.2e}",
            "Budget Error X2": f"{r2['budget_error']:.2e}",
            "P(X2>=beta1*X1)": f"{rp['prob_value']:.4f}",
            "Target alpha2": a2,
        })

    # Sensitivity: vary beta1
    for b1 in beta1_vals:
        p = TwoAgentLogParams(x1=x0_1, x2=x0_2, alpha2=alpha2, beta1=b1)
        mask_b = make_A2_mask(ZT, 0.0, c2_base_b)
        X1_b, X2_b = equilibrium_log_two_agent(ZT, p, mask_b)
        r1 = check_budget_grid(ZT, X1_b, x0_1, nu, tau)
        r2 = check_budget_grid(ZT, X2_b, x0_2, nu, tau)
        rp = check_prob_constraint_grid(ZT, X2_b, X1_b, b1, alpha2, nu, tau)
        rows.append({
            "Parameter Set": f"a2={alpha2} b1={b1}",
            "Regime": classify_log_two_agent(p),
            "Budget Error X1": f"{r1['budget_error']:.2e}",
            "Budget Error X2": f"{r2['budget_error']:.2e}",
            "P(X2>=beta1*X1)": f"{rp['prob_value']:.4f}",
            "Target alpha2": alpha2,
        })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("VALIDATION TABLE")
    print("=" * 80)
    print(df.to_string(index=False))

    csv_path = os.path.join(RESULTS_DIR, "exp1_validation.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    print("\nExp 1 complete.")


if __name__ == "__main__":
    run_exp1()
