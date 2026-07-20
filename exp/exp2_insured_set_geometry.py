"""Experiment 2: Insured-Set Geometry and Replicating Strategy Dynamics.

Three insured-set shapes for agent 2's log-utility equilibrium are compared:
  A2_left : left-tail  {Z_T <= z_{0.2}}      (c1 ≈ 0, c2 = z_{0.2})
  A2_int1 : interval   {0.75 <= Z_T <= c2}   (c1 = 0.75)
  A2_int2 : interval   {1.20 <= Z_T <= c2}   (c1 = 1.20)

Replicating wealth and trading strategies are evaluated on simulated paths.
Time grid avoids the terminal singularity: t in [0, T - 1e-4].
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from src.market import MarketParams, zt_lognormal_params, zt_quantile, zt_grid
from src.log_two_agent import TwoAgentLogParams, equilibrium_log_two_agent, piecewise_coeff_on_Ac
from src.insured_sets import compute_c2_from_c1, make_A2_mask, validate_A2_probability
from src.replication_log import compute_constrained_wealth_and_strategy, compute_benchmark_strategy
from src.simulation import simulate_paths, get_path

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# Tiny lower bound used instead of 0 in replication formulas to avoid the
# f(0)=+inf convention singularity while still representing the left tail.
_C1_NEAR_ZERO = 1e-10


def _ensure_results():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _build_insured_sets(nu: float, tau: float, alpha2: float) -> list[dict]:
    """Return list of dicts with keys c1, c2, label for each insured-set shape."""
    c2_left = compute_c2_from_c1(0.0, alpha2, nu, tau)
    c1_int1, c2_int1 = 0.75, compute_c2_from_c1(0.75, alpha2, nu, tau)
    c1_int2, c2_int2 = 1.20, compute_c2_from_c1(1.20, alpha2, nu, tau)
    return [
        {"c1": 0.0,       "c2": c2_left,  "label": r"$A_2^{\rm left}$"},
        {"c1": c1_int1,   "c2": c2_int1,  "label": r"$A_2^{\rm int1}$ ($c_1=0.75$)"},
        {"c1": c1_int2,   "c2": c2_int2,  "label": r"$A_2^{\rm int2}$ ($c_1=1.20$)"},
    ]


def run_exp2():
    _ensure_results()

    # ------------------------------------------------------------------
    # 1. Market and agent parameters
    # ------------------------------------------------------------------
    market = MarketParams(T=4.0, r=0.0, mu=0.03, sigma=0.2, theta=0.15)
    nu, tau = zt_lognormal_params(market)
    ZT_grid = zt_grid(market, n=2000)

    x0_1, x0_2 = 3.0, 2.0
    alpha2, beta1 = 0.2, 0.9

    # a = complement coefficient, b = insured coefficient
    log_params = TwoAgentLogParams(x1=x0_1, x2=x0_2, alpha2=alpha2, beta1=beta1)
    a = piecewise_coeff_on_Ac(log_params)    # (2 - 0.2*0.9*3)/(1-0.2) = 1.825
    b = beta1 * x0_1                          # 0.9 * 3 = 2.7
    print(f"a (complement coeff) = {a:.4f},  b (insured coeff) = {b:.4f}")
    assert abs(a - 1.825) < 1e-12 and abs(b - 2.7) < 1e-12

    insured_sets = _build_insured_sets(nu, tau, alpha2)

    for s in insured_sets:
        ok = validate_A2_probability(s["c1"], s["c2"], nu, tau, alpha2)
        print(f"  {s['label']:35s}  c1={s['c1']:.3f}  c2={s['c2']:.4f}  "
              f"prob_ok={ok}")

    # ------------------------------------------------------------------
    # 2. Figure 3: terminal-wealth profiles X2*(ZT) for each insured set
    # ------------------------------------------------------------------
    X1_unc = x0_1 / ZT_grid   # unconstrained X1
    X2_unc = x0_2 / ZT_grid   # unconstrained X2 benchmark

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["C0", "C1", "C2"]
    for s, col in zip(insured_sets, colors):
        mask = make_A2_mask(ZT_grid, s["c1"], s["c2"])
        _, X2_t = equilibrium_log_two_agent(ZT_grid, log_params, mask)
        ax.plot(ZT_grid, X2_t, color=col, linewidth=2, label=s["label"])

    ax.plot(ZT_grid, X2_unc, "k--", linewidth=1.5, label=r"$X_2^0 = 2/Z_T$")
    ax.set_xlabel(r"$Z_T$")
    ax.set_ylabel(r"$X_2^*(Z_T)$")
    ax.set_title("Fig 3 – Insured-Set Geometry: terminal wealth profiles")
    ax.legend()
    ax.set_xlim(ZT_grid[0], ZT_grid[-1])
    fig.tight_layout()
    p3 = os.path.join(RESULTS_DIR, "fig3_insured_set_geometry.png")
    fig.savefig(p3, dpi=120)
    plt.close(fig)
    print(f"\nSaved: {p3}")

    # ------------------------------------------------------------------
    # 3. Simulate Brownian / pricing-kernel paths
    # ------------------------------------------------------------------
    T = market.T
    t_grid_full, _, Z_paths = simulate_paths(
        T=T, n_steps=1000, n_paths=5, theta=market.theta, seed=42
    )
    # Clip time grid to avoid singularity at T
    t_safe = t_grid_full[t_grid_full <= T - 1e-4]

    print(f"\nSimulated {Z_paths.shape[0]} paths,  {len(t_safe)} safe time points")

    # ------------------------------------------------------------------
    # 4. Compute replicating wealth and strategy along each path
    #    Uses c1 = _C1_NEAR_ZERO for A2_left to avoid f(0)=+inf singularity.
    # ------------------------------------------------------------------
    n_paths = Z_paths.shape[0]
    n_t = len(t_safe)

    # Storage: wealth_paths[set_idx, path_idx, time_idx]
    wealth_paths = np.zeros((3, n_paths, n_t))
    strategy_paths = np.zeros((3, n_paths, n_t))

    for si, s in enumerate(insured_sets):
        c1_rep = _C1_NEAR_ZERO if s["c1"] == 0.0 else s["c1"]
        c2_rep = s["c2"]
        for pi in range(n_paths):
            Zt_path = get_path(Z_paths, pi)[:n_t]
            for ti, t in enumerate(t_safe):
                Zt = Zt_path[ti]
                X2_t, pi2_t = compute_constrained_wealth_and_strategy(
                    t, np.array([Zt]), c1_rep, c2_rep, a, b,
                    market.theta, T
                )
                wealth_paths[si, pi, ti] = float(X2_t[0])
                strategy_paths[si, pi, ti] = float(pi2_t[0])

    # Benchmark strategy (unconstrained X2^0 = x0_2 / Z_t)
    bench_paths = np.zeros((n_paths, n_t))
    for pi in range(n_paths):
        Zt_path = get_path(Z_paths, pi)[:n_t]
        bench_paths[pi] = compute_benchmark_strategy(Zt_path, x0_2)

    # ------------------------------------------------------------------
    # 5. Validate t=0 initial wealth and near-T terminal replication
    # ------------------------------------------------------------------
    print("\nReplication checks (path 0):")
    print(f"  t=0 Z_t = {get_path(Z_paths, 0)[0]:.4f}  (should be 1)")
    for si, s in enumerate(insured_sets):
        w0 = wealth_paths[si, 0, 0]
        print(f"  {s['label']:35s}  X2(t=0) = {w0:.6f}  (target x0_2 = {x0_2})")
        assert abs(w0 - x0_2) < 1e-4, f"X2(0) mismatch for {s['label']}: {w0}"

    print(f"\nTerminal replication (t={t_safe[-1]:.4f}, path 0):")
    ZT_path0 = get_path(Z_paths, 0)[len(t_safe) - 1]
    for si, s in enumerate(insured_sets):
        c1_rep = _C1_NEAR_ZERO if s["c1"] == 0.0 else s["c1"]
        mask_val = (s["c1"] <= ZT_path0 <= s["c2"])
        X2_expected = b / ZT_path0 if mask_val else a / ZT_path0
        X2_replic = wealth_paths[si, 0, -1]
        err = abs(X2_replic - X2_expected)
        print(f"  {s['label']:35s}  X2^*(T-eps)={X2_replic:.4f}  "
              f"expected={X2_expected:.4f}  err={err:.4e}")

    # ------------------------------------------------------------------
    # 6. Figure 4: wealth processes for path 0, all 3 insured sets
    # ------------------------------------------------------------------
    pi_idx = 0
    fig, ax = plt.subplots(figsize=(9, 5))
    for si, s in enumerate(insured_sets):
        ax.plot(t_safe, wealth_paths[si, pi_idx], color=colors[si],
                linewidth=2, label=s["label"])
    ax.plot(t_safe, bench_paths[pi_idx], "k--", linewidth=1.5,
            label=r"$X_2^0(t) = x_0/Z_t$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$X_2^*(t)$")
    ax.set_title("Fig 4 – Replicating Wealth Process (path 0)")
    ax.legend()
    fig.tight_layout()
    p4 = os.path.join(RESULTS_DIR, "fig4_wealth_path.png")
    fig.savefig(p4, dpi=120)
    plt.close(fig)
    print(f"\nSaved: {p4}")

    # ------------------------------------------------------------------
    # 7. Figure 5: trading strategies for path 0, all 3 insured sets + benchmark
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for si, s in enumerate(insured_sets):
        ax.plot(t_safe, strategy_paths[si, pi_idx], color=colors[si],
                linewidth=2, label=s["label"])
    ax.plot(t_safe, bench_paths[pi_idx], "k--", linewidth=1.5,
            label=r"$\pi_2^0 = 0.75\,x_0/Z_t$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\pi_2^*(t)$  (dollar amount in risky asset)")
    ax.set_title("Fig 5 – Replicating Strategy (path 0)")
    ax.legend()
    fig.tight_layout()
    p5 = os.path.join(RESULTS_DIR, "fig5_strategy_path.png")
    fig.savefig(p5, dpi=120)
    plt.close(fig)
    print(f"Saved: {p5}")

    # ------------------------------------------------------------------
    # 8. Figure 6: 5 paths of strategy for A2_left
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for pi in range(n_paths):
        ax.plot(t_safe, strategy_paths[0, pi], linewidth=1.5, alpha=0.8,
                label=f"path {pi}")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\pi_2^*(t)$  (dollar amount in risky asset)")
    ax.set_title(r"Fig 6 – Constrained Strategy: $A_2^{\rm left}$, 5 paths")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p6 = os.path.join(RESULTS_DIR, "fig6_strategy_5paths.png")
    fig.savefig(p6, dpi=120)
    plt.close(fig)
    print(f"Saved: {p6}")

    # ------------------------------------------------------------------
    # 9. Summary table of replication errors
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("REPLICATION ERROR SUMMARY (path 0, near-terminal t)")
    print("=" * 60)
    ZT_values = get_path(Z_paths, 0)
    for si, s in enumerate(insured_sets):
        c1_rep = _C1_NEAR_ZERO if s["c1"] == 0.0 else s["c1"]
        ZT_near = ZT_values[n_t - 1]
        mask_v = (s["c1"] <= ZT_near <= s["c2"])
        expected = b / ZT_near if mask_v else a / ZT_near
        err = abs(wealth_paths[si, 0, -1] - expected)
        print(f"  {s['label']:35s}  err = {err:.4e}")

    print("\nExp 2 complete.")


if __name__ == "__main__":
    run_exp2()
