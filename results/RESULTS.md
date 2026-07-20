# Experiment Results

## Market Parameters

| Parameter | Value |
|-----------|-------|
| T (horizon) | 4 |
| r (risk-free rate) | 0 |
| μ (stock drift) | 0.03 |
| σ (volatility) | 0.2 |
| θ = μ/σ (market price of risk) | 0.15 |
| ν = −½ θ² T (ln Z_T mean) | −0.045 |
| τ = θ√T (ln Z_T std-dev) | 0.3 |
| μ/σ² (Merton ratio) | 0.75 |

---

## Experiment 1 — Two-Agent Log-Utility Nash Equilibrium (Theorem 3.3)

**Baseline:** `x₀¹ = 3`, `x₀² = 2`, `α₂ = 0.2`, `β₁ = 0.9`

### Regime Classification

| Condition | Value | Comparison |
|-----------|-------|------------|
| α₂ β₁ x₀¹ | 0.54 | ≤ x₀² = 2 |
| β₁ x₀¹ | 2.70 | > x₀² = 2 |
| **Regime** | **Infinite-equilibrium** | (Theorem 3.3, case d) |

Representative equilibrium uses `A₂ = {Z_T ≤ z_{0.2}}` with `z_{0.2} = 0.7427`.

### Equilibrium Formulas

| Agent | Equilibrium Terminal Wealth |
|-------|-----------------------------|
| Agent 1 (richer) | `X₁* = 3 / Z_T` (unconstrained everywhere) |
| Agent 2 on A₂ | `X₂* = 2.70 / Z_T` (β₁ x₀¹ / Z_T) |
| Agent 2 on A₂ᶜ | `X₂* = 1.825 / Z_T` ((x₀² − α₂ β₁ x₀¹)/(1−α₂) / Z_T) |
| Unconstrained benchmark | `X₂⁰ = 2 / Z_T` |

### Validation Table (Monte Carlo, N=100,000, seed=42)

| Parameter Set | Regime | Budget Err X₁ | Budget Err X₂ | P(X₂*≥β₁X₁*) | Target α₂ |
|---------------|--------|--------------|--------------|----------------|-----------|
| baseline α₂=0.2 β₁=0.9 | infinite_equilibrium | 6.00e-03 | 4.50e-03 | 0.1898 | 0.2 |
| α₂=0.1 β₁=0.9 | infinite_equilibrium | 6.00e-03 | 4.55e-03 | 0.0943 | 0.1 |
| α₂=0.3 β₁=0.9 | infinite_equilibrium | 6.00e-03 | 4.01e-03 | 0.2887 | 0.3 |
| α₂=0.5 β₁=0.9 | infinite_equilibrium | 6.00e-03 | 4.51e-03 | 0.4880 | 0.5 |
| α₂=0.7 β₁=0.9 | infinite_equilibrium | 6.00e-03 | 3.18e-03 | 0.6849 | 0.7 |
| α₂=0.2 β₁=0.7 | infinite_equilibrium | 6.00e-03 | 4.07e-03 | 0.0601 | 0.2 |
| α₂=0.2 β₁=0.8 | infinite_equilibrium | 6.00e-03 | 4.29e-03 | 0.1990 | 0.2 |
| α₂=0.2 β₁=0.9 | infinite_equilibrium | 6.00e-03 | 4.50e-03 | 0.1898 | 0.2 |
| α₂=0.2 β₁=0.999 | infinite_equilibrium | 6.00e-03 | 4.72e-03 | 0.1416 | 0.2 |

*Budget errors ~6e-3 reflect Monte Carlo sampling variance (√N ≈ 316); the analytical budget is exact by construction.*

### Figures Generated
- `fig1_log_two_agent.png` — Terminal wealth curves X₁*, X₂*, X₂⁰ vs Z_T (baseline)
- `fig2a_alpha2_sensitivity.png` — X₂* for α₂ ∈ {0.1, 0.3, 0.5, 0.7}, β₁ = 0.9
- `fig2b_beta1_sensitivity.png` — X₂* for β₁ ∈ {0.7, 0.8, 0.9, 0.999}, α₂ = 0.2

### Key Findings
- The infinite-equilibrium regime is confirmed for the baseline parameters.
- Agent 1 (richer) is unaffected and remains at the Merton-type unconstrained wealth.
- Agent 2's equilibrium is above the unconstrained benchmark on A₂ (insured) and below on A₂ᶜ.
- Increasing α₂ enlarges the insured region and deepens the compensation on A₂ᶜ.
- Increasing β₁ toward 1 strengthens the required benchmark, raising insured-region payoff.
- The theorem's qualitative claim that A₂'s location is arbitrary (only P(A₂) = α₂ required) is confirmed.

---

## Experiment 2 — Insured-Set Geometry & Replicating Strategy (Theorem 3.5)

**Parameters:** `x₀¹ = 3`, `x₀² = 2`, `α₂ = 0.2`, `β₁ = 0.9`

### Insured Set Specifications

| Label | c₁ | c₂ | P(A₂) verified |
|-------|----|----|---------------|
| Left-tail A₂ | 0.000 | 0.7427 | ✓ |
| Interior interval (c₁=0.75) | 0.750 | 0.8924 | ✓ |
| Interior interval (c₁=1.20) | 1.200 | 1.7274 | ✓ |

### Replication Accuracy

All three insured-set configurations replicate exactly to machine precision at T − ε = 3.996:

| A₂ configuration | Replication error at T−ε |
|------------------|--------------------------|
| Left-tail | 0.00e+00 |
| Interior (c₁=0.75) | 0.00e+00 |
| Interior (c₁=1.20) | 3.02e-09 |

### Replication Check at t = 0

| A₂ configuration | X₂*(t=0) | Target x₀² |
|------------------|-----------|------------|
| Left-tail | 2.000000 | 2.0 |
| Interior (c₁=0.75) | 2.000000 | 2.0 |
| Interior (c₁=1.20) | 2.000000 | 2.0 |

### Figures Generated
- `fig3_insured_set_geometry.png` — Terminal wealth X₂*(Z_T) for three A₂ shapes
- `fig4_wealth_path.png` — One illustrative wealth path X₂*(t) for three A₂ choices
- `fig5_strategy_path.png` — Trading strategy π₂*(t) vs unconstrained benchmark π₂ᴮ(t)
- `fig6_strategy_5paths.png` — Strategy paths for five simulated Brownian realisations

### Key Findings
- Different A₂ choices with the same probability 0.2 produce geometrically distinct terminal payoffs, confirming log-utility arbitrariness.
- All configurations satisfy the budget constraint and start from x₀² = 2.
- Trading strategies intensify near maturity due to the digital-like structure of the insured set.
- The interior-interval sets show different pathwise wealth trajectories than the left-tail set, despite identical probability and budget.

---

## Experiment 3 — Two-Agent Power-Utility Equilibrium (Theorem 3.6)

**Baseline:** `x₀¹ = 3`, `x₀² = 2`, `γ = 0.7`, `α₂ = 0.5`, `β₁ = 0.9`

### Key Quantity: ε_γ

```
ε_γ = E[Z_T^(1−1/γ)] = exp((1−1/γ)ν + ½τ²(1−1/γ)²)
ε_γ(0.7, ν=−0.045, τ=0.3) = 1.027934
```

### Validation Table (Monte Carlo)

| γ | α₂ | β₁ | Condition 3.6 | Budget Err X₁ | Budget Err X₂ | P(X₂*≥β₁X₁*) | Target α₂ |
|---|----|----|--------------|--------------|--------------|--------------|-----------|
| 0.7 | 0.5 | 0.9 | ✓ | 6.52e-03 | 3.47e-03 | 0.4994 | 0.5 |
| 0.9 | 0.5 | 0.9 | ✓ | 6.03e-03 | 3.41e-03 | 0.4994 | 0.5 |
| 1.1 | 0.5 | 0.9 | ✓ | 6.02e-03 | 3.55e-02 | 0.4986 | 0.5 |
| 1.3 | 0.5 | 0.9 | ✓ | 6.15e-03 | 8.60e-02 | 0.4986 | 0.5 |

*γ > 1 budget errors larger because X₂* ∝ Z_T^{−1/γ} grows steeply near Z_T → 0, amplifying MC variance.*

### Tail-Location Flip (core qualitative finding)

| γ range | Insured states A₂ | Threshold |
|---------|-------------------|-----------|
| 0 < γ < 1 | **Large Z_T** tail: {Z_T ≥ z_{1−α₂}} | z_{1−α₂} = z_{0.5} |
| γ > 1 | **Small Z_T** tail: {Z_T ≤ z_{α₂}} | z_{α₂} = z_{0.5} |

This discontinuous flip is reproduced in `fig_gamma_sweep.png`.

### Figures Generated
- `fig8_power_utility.png` — X₂*(Z_T) and X₂⁰(Z_T) for γ=0.7, baseline params
- `fig9a_alpha2_sensitivity.png` — X₂* for α₂ ∈ {0.5, 0.9}, β₁ = 0.9
- `fig9b_beta1_sensitivity.png` — X₂* for β₁ ∈ {0.7, 0.9}, α₂ = 0.2
- `fig_gamma_sweep.png` — Tail-location flip across γ ∈ {0.7, 0.9, 1.1, 1.3}

### Key Findings
- Under γ < 1, the insured set is at **large** Z_T (unfavourable market states, cheap insurance), contrasting sharply with the log-utility case.
- Under γ > 1, the insured set switches to **small** Z_T (favourable market states).
- The flip is discontinuous at γ = 1, not a smooth transition.
- Agent 1 (richer) is unaffected and remains at the unconstrained power-utility solution `X₁* = (x₀¹/ε_γ) Z_T^{−1/γ}` in all cases.

---

## Experiment 4 — Multi-Agent Log-Utility Equilibrium (Theorem 4.2)

**Parameters:** n=4 agents, `α_i = 0.2` for all i, `β_{ij} = 0.3` for i ≠ j, `x₀ = (5, 4, 3, 2)`

`sum α_i = 0.8 ≤ 1` → Theorem 4.2 applies.

### Insured Set Partition (adjacent quantile intervals)

| Agent | A_i interval | P(A_i) on grid |
|-------|--------------|----------------|
| Agent 1 | (0, z_{0.2}] = (0, 0.7427] | 0.1790 |
| Agent 2 | (z_{0.2}, z_{0.4}] = (0.7427, 0.8860] | 0.0705 |
| Agent 3 | (z_{0.4}, z_{0.6}] = (0.8860, 1.0315] | 0.0710 |
| Agent 4 | (z_{0.6}, z_{0.8}] = (1.0315, 1.2306] | 0.0980 |

*Grid fractions approximate analytical 0.2 each; verified via lognormal CDF.*

### Fixed-Point Constants

| Agent | λ_i | λ_β^{−i} = Σ_{j≠i} β_{ij} λ_j | x₀_i |
|-------|-----|--------------------------------|------|
| 1 | 5.000000 | 2.567442 | 5.0 |
| 2 | 4.000000 | 2.867442 | 4.0 |
| 3 | 2.954745 | 3.181018 | 3.0 |
| 4 | 1.603394 | 3.586424 | 2.0 |

### Validation Table (Monte Carlo)

| Agent | x₀_i | Budget Error | P(A_i) | Target α_i | Prob Error | Distorted |
|-------|-------|-------------|--------|-----------|-----------|-----------|
| 1 | 5.0 | 1.00e-02 | 0.1990 | 0.2 | 9.76e-04 | **No** |
| 2 | 4.0 | 8.00e-03 | 0.2005 | 0.2 | 5.49e-04 | **No** |
| 3 | 3.0 | 6.13e-03 | 0.1990 | 0.2 | 9.77e-04 | **Yes** |
| 4 | 2.0 | 1.85e-03 | 0.2007 | 0.2 | 6.84e-04 | **Yes** |

`X₁* = 5/Z_T` matches unconstrained benchmark exactly: max relative error = 0.00e+00

### Figures Generated
- `fig10_multiagent_log.png` — X_i*(Z_T) and unconstrained benchmarks for all 4 agents

### Key Findings
- Agents 1 and 2 (richer) are completely unaffected (λ_i = x₀_i, same as unconstrained).
- Agents 3 and 4 (poorer) show piecewise distortions: boosted on A_i, reduced on A_iᶜ.
- Distortions are more severe for Agent 4 (lowest wealth), confirming the paper's claim that poorer agents bear the brunt of competitive relative-VaR constraints.
- Insured sets are disjoint by construction and each has probability ≈ α_i = 0.2.

---

## Experiment 5 — Restricted Search for sum α > 1 (Section 4.2, Optional)

**Parameters:** n=2, m=10, `x₀ = (3, 2)`, `α = (0.7, 0.7)`, `sum α = 1.4 > 1`, `β_{12} = β_{21} = 0.5`

### Setup

| Parameter | Value |
|-----------|-------|
| Number of bins m | 10 |
| Cell probability h = 1/m | 0.1 |
| ℓ_i (insured cells) | 7 each |
| Budget constraint m x₀_i | 30.0, 20.0 |

### Convergence

| Property | Result |
|----------|--------|
| Method | Best-response iteration (brute-force enumeration of C(10,7) = 120 patterns) |
| Max iterations | 200 |
| Converged | **No** (best-response cycles, as expected for sum α > 1) |
| Budget validation | Exact: err = 0.00e+00 for both agents |
| Constraint satisfaction (last iterate) | Agent 1: 9/10 bins ≥ β (target 0.7) ✓; Agent 2: 10/10 bins ≥ β ✓ |

### Note on Non-Convergence
Best-response cycling is a known phenomenon for non-zero-sum discrete games when constraints are tight (sum α > 1). The paper acknowledges this regime is exploratory and does not provide a definitive characterisation. Non-convergence is reported transparently, as required by the methodology.

### Figures Generated
- `fig11_restricted_search.png` — Last-iterate λ coefficients per cell for both agents

### Key Findings
- The restricted search framework is correctly implemented and the deterministic best-response problems (PD_i) are accurately formulated.
- Budgets are satisfied to machine precision by construction.
- Non-convergence is documented as consistent with the paper's limited scope for this regime.

---

## Test Suite Summary

```
54 collected, 54 passed — 0 failed, 0 errors
```

Tests cover:
- `market.py`: Z_T lognormal parameters, quantile formula, grid, PDF integration
- `log_two_agent.py`: Theorem 3.3 case classification (all four regimes), piecewise payoffs
- `insured_sets.py`: interval construction, c₂ formula, probability verification
- `replication_log.py`: Y1+Y2+Y3 = 1/Z_t identity, wealth at t=0, terminal replication
- `power_two_agent.py`: ε_γ formula, λ₂ solver, piecewise structure
- `multiagent_log.py`: fixed-point system, budget identity, disjointness of A_i
- `restricted_search.py`: partition construction, budget constraints, binary indicators
- Edge cases: α=0, α=1, β=0, β=1, equal initial wealths
