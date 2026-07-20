# Nash Equilibrium Project – Agent Memory

## Project Layout
```
src/          Python source modules (market model, equilibria, utilities)
exp/          Experiment scripts
tests/        Test suite
data/         Input data
results/      Output artefacts
```

## Source Modules (`src/`)

| File | Purpose |
|------|---------|
| `market.py` | Black-Scholes model; `MarketParams` dataclass (r=0,mu=0.03,sigma=0.2,theta=0.15,T=4); Z_T lognormal helpers |
| `log_two_agent.py` | Two-agent log-utility Nash eq. (Theorem 3.3); `TwoAgentLogParams`; four cases |
| `insured_sets.py` | Insured set geometry; c2 from c1+alpha; boolean masks |
| `replication_log.py` | Replicating wealth/strategy (Theorem 3.5); Y1/Y2/Y3, varphi1/varphi2/varphi3 |
| `simulation.py` | Full Brownian/Z_t path simulation; shapes (n_paths, n_steps+1) |
| `moments.py` | Power-utility moments: epsilon_gamma, upper/lower tail moments |
| `power_two_agent.py` | Power-utility two-agent Nash eq. (Theorem 3.6); handles gamma<1 and gamma>1 |
| `multiagent_log.py` | Multi-agent log-utility Nash eq. (Theorem 4.2); fixed-point solver |
| `validation.py` | Budget & probability constraint checks (MC and grid) |
| `restricted_search.py` | Piecewise-constant restricted search (Theorem 4.4, Section 4.2) |
| `fixed_point.py` | Generic fixed-point iteration and residual checker |

## Key Mathematical Constants
- `nu = -0.5 * theta^2 * T = -0.045`  (mean of ln Z_T)
- `tau = theta * sqrt(T) = 0.3`        (std-dev of ln Z_T)
- `mu/sigma^2 = 0.03/0.04 = 0.75`     (Merton portfolio ratio)

## Import Pattern
All experiments should set `sys.path` to include the project root or install
the package, then `from src.market import ...`.

## Verified Numerical Properties
- `zt_pdf` integrates to ≈1 on `zt_grid` with n≥2000.
- Y1+Y2+Y3 = 1/Z_t (replication identity).
- upper_tail_moment + lower_tail_moment = epsilon_gamma.
- Budget constraint: E[Z_T * (x0/Z_T)] = x0 exactly.

## Known Behaviour
- `restricted_search.solve_restricted_fixed_point` may not converge (returns
  `converged=False`) for some parameter combinations — the best-response cycle
  is expected for non-zero-sum discrete games; the returned lambda_matrix is
  still the last iterate.
- Budget grid-integration loses ~0.2% of lognormal mass with the default
  `zt_grid(q_low=0.001, q_high=0.999)`, producing errors of order
  `x0 * 2e-3`.  For tight budget tests use `zt_grid(q_low=1e-6, q_high=1-1e-6)`.
- Piecewise payoffs (log utility) have jump discontinuities in Z_T * X(Z_T);
  the trapezoidal rule introduces O(h) error at each jump.  Use n≥50000 or
  verify budgets analytically (see `test_budget_equality` in test_multiagent_log.py).
- For power-utility (gamma > 1), X2_star grows steeply near Z_T → 0;
  budget integration errors are larger with narrow grids.
- The `c1=1.5` interval is infeasible for α=0.2 because P(Z_T ≤ 1.5) ≈ 0.93
  and 0.93 + 0.2 > 1 (would require c2 at a probability > 1).

## Experiment Scripts (`exp/`)
| Script | Content |
|--------|---------|
| `exp1_log_two_agent.py` | Log-utility two-agent eq.; Figs 1, 2a, 2b; validation table/CSV |
| `exp2_insured_set_geometry.py` | 3 insured-set shapes; replication along 5 simulated paths; Figs 3-6 |
| `exp3_power_two_agent.py` | Power-utility eq.; gamma sweep (tail flip); Figs 8, 9a, 9b, gamma sweep |
| `exp4_multiagent_log.py` | 4-agent log eq. (sum alpha = 0.8 ≤ 1); Fig 10 |
| `exp5_restricted_search.py` | sum alpha > 1 (1.4); restricted search; non-convergence documented; Fig 11 |

All scripts import via `from src.module import ...` and save figures to `results/`.

## Test Suite (`tests/`)
54 tests total, all passing.  Run with `python -m pytest tests/ -v`.

Tolerances chosen for numerical integration:
- Analytical/exact tests: ≤ 1e-10 (floating-point machine epsilon overhead)
- Power-utility budget (grid): tol = 5e-4 on wide grid (q_low=1e-6)
- Market budget grid test: tol = 1e-4 on wide grid (q_low=1e-6)
