# Two-Agent Log-Utility Nash Equilibrium Classification

Reproduces the closed-form Nash equilibrium characterisations for log-utility
and power-utility portfolio games under relative VaR-type probability
constraints in a Black-Scholes market.

## Research Overview

The project implements and validates the theoretical results from a paper on
**relative probability constraints** in portfolio optimisation:

- **Theorem 3.3** – two-agent log-utility equilibrium classification
- **Theorem 3.5** – exact replicating wealth and trading strategy formulas
- **Theorem 3.6** – two-agent power-utility equilibrium (gamma ≠ 1)
- **Theorem 4.2** – multi-agent log-utility equilibrium (sum α ≤ 1)
- **Section 4.2** – restricted piecewise-constant search (sum α > 1)

## Market Model

- One risky stock, one riskless bond
- Risk-free rate `r = 0`
- Drift `μ = 0.03`, volatility `σ = 0.2`, market price of risk `θ = 0.15`
- Terminal horizon `T = 4`
- State price density `Z_T = exp(−θ W_T − ½ θ² T)` ~ LogNormal(ν, τ²)
  with `ν = −0.045`, `τ = 0.3`

## Project Structure

```
├── data/                    # (placeholder – model-based; no empirical data needed)
├── src/
│   ├── market.py            # Black-Scholes / Z_T utilities
│   ├── log_two_agent.py     # Theorem 3.3 classification & equilibrium
│   ├── insured_sets.py      # Insured-set interval geometry
│   ├── replication_log.py   # Theorem 3.5 replicating wealth/strategy
│   ├── simulation.py        # Brownian-motion path simulation
│   ├── moments.py           # Power-utility moments (ε_γ, tail moments)
│   ├── power_two_agent.py   # Theorem 3.6 power-utility equilibrium
│   ├── multiagent_log.py    # Theorem 4.2 multi-agent equilibrium
│   ├── validation.py        # Budget & probability-constraint checks
│   ├── restricted_search.py # Section 4.2 restricted search (sum α > 1)
│   └── fixed_point.py       # Generic fixed-point iteration
├── exp/
│   ├── exp1_log_two_agent.py         # Exp 1 – log two-agent, Figs 1, 2a, 2b
│   ├── exp2_insured_set_geometry.py  # Exp 2 – insured-set geometry, Figs 3-6
│   ├── exp3_power_two_agent.py       # Exp 3 – power utility, Figs 8, 9a, 9b
│   ├── exp4_multiagent_log.py        # Exp 4 – 4-agent log, Fig 10
│   └── exp5_restricted_search.py     # Exp 5 – restricted search, Fig 11
├── tests/                   # pytest test suite (54 tests)
├── results/                 # Figures, CSVs, RESULTS.md
├── AGENTS.md                # Persistent agent memory
└── README.md
```

## Installation

No external dependencies beyond the standard scientific Python stack:

```bash
pip install numpy scipy matplotlib pandas pytest
```

## Running the Experiments

```bash
python exp/exp1_log_two_agent.py
python exp/exp2_insured_set_geometry.py
python exp/exp3_power_two_agent.py
python exp/exp4_multiagent_log.py
python exp/exp5_restricted_search.py
```

Figures and validation CSVs are saved to `results/`.

## Running Tests

```bash
python -m pytest tests/ -v
```

All 54 tests pass.

## Key Results

### Exp 1 – Log Two-Agent Equilibrium (Theorem 3.3)

Baseline parameters: `x₀¹ = 3`, `x₀² = 2`, `α₂ = 0.2`, `β₁ = 0.9`.

- `α₂ β₁ x₀¹ = 0.54 ≤ 2 < 2.7 = β₁ x₀¹` → **infinite-equilibrium regime**
- Agent 1 stays at unconstrained wealth `X₁* = 3/Z_T`
- Agent 2's piecewise wealth: `2.7/Z_T` on `A₂`, `1.825/Z_T` on `A₂ᶜ`
- Budget and probability constraints satisfied numerically

### Exp 2 – Insured-Set Geometry & Replication (Theorem 3.5)

- Three A₂ choices with the same probability 0.2 produce different but equally
  valid equilibria, confirming log-utility arbitrariness
- Replicating wealth errors at `T − ε` are < 1 × 10⁻⁸
- Trading strategy intensities spike near maturity due to the digital-like payoff

### Exp 3 – Power-Utility Equilibrium (Theorem 3.6)

- For `γ = 0.7 < 1`: insured states at **large** Z_T tail (Z_T ≥ z_{1−α₂})
- For `γ = 1.3 > 1`: insured states at **small** Z_T tail (Z_T ≤ z_{α₂})
- This tail-location flip confirms the paper's main qualitative insight

### Exp 4 – Multi-Agent Log Equilibrium (Theorem 4.2, n = 4)

- 4 agents with `α_i = 0.2`, `β_{ij} = 0.3`, `x₀ = (5,4,3,2)`
- `sum α_i = 0.8 ≤ 1` → Theorem 4.2 applies
- Agents 1 & 2 unaffected; Agents 3 & 4 show piecewise distortions
- Poorer agents experience stronger competitive distortions

### Exp 5 – Restricted Search (sum α > 1, optional)

- `sum α_i = 1.4 > 1`; best-response iteration does not converge (cycles),
  which is expected and documented as consistent with the paper's limited scope

See `results/RESULTS.md` for full metrics.
