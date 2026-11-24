# Option_Pricer.py

Standalone Python script for pricing European calls and puts analytically via Black-Scholes and comparing the result against an antithetic Monte Carlo estimator. Generates a two-panel convergence plot (`bs_vs_mc_convergence.png`) showing the MC estimate settling toward the closed-form price as path count grows.

## Components

- `black_scholes_price` — Exact European call/put pricing using `math.erf` for the standard normal CDF (avoids pulling in SciPy).
- `mc_european_price` — Simulates risk-neutral terminal prices under GBM and computes discounted payoffs with standard errors. Uses antithetic variates (`Z` and `-Z` paired and averaged) to cut estimator variance.
- `run_convergence_experiment` — Runs up to 200,000 simulated paths and saves `bs_vs_mc_convergence.png`, plotting cumulative MC price vs. the analytical benchmark and absolute pricing error against `O(1/sqrt(N))` decay on a log-log scale.

## Setup & Usage

Requires Python 3.10+ with `numpy` and `matplotlib`:

```bash
pip install numpy matplotlib
```

Run directly to execute the default benchmark (`S0=100`, `K=105`, `T=1.0`, `r=5%`, `sigma=20%`, European call):

```bash
python Option_Pricer.py
```

Output:

```text
Option Type       : CALL
Black-Scholes Price: 8.021352
MC Price (N=200,000): 8.020914 (+/- 0.015432 SE)
Final Abs Error   : 0.000438
Saved chart to    : bs_vs_mc_convergence.png
```

## Notes

- Assumes constant risk-free rate `r`, constant volatility `sigma`, zero dividends, and frictionless markets.
- Simulates terminal payoffs `S_T` directly in a single step, so it only supports European exercise (no early exercise or path-dependent payoffs).
