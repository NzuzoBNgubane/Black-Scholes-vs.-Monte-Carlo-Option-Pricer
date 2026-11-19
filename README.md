# Black-Scholes vs. Monte Carlo Option Pricer

A standalone Python script (`Option_Pricer.py`) that prices European calls and puts analytically using the Black-Scholes formula and compares those values against a Monte Carlo estimator using antithetic variates. It also generates a convergence plot showing how the Monte Carlo estimate settles toward the exact analytical price as the number of simulated paths increases.

## What It Does

* **Analytical Pricing (`black_scholes_price`):** Computes exact European call and put prices using `math.erf` for the standard normal CDF, keeping the implementation lightweight without requiring SciPy.
* **Monte Carlo Simulation (`mc_european_price`):** Simulates risk-neutral terminal asset prices under Geometric Brownian Motion and estimates discounted option payoffs alongside standard errors.
* **Variance Reduction:** Uses antithetic variates by pairing standard normal draws $Z$ with $-Z$, averaging paired samples to cut estimator variance and compute accurate standard errors.
* **Convergence Diagnostics (`run_convergence_experiment`):** Runs up to 200,000 simulated paths and outputs a two-panel figure (`bs_vs_mc_convergence.png`) comparing the cumulative Monte Carlo price against the analytical benchmark and tracking absolute pricing error against the theoretical $\mathcal{O}(N^{-1/2})$ decay rate on a log-log scale.

## Requirements

* Python 3.10+
* `numpy`
* `matplotlib`

Install dependencies via:

```bash
pip install numpy matplotlib
```

## Usage

Run the script directly to execute the default benchmark ($S_0 = 100$, $K = 105$, $T = 1.0\text{ yr}$, $r = 5\%$, $\sigma = 20\%$, European call):

```bash
python Option_Pricer.py
```

### Example Output

```text
Option Type       : CALL
Black-Scholes Price: 8.021352
MC Price (N=200,000): 8.020914 (+/- 0.015432 SE)
Final Abs Error   : 0.000438
Saved chart to    : bs_vs_mc_convergence.png
```

## Assumptions & Limitations

* **Constant Parameters:** Assumes constant risk-free rate $r$, constant volatility $\sigma$, no dividends, and frictionless markets.
* **European Exercise Only:** Simulates terminal payoffs at maturity $T$ ($S_T$), so it does not handle early-exercise features or path-dependent payoffs without stepping through intermediate time intervals.
