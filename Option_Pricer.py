from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np


def norm_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF using math.erf (no SciPy dependency required)."""
    if isinstance(x, np.ndarray):
        erf_vec = np.vectorize(math.erf, otypes=[float])
        return 0.5 * (1.0 + erf_vec(x / math.sqrt(2.0)))
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def black_scholes_price(
    s0: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Analytical European option price under Black-Scholes."""
    opt = option_type.strip().lower()
    if opt not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")
    if s0 <= 0.0 or strike <= 0.0:
        raise ValueError("s0 and strike must be positive.")
    if sigma < 0.0 or t_years < 0.0:
        raise ValueError("sigma and t_years must be non-negative.")

    if t_years == 0.0 or sigma == 0.0:
        forward_value = max(s0 - strike * math.exp(-rate * t_years), 0.0) if opt == "call" else max(
            strike * math.exp(-rate * t_years) - s0, 0.0
        )
        return forward_value

    vol_sqrt_t = sigma * math.sqrt(t_years)
    d1 = (math.log(s0 / strike) + (rate + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if opt == "call":
        price = s0 * float(norm_cdf(d1)) - strike * math.exp(-rate * t_years) * float(norm_cdf(d2))
    else:
        price = strike * math.exp(-rate * t_years) * float(norm_cdf(-d2)) - s0 * float(norm_cdf(-d1))
    return float(price)


def mc_european_price(
    s0: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
    n_paths: int,
    option_type: str = "call",
    antithetic: bool = True,
    seed: int = 42,
) -> tuple[float, float]:
    """Discounted Monte Carlo European option price and standard error."""
    opt = option_type.strip().lower()
    if opt not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2.")

    rng = np.random.default_rng(seed)
    drift = (rate - 0.5 * sigma * sigma) * t_years
    vol_t = sigma * math.sqrt(t_years)

    if antithetic:
        half = (n_paths + 1) // 2
        z_half = rng.standard_normal(half)
        z = np.concatenate([z_half, -z_half])[:n_paths]
    else:
        z = rng.standard_normal(n_paths)

    s_t = s0 * np.exp(drift + vol_t * z)
    payoff = np.maximum(s_t - strike, 0.0) if opt == "call" else np.maximum(strike - s_t, 0.0)
    disc_payoff = math.exp(-rate * t_years) * payoff

    # If antithetic is enabled, average paired half-samples first for accurate SE
    if antithetic:
        even_n = (n_paths // 2) * 2
        paired_avg = 0.5 * (disc_payoff[: even_n // 2] + disc_payoff[even_n // 2 : even_n])
        if n_paths % 2 == 1:
            samples = np.append(paired_avg, disc_payoff[-1])
        else:
            samples = paired_avg
    else:
        samples = disc_payoff

    est_price = float(np.mean(samples))
    std_err = float(np.std(samples, ddof=1) / math.sqrt(len(samples)))
    return est_price, std_err


def run_convergence_experiment(
    s0: float = 100.0,
    strike: float = 105.0,
    t_years: float = 1.0,
    rate: float = 0.05,
    sigma: float = 0.20,
    option_type: str = "call",
    max_paths: int = 200_000,
    n_points: int = 80,
    seed: int = 42,
    output_path: str = "bs_vs_mc_convergence.png",
) -> None:
    """Simulate a single large path pool and plot cumulative MC estimate convergence to BS."""
    bs_val = black_scholes_price(s0, strike, t_years, rate, sigma, option_type=option_type)

    rng = np.random.default_rng(seed)
    drift = (rate - 0.5 * sigma * sigma) * t_years
    vol_t = sigma * math.sqrt(t_years)
    discount = math.exp(-rate * t_years)

    half = (max_paths + 1) // 2
    z_half = rng.standard_normal(half)
    z = np.concatenate([z_half, -z_half])[:max_paths]

    s_t = s0 * np.exp(drift + vol_t * z)
    payoff = np.maximum(s_t - strike, 0.0) if option_type.lower() == "call" else np.maximum(strike - s_t, 0.0)
    disc_payoff = discount * payoff

    # Cumulative mean across N = 1 ... max_paths
    cum_mean = np.cumsum(disc_payoff) / np.arange(1, max_paths + 1)

    sample_ns = np.unique(
        np.geomspace(50, max_paths, num=n_points, dtype=int)
    )
    mc_vals = cum_mean[sample_ns - 1]
    abs_err = np.abs(mc_vals - bs_val)

    # Theoretical ~1/sqrt(N) error guide anchored at the first point
    se_guide = abs_err[0] * np.sqrt(sample_ns[0] / sample_ns)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})

    # Top panel: MC price vs. analytical Black-Scholes
    axes[0].plot(sample_ns, mc_vals, color="#1f4e78", linewidth=1.6, label=f"Monte Carlo ({option_type.title()})")
    axes[0].axhline(bs_val, color="#c62828", linestyle="--", linewidth=1.6, label=f"Analytical Black-Scholes ({bs_val:.4f})")
    axes[0].set_xscale("log")
    axes[0].set_ylabel("Option Price")
    axes[0].set_title(
        f"Black-Scholes vs. Monte Carlo Convergence (S0={s0}, K={strike}, T={t_years}y, r={rate:.1%}, sigma={sigma:.1%})",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].legend(loc="best")

    # Bottom panel: Absolute pricing error on log-log axes
    axes[1].loglog(sample_ns, abs_err, color="#2e7d32", linewidth=1.5, label="|MC Price − BS Price|")
    axes[1].loglog(sample_ns, se_guide, color="#ef6c00", linestyle=":", linewidth=1.4, label="Reference O(N^-0.5) Slope")
    axes[1].set_xlabel("Number of Simulated Paths (N, log scale)")
    axes[1].set_ylabel("Absolute Error")
    axes[1].legend(loc="best")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)

    final_mc, final_se = mc_european_price(
        s0=s0, strike=strike, t_years=t_years, rate=rate, sigma=sigma,
        n_paths=max_paths, option_type=option_type, antithetic=True, seed=seed,
    )
    print(f"Option Type       : {option_type.upper()}")
    print(f"Black-Scholes Price: {bs_val:.6f}")
    print(f"MC Price (N={max_paths:,}): {final_mc:.6f} (+/- {final_se:.6f} SE)")
    print(f"Final Abs Error   : {abs(final_mc - bs_val):.6f}")
    print(f"Saved chart to    : {output_path}")


if __name__ == "__main__":
    run_convergence_experiment(
        s0=100.0,
        strike=105.0,
        t_years=1.0,
        rate=0.05,
        sigma=0.20,
        option_type="call",
        max_paths=200_000,
    )