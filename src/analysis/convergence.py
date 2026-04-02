"""
Convergence experiments for the Longstaff-Schwartz American option pricer.

Each function is compute-only: it returns a dict of arrays that plots.py
can consume directly.  No plotting or I/O is done here.

Computational note
------------------
These experiments are the most expensive part of the project.  The heaviest
call is convergence_vs_paths with default settings:

    8 path counts × 50 reps × 200 000 paths = 80 000 000 paths total

On a modern laptop that is roughly 5–15 minutes depending on n_steps.
Use n_reps=20 for quick iteration; n_reps=50 for publication-quality bands.

Seed convention: rep i uses seed (base_seed + i) so results are reproducible
but statistically independent across reps.
"""

import numpy as np

from src.models.gbm import simulate_paths as gbm_paths
from src.pricing.longstaff_schwartz import lsm_price
from src.pricing.finite_difference import crank_nicolson_price
from src.variance_reduction.control_variate import _bs_euro_put


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lsm_price_scalar(
    S0, r, sigma, T, n_steps, n_paths, payoff_fn, basis, degree, seed,
    antithetic=False,
):
    """Run one LSM replicate; return (price, se)."""
    paths = gbm_paths(S0, r, sigma, T, n_steps, n_paths, seed=seed,
                      antithetic=antithetic)
    dt = T / n_steps
    res = lsm_price(paths, payoff_fn, r, dt, basis=basis, degree=degree)
    return res["price"], res["se"], res["cashflows"], paths[:, -1]


def _cv_price_scalar(
    S0, K, r, sigma, T, n_steps, n_paths, payoff_fn, basis, degree, seed,
):
    """Run one LSM replicate with BS-European control variate; return (price, se)."""
    paths = gbm_paths(S0, r, sigma, T, n_steps, n_paths, seed=seed)
    dt = T / n_steps
    res = lsm_price(paths, payoff_fn, r, dt, basis=basis, degree=degree)

    C = res["cashflows"]
    S_T = paths[:, -1]
    E = np.exp(-r * T) * np.maximum(K - S_T, 0.0)
    E_bs = _bs_euro_put(S0, K, r, sigma, T)

    cov_mat = np.cov(C, E, ddof=1)
    beta = cov_mat[0, 1] / cov_mat[1, 1]
    C_adj = C - beta * (E - E_bs)

    price_cv = float(np.mean(C_adj))
    se_cv = float(np.std(C_adj, ddof=1) / np.sqrt(n_paths))
    return price_cv, se_cv


# ---------------------------------------------------------------------------
# Experiment 1: Convergence vs number of paths
# ---------------------------------------------------------------------------

def convergence_vs_paths(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    path_counts: list,
    n_reps: int,
    seed: int,
    payoff_fn,
    basis: str = "laguerre",
    degree: int = 3,
) -> dict:
    """
    Measure how the LSM price and its empirical variance change with n_paths.

    For each n_paths in path_counts, run n_reps independent LSM replicates
    (seeds: seed+0, seed+1, ..., seed+n_reps-1) and collect the distribution
    of prices.  The empirical std should decay as 1/sqrt(n_paths).

    Parameters
    ----------
    S0, K, r, sigma, T : float
        Standard Black-Scholes parameters.
    n_steps : int
        Number of time steps (held fixed across all runs).
    path_counts : list of int
        Values of n_paths to sweep.
        Typical: [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000].
    n_reps : int
        Independent runs per path count.  50 gives solid error bands; 20 is
        the minimum for meaningful statistics.
    seed : int
        Base RNG seed.  Rep i uses (seed + i).
    payoff_fn : callable
        Vectorised payoff, e.g. american_put_payoff(K).
    basis : str
        Regression basis: "laguerre" (default) or "monomial".
    degree : int
        Polynomial degree.

    Returns
    -------
    dict with keys:
        path_counts   : np.ndarray, shape (n_counts,)
        mean_prices   : np.ndarray, shape (n_counts,)  — mean across n_reps
        std_prices    : np.ndarray, shape (n_counts,)  — std across n_reps
        mean_se       : np.ndarray, shape (n_counts,)  — mean LSM-reported SE
        benchmark_price : float  — Crank-Nicolson reference price
    """
    benchmark = crank_nicolson_price(S0, K, r, sigma, T)["price"]

    n_counts = len(path_counts)
    mean_prices = np.zeros(n_counts)
    std_prices = np.zeros(n_counts)
    mean_se = np.zeros(n_counts)

    for i, n_paths in enumerate(path_counts):
        prices = np.empty(n_reps)
        ses = np.empty(n_reps)
        for rep in range(n_reps):
            price, se, _, _ = _lsm_price_scalar(
                S0, r, sigma, T, n_steps, n_paths,
                payoff_fn, basis, degree, seed=seed + rep,
            )
            prices[rep] = price
            ses[rep] = se
        mean_prices[i] = prices.mean()
        std_prices[i] = prices.std(ddof=1)
        mean_se[i] = ses.mean()

    return {
        "path_counts": np.array(path_counts),
        "mean_prices": mean_prices,
        "std_prices": std_prices,
        "mean_se": mean_se,
        "benchmark_price": benchmark,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Convergence vs number of time steps
# ---------------------------------------------------------------------------

def convergence_vs_timesteps(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    step_counts: list,
    n_reps: int,
    seed: int,
    payoff_fn,
    basis: str = "laguerre",
    degree: int = 3,
) -> dict:
    """
    Measure how the LSM price changes with n_steps.

    Because GBM paths use the exact log-Euler discretisation (no Euler error),
    the main effect of n_steps is on the resolution of the early-exercise
    boundary: more steps give more exercise opportunities, which matters most
    for near-maturity and near-the-money options.  The price typically
    stabilises quickly (within 10–50 steps for standard ATM puts).

    Parameters
    ----------
    S0, K, r, sigma, T : float
        Standard Black-Scholes parameters.
    n_paths : int
        Number of paths (held fixed).
    step_counts : list of int
        Values of n_steps to sweep.
        Typical: [10, 20, 50, 100, 200, 500].
    n_reps : int
        Independent runs per step count.
    seed : int
        Base RNG seed.  Rep i uses (seed + i).
    payoff_fn : callable
        Vectorised payoff.
    basis : str
        Regression basis.
    degree : int
        Polynomial degree.

    Returns
    -------
    dict with keys:
        step_counts     : np.ndarray, shape (n_steps_sweep,)
        mean_prices     : np.ndarray
        std_prices      : np.ndarray
        mean_se         : np.ndarray
        benchmark_price : float
    """
    benchmark = crank_nicolson_price(S0, K, r, sigma, T)["price"]

    n_sweep = len(step_counts)
    mean_prices = np.zeros(n_sweep)
    std_prices = np.zeros(n_sweep)
    mean_se = np.zeros(n_sweep)

    for i, n_steps in enumerate(step_counts):
        prices = np.empty(n_reps)
        ses = np.empty(n_reps)
        for rep in range(n_reps):
            price, se, _, _ = _lsm_price_scalar(
                S0, r, sigma, T, n_steps, n_paths,
                payoff_fn, basis, degree, seed=seed + rep,
            )
            prices[rep] = price
            ses[rep] = se
        mean_prices[i] = prices.mean()
        std_prices[i] = prices.std(ddof=1)
        mean_se[i] = ses.mean()

    return {
        "step_counts": np.array(step_counts),
        "mean_prices": mean_prices,
        "std_prices": std_prices,
        "mean_se": mean_se,
        "benchmark_price": benchmark,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Convergence vs polynomial degree
# ---------------------------------------------------------------------------

def convergence_vs_degree(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    degrees: list,
    n_reps: int,
    seed: int,
    payoff_fn,
    basis: str = "laguerre",
) -> dict:
    """
    Measure how the LSM price changes with polynomial degree.

    Expected behaviour: price stabilises around degree 3–4, potentially
    degrading slightly at high degree as the regression over-fits the
    continuation value on the in-the-money paths.

    Parameters
    ----------
    S0, K, r, sigma, T : float
        Standard Black-Scholes parameters.
    n_steps : int
        Number of time steps (held fixed).
    n_paths : int
        Number of paths (held fixed).
    degrees : list of int
        Polynomial degrees to sweep.  Typical: [1, 2, 3, 4, 5, 6].
    n_reps : int
        Independent runs per degree.
    seed : int
        Base RNG seed.
    payoff_fn : callable
        Vectorised payoff.
    basis : str
        Regression basis — "laguerre" (default) or "monomial".  Note that
        the Laguerre basis in this codebase only has closed-form polynomials
        up to degree 3; higher degrees fall back to weighted monomials.

    Returns
    -------
    dict with keys:
        degrees         : np.ndarray, shape (n_degrees,)
        mean_prices     : np.ndarray
        std_prices      : np.ndarray
        mean_se         : np.ndarray
        benchmark_price : float
    """
    benchmark = crank_nicolson_price(S0, K, r, sigma, T)["price"]

    n_deg = len(degrees)
    mean_prices = np.zeros(n_deg)
    std_prices = np.zeros(n_deg)
    mean_se = np.zeros(n_deg)

    for i, deg in enumerate(degrees):
        prices = np.empty(n_reps)
        ses = np.empty(n_reps)
        for rep in range(n_reps):
            price, se, _, _ = _lsm_price_scalar(
                S0, r, sigma, T, n_steps, n_paths,
                payoff_fn, basis, deg, seed=seed + rep,
            )
            prices[rep] = price
            ses[rep] = se
        mean_prices[i] = prices.mean()
        std_prices[i] = prices.std(ddof=1)
        mean_se[i] = ses.mean()

    return {
        "degrees": np.array(degrees),
        "mean_prices": mean_prices,
        "std_prices": std_prices,
        "mean_se": mean_se,
        "benchmark_price": benchmark,
    }


# ---------------------------------------------------------------------------
# Experiment 4: Convergence vs paths — plain vs antithetic vs control variate
# ---------------------------------------------------------------------------

def convergence_vs_paths_with_vr(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    path_counts: list,
    n_reps: int,
    seed: int,
    payoff_fn,
    basis: str = "laguerre",
    degree: int = 3,
) -> dict:
    """
    Compare the empirical standard deviation of three LSM estimators across
    a range of path counts: plain Monte Carlo, antithetic variates, and the
    European-put control variate.

    All three estimators are seeded from separate seed spaces to ensure
    independence:
        plain      : seed + rep
        antithetic : seed + 1000 + rep
        cv         : seed + 2000 + rep

    The antithetic estimator doubles the number of simulated paths (n_paths
    total = n_paths//2 base + n_paths//2 mirror), so the comparison is on
    equal total-path-count footing.

    Parameters
    ----------
    S0, K, r, sigma, T : float
        Standard Black-Scholes parameters.  K is required here because the
        control variate uses the BS European put formula with the same strike.
    n_steps : int
        Number of time steps.
    path_counts : list of int
        Values of n_paths to sweep.
    n_reps : int
        Independent runs per (path_count, method) cell.
    seed : int
        Base RNG seed.
    payoff_fn : callable
        Vectorised American put payoff (must be a put — the CV uses the
        European put as the control).
    basis : str
        Regression basis.
    degree : int
        Polynomial degree.

    Returns
    -------
    dict with keys:
        path_counts     : np.ndarray
        std_plain       : np.ndarray  — empirical std of price across n_reps
        std_antithetic  : np.ndarray
        std_cv          : np.ndarray
        benchmark_price : float
    """
    benchmark = crank_nicolson_price(S0, K, r, sigma, T)["price"]

    n_counts = len(path_counts)
    std_plain = np.zeros(n_counts)
    std_antithetic = np.zeros(n_counts)
    std_cv = np.zeros(n_counts)

    for i, n_paths in enumerate(path_counts):
        prices_plain = np.empty(n_reps)
        prices_anti = np.empty(n_reps)
        prices_cv = np.empty(n_reps)

        for rep in range(n_reps):
            price_p, _, _, _ = _lsm_price_scalar(
                S0, r, sigma, T, n_steps, n_paths,
                payoff_fn, basis, degree, seed=seed + rep,
                antithetic=False,
            )
            price_a, _, _, _ = _lsm_price_scalar(
                S0, r, sigma, T, n_steps, n_paths,
                payoff_fn, basis, degree, seed=seed + 1000 + rep,
                antithetic=True,
            )
            price_c, _ = _cv_price_scalar(
                S0, K, r, sigma, T, n_steps, n_paths,
                payoff_fn, basis, degree, seed=seed + 2000 + rep,
            )
            prices_plain[rep] = price_p
            prices_anti[rep] = price_a
            prices_cv[rep] = price_c

        std_plain[i] = prices_plain.std(ddof=1)
        std_antithetic[i] = prices_anti.std(ddof=1)
        std_cv[i] = prices_cv.std(ddof=1)

    return {
        "path_counts": np.array(path_counts),
        "std_plain": std_plain,
        "std_antithetic": std_antithetic,
        "std_cv": std_cv,
        "benchmark_price": benchmark,
    }
