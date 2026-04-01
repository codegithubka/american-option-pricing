"""
Antithetic variates wrapper for LSM pricing.

The antithetic estimator generates n_paths total paths: the first n_paths//2
are ordinary GBM paths driven by Z ~ N(0,1); the second n_paths//2 are the
mirrored paths driven by -Z.  LSM is run on the full batch jointly — the
regression uses all n_paths paths, which is the correct approach for
path-dependent options.  Variance reduction arises from the negative
correlation between paired cashflows.
"""

import numpy as np

from src.models.gbm import simulate_paths
from src.pricing.longstaff_schwartz import lsm_price


def antithetic_lsm_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    payoff_fn,
    seed: int | None = None,
    basis: str = "laguerre",
    degree: int = 3,
) -> dict:
    """
    Price an American option using LSM with antithetic variates, and compare
    against a plain (non-antithetic) estimate to measure variance reduction.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price (used only to document the contract; payoff logic is in
        payoff_fn).
    r : float
        Continuously compounded risk-free rate.
    sigma : float
        Annualised volatility.
    T : float
        Time to expiry in years.
    n_steps : int
        Number of time steps.
    n_paths : int
        Total number of paths for each estimator.  Must be even.
    payoff_fn : callable
        Vectorised payoff, e.g. american_put_payoff(K).
    seed : int, optional
        RNG seed.  Both the antithetic and the plain run are seeded identically
        so that any price difference is attributable to the method, not luck.
    basis : str
        Regression basis for LSM: "laguerre" (default) or "monomial".
    degree : int
        Polynomial degree for the basis.

    Returns
    -------
    dict with keys:
        price_antithetic : float
        se_antithetic : float
        price_plain : float
        se_plain : float
        variance_reduction_factor : float
            (se_plain / se_antithetic) ** 2 — how many times fewer paths
            would give the same precision as the plain estimator.
    """
    dt = T / n_steps

    # Antithetic run: n_paths total (n_paths//2 base + n_paths//2 mirrored)
    paths_anti = simulate_paths(S0, r, sigma, T, n_steps, n_paths, seed=seed, antithetic=True)
    result_anti = lsm_price(paths_anti, payoff_fn, r, dt, basis=basis, degree=degree)

    # Plain run with same seed (independent draw, no mirroring)
    paths_plain = simulate_paths(S0, r, sigma, T, n_steps, n_paths, seed=seed, antithetic=False)
    result_plain = lsm_price(paths_plain, payoff_fn, r, dt, basis=basis, degree=degree)

    vrf = (result_plain["se"] / result_anti["se"]) ** 2

    return {
        "price_antithetic": result_anti["price"],
        "se_antithetic": result_anti["se"],
        "price_plain": result_plain["price"],
        "se_plain": result_plain["se"],
        "variance_reduction_factor": vrf,
    }
