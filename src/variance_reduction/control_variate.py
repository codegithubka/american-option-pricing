"""
Control variate variance reduction for LSM pricing.

Uses the Black-Scholes European put price as a control variate to reduce
the variance of the American put LSM estimate.  The European put payoff is
highly correlated with the American put cashflows (both depend on S_T and
the same underlying paths), so the optimal beta coefficient is close to 1.0
and the variance reduction can be substantial (typically 3–10x for ATM puts).

Algorithm
---------
1. Simulate n_paths GBM paths.
2. Run LSM to obtain per-path discounted cashflows C_i.
3. Compute the discounted European put payoff per path: E_i = exp(-rT)*max(K-S_T,0).
4. Compute the BS closed-form European price E_bs.
5. Optimal coefficient: beta = Cov(C, E) / Var(E).
6. Adjusted estimator: C_adj_i = C_i - beta*(E_i - E_bs).
   Because E[E_i] = E_bs, subtracting beta*(E_i - E_bs) has zero expected
   impact on the mean but reduces variance when C and E are correlated.
"""

import numpy as np
from scipy.stats import norm

from src.models.gbm import simulate_paths
from src.pricing.longstaff_schwartz import lsm_price


def _bs_euro_put(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """Black-Scholes closed-form price for a European put."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1))


def control_variate_lsm_price(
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
    Price an American option using LSM with a European BS put control variate.

    Note: payoff_fn must be an American put payoff (i.e., max(K-S,0)) because
    the control variate is specifically the European put with the same K.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price.  Used both in payoff_fn and in the BS control variate.
    r : float
        Continuously compounded risk-free rate.
    sigma : float
        Annualised volatility.
    T : float
        Time to expiry in years.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of Monte Carlo paths.
    payoff_fn : callable
        Vectorised payoff, e.g. american_put_payoff(K).
    seed : int, optional
        RNG seed for reproducibility.
    basis : str
        Regression basis for LSM: "laguerre" (default) or "monomial".
    degree : int
        Polynomial degree for the basis.

    Returns
    -------
    dict with keys:
        price_cv : float
            Control-variate-adjusted American option price.
        se_cv : float
            Standard error of the adjusted estimator.
        price_plain : float
            Plain LSM price (same simulation run, no adjustment).
        se_plain : float
            Standard error of the plain LSM estimator.
        beta : float
            Optimal control variate coefficient.  Close to 1.0 for puts,
            since American and European payoffs are highly correlated.
        variance_reduction_factor : float
            (se_plain / se_cv) ** 2.
    """
    dt = T / n_steps

    paths = simulate_paths(S0, r, sigma, T, n_steps, n_paths, seed=seed)
    result = lsm_price(paths, payoff_fn, r, dt, basis=basis, degree=degree)

    # Per-path discounted American cashflows, shape (n_paths,)
    C = result["cashflows"]

    # Discounted European put payoff per path (terminal stock price only)
    S_T = paths[:, -1]
    E = np.exp(-r * T) * np.maximum(K - S_T, 0.0)

    # BS closed-form European put price (the control)
    E_bs = _bs_euro_put(S0, K, r, sigma, T)

    # Optimal coefficient minimises Var(C - beta*(E - E_bs))
    cov_matrix = np.cov(C, E, ddof=1)
    beta = cov_matrix[0, 1] / cov_matrix[1, 1]

    # Adjusted per-path cashflows
    C_adj = C - beta * (E - E_bs)

    price_cv = float(np.mean(C_adj))
    se_cv = float(np.std(C_adj, ddof=1) / np.sqrt(n_paths))

    vrf = (result["se"] / se_cv) ** 2

    return {
        "price_cv": price_cv,
        "se_cv": se_cv,
        "price_plain": result["price"],
        "se_plain": result["se"],
        "beta": float(beta),
        "variance_reduction_factor": vrf,
    }
