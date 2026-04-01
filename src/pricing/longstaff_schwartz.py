"""
Longstaff-Schwartz Least-Squares Monte Carlo (LSM) pricer for American options.

Reference: Longstaff & Schwartz (2001), "Valuing American Options by Simulation:
A Simple Least-Squares Approach", Review of Financial Studies 14(1), 113-147.

Key design choices:
- Basis functions: weighted Laguerre polynomials exp(-x/2)*L_k(x) as in the
  original paper, where x = S / mean(S) for numerical stability.
- Regression via np.linalg.lstsq (handles custom basis functions).
- Each path's cashflow is discounted from its actual exercise time, not maturity.
"""

import numpy as np


def _basis_matrix(S: np.ndarray, basis: str, degree: int) -> np.ndarray:
    """
    Build the regression basis matrix for ITM paths.

    Parameters
    ----------
    S : np.ndarray, shape (n_itm,)
        Stock prices for in-the-money paths at the current time step.
    basis : str
        "laguerre" — weighted Laguerre polynomials as in Longstaff-Schwartz (2001).
        "monomial" — simple polynomial basis [1, S, S^2, ..., S^degree].
    degree : int
        Polynomial degree; produces degree+1 basis functions.

    Returns
    -------
    X : np.ndarray, shape (n_itm, degree+1)

    Notes
    -----
    Laguerre basis: the exp(-x/2) weighting is a design choice from the original
    L-S paper. It is applied to each Laguerre polynomial to improve numerical
    conditioning. Normalisation x = S / mean(S) centres the argument near 1,
    further improving stability.
    """
    n = len(S)

    if basis == "monomial":
        return np.column_stack([S**k for k in range(degree + 1)])

    elif basis == "laguerre":
        K_norm = np.mean(S)
        x = S / K_norm
        w = np.exp(-x / 2)

        # Standard (non-weighted) Laguerre polynomials L_0 ... L_3 # (we only need up to degree 3 for the original paper, but we can extend if needed)
        laguerre_polys = [
            np.ones(n),                              # L_0 = 1
            1.0 - x,                                 # L_1 = 1 - x
            1.0 - 2.0 * x + 0.5 * x**2,             # L_2 = 1 - 2x + x²/2
            1.0 - 3.0 * x + 1.5 * x**2 - x**3 / 6, # L_3 = 1 - 3x + 3x²/2 - x³/6
        ]

        cols = []
        for k in range(degree + 1):
            if k < len(laguerre_polys):
                cols.append(w * laguerre_polys[k])
            else:
                # Higher-degree fallback: weighted monomial (degree > 3 edge case)
                cols.append(w * x**k)

        return np.column_stack(cols)

    else:
        raise ValueError(f"Unknown basis: {basis!r}. Choose 'laguerre' or 'monomial'.")


def lsm_price(
    paths: np.ndarray,
    payoff_fn,
    r: float,
    dt: float,
    basis: str = "laguerre",
    degree: int = 3,
) -> dict:
    """
    Price an American option via the Longstaff-Schwartz LSM algorithm.

    Parameters
    ----------
    paths : np.ndarray, shape (n_paths, n_steps + 1)
        Simulated stock price paths from the GBM simulator.
        Column 0 is S0; column k is the price at time k*dt.
    payoff_fn : callable
        payoff_fn(S) -> np.ndarray of intrinsic values, vectorised over paths.
        E.g. american_put_payoff(K) or american_call_payoff(K).
    r : float
        Continuously compounded risk-free rate.
    dt : float
        Length of each time step in years.
    basis : str
        Regression basis: "laguerre" (default) or "monomial".
    degree : int
        Polynomial degree for the basis (default 3, matching the original paper).

    Returns
    -------
    dict with keys:
        price : float
            Discounted mean of realised cashflows — the LSM option price.
        se : float
            Standard error of the price estimate (std / sqrt(n_paths)).
        exercise_boundary : np.ndarray, shape (n_steps,)
            Approximate early-exercise boundary at each time step.
            boundary[t] is the highest stock price among paths that optimally
            exercised at step t (a coarse approximation — the true boundary
            is the critical S* where continuation value equals intrinsic value,
            but extracting it precisely from regression requires solving
            C(S*) = h(S*), which we approximate by the observed exercise maximum).
            NaN where no exercise occurred or step was skipped.
    """
    n_paths, n_cols = paths.shape
    n_steps = n_cols - 1

    # Initialise: all paths receive their terminal payoff at maturity
    cashflows = payoff_fn(paths[:, -1]).astype(float).copy()
    exercise_time = np.full(n_paths, n_steps, dtype=float)

    exercise_boundary = np.full(n_steps, np.nan)

    # Backward induction: t = n_steps-1 down to t = 1 (skip t=0, no exercise there)
    for t in range(n_steps - 1, 0, -1):
        S_t = paths[:, t]
        h = payoff_fn(S_t)

        itm = h > 0
        n_itm = int(np.sum(itm))

        if n_itm < degree + 1:
            # Too few in-the-money paths to run a stable regression — skip step
            continue

        # Discount each path's future cashflow back to time t
        discount_factors = np.exp(-r * (exercise_time[itm] - t) * dt)
        discounted_cf = cashflows[itm] * discount_factors

        # Regress discounted future values onto basis functions
        X = _basis_matrix(S_t[itm], basis, degree)
        beta, _, _, _ = np.linalg.lstsq(X, discounted_cf, rcond=None)
        continuation = X @ beta

        # Exercise where intrinsic value >= estimated continuation value
        exercise_now = h[itm] >= continuation

        itm_indices = np.where(itm)[0]
        exercise_indices = itm_indices[exercise_now]

        cashflows[exercise_indices] = h[itm][exercise_now]
        exercise_time[exercise_indices] = t

        # Exercise boundary approximation: highest S among paths that exercised.
        # For a put, optimal exercise occurs for S below a critical threshold S*;
        # the maximum exercised price is a proxy for S*.
        if np.any(exercise_now):
            exercise_boundary[t] = float(np.max(S_t[exercise_indices]))

    # Discount all cashflows from their actual exercise times to t=0
    pv = cashflows * np.exp(-r * exercise_time * dt)
    price = float(np.mean(pv))
    se = float(np.std(pv) / np.sqrt(n_paths))

    return {
        "price": price,
        "se": se,
        "exercise_boundary": exercise_boundary,
        # Per-path discounted cashflows (needed for control variate estimation)
        "cashflows": pv,
    }
