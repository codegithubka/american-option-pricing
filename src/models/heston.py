"""
Heston stochastic volatility path simulator.

The Heston model extends Black-Scholes by letting volatility itself follow a
mean-reverting square-root (CIR) process correlated with the asset price:

    dS = r * S * dt + sqrt(v) * S * dW_1
    dv = kappa * (theta - v) * dt + xi * sqrt(v) * dW_2
    corr(dW_1, dW_2) = rho

Discretisation: Full-Truncation Euler (Lord, Koekkoek & Van Dijk, 2010).

Key implementation detail — full-truncation vs. absorption/reflection:
    The stored variance v can go negative.  We only apply max(v, 0) *when
    reading v to compute the next step's drift and diffusion*.  We never
    clamp the stored value.  This is what makes it "full-truncation" rather
    than absorption (which would clamp the stored value) or reflection
    (which would take |v|).
"""

import numpy as np


def simulate_paths(
    S0: float,
    r: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed=None,
    antithetic: bool = False,
) -> dict:
    """
    Simulate Heston model paths under the risk-neutral measure.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    r : float
        Continuously compounded risk-free rate.
    v0 : float
        Initial variance (not volatility — sigma^2, not sigma).
    kappa : float
        Mean-reversion speed of the variance process.
    theta : float
        Long-run mean of the variance process.
    xi : float
        Volatility of volatility (vol-of-vol).
    rho : float
        Correlation between the two Brownian motions, in (-1, 1).
    T : float
        Time to expiry in years.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of Monte Carlo paths.  Must be even when antithetic=True.
    seed : int or None, optional
        RNG seed for reproducibility.
    antithetic : bool, optional
        If True, use antithetic variates: draw n_paths//2 base normal pairs
        (Z1, Z2) and stack them with (-Z1, -Z2), producing n_paths paths
        total.  Both Brownians are mirrored so the correlation structure is
        preserved.

    Returns
    -------
    dict with keys:
        spots     : np.ndarray, shape (n_paths, n_steps + 1)
            Simulated stock prices.  Column 0 is S0 for every path.
        variances : np.ndarray, shape (n_paths, n_steps + 1)
            Simulated variance process values.  Column 0 is v0 for every path.
            Values can be negative (full-truncation — see module docstring).
    """
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True")

    rng = np.random.default_rng(seed)
    dt = T / n_steps

    # Draw independent standard normals for both Brownian drivers.
    # Shape: (n_paths, n_steps) — or (n_paths//2, n_steps) for antithetic base.
    if antithetic:
        n_base = n_paths // 2
        Z1_base = rng.standard_normal((n_base, n_steps))
        Z2_base = rng.standard_normal((n_base, n_steps))
        Z1 = np.concatenate([Z1_base, -Z1_base], axis=0)
        Z2 = np.concatenate([Z2_base, -Z2_base], axis=0)
    else:
        Z1 = rng.standard_normal((n_paths, n_steps))
        Z2 = rng.standard_normal((n_paths, n_steps))

    # Cholesky decomposition of the 2×2 correlation matrix:
    #   W1 = Z1
    #   W2 = rho*Z1 + sqrt(1-rho^2)*Z2
    W1 = Z1
    W2 = rho * Z1 + np.sqrt(1.0 - rho**2) * Z2

    spots = np.zeros((n_paths, n_steps + 1))
    variances = np.zeros((n_paths, n_steps + 1))
    spots[:, 0] = S0
    variances[:, 0] = v0

    for t in range(n_steps):
        # Full-truncation: use max(v, 0) for diffusion/drift, store raw v.
        v_plus = np.maximum(variances[:, t], 0.0)
        sqrt_v_dt = np.sqrt(v_plus * dt)

        # Variance step (stored raw — can go negative).
        variances[:, t + 1] = (
            variances[:, t]
            + kappa * (theta - v_plus) * dt
            + xi * sqrt_v_dt * W2[:, t]
        )

        # Log-Euler step for S avoids S going negative.
        spots[:, t + 1] = spots[:, t] * np.exp(
            (r - 0.5 * v_plus) * dt + sqrt_v_dt * W1[:, t]
        )

    return {"spots": spots, "variances": variances}
