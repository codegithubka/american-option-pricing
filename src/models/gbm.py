"""
Geometric Brownian Motion path simulator.

Exact log-normal discretisation (no Euler error):
  S(t+dt) = S(t) * exp((r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
where Z ~ N(0,1).
"""

import numpy as np


def simulate_paths(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int | None = None,
    antithetic: bool = False,
) -> np.ndarray:
    """
    Simulate GBM paths under the risk-neutral measure.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    r : float
        Continuously compounded risk-free rate.
    sigma : float
        Annualised volatility.
    T : float
        Time to expiry in years.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of Monte Carlo paths.  Must be even when antithetic=True.
    seed : int, optional
        RNG seed for reproducibility.
    antithetic : bool, optional
        If True, use antithetic variates: draw n_paths//2 base normals Z and
        stack them with -Z, producing n_paths paths total.  The first half are
        the original paths; the second half are the mirrored paths.

    Returns
    -------
    paths : np.ndarray, shape (n_paths, n_steps + 1)
        Simulated stock prices.  Column 0 is S0 for every path;
        column k is the price at time k*dt.
    """
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True")

    rng = np.random.default_rng(seed)
    dt = T / n_steps

    # Pre-compute the deterministic drift and diffusion scalings
    drift = (r - 0.5 * sigma**2) * dt          # scalar
    diffusion = sigma * np.sqrt(dt)              # scalar

    # Draw all increments at once: shape (n_paths, n_steps)
    if antithetic:
        n_base = n_paths // 2
        Z_base = rng.standard_normal((n_base, n_steps))
        Z = np.concatenate([Z_base, -Z_base], axis=0)
    else:
        Z = rng.standard_normal((n_paths, n_steps))
    log_increments = drift + diffusion * Z       # (n_paths, n_steps)

    # Cumulative sum to get log(S_k / S_0), then exponentiate
    log_paths = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_increments, axis=1)],
        axis=1,
    )                                             # (n_paths, n_steps+1)

    return S0 * np.exp(log_paths)
