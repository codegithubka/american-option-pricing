"""

The Heston model is a popular stochastic volatility model used in financial mathematics to price options.
It extends the Black-Scholes model by allowing the volatility of the underlying asset to be random and follow its own stochastic process. 
The key features of the Heston model include:
1. Stochastic Volatility: The volatility of the underlying asset is not constant but follows a mean-reverting square-root process.
2. Correlation: The model allows for correlation between the asset price and its volatility, which can capture the leverage effect observed in financial markets.

Heston SDE:

dS = r * S * dt + sqrt(v) * S * dW_1
dv = kappa * (theta - v) * dt + xi * sqrt(v) * dW_2
corr(dW_1, dW_2) = rho

"""

import numpy as np



def simulate_paths(S0, r, v0, kappa, theta, xi, rho, T, n_steps, n_paths, seed=None, antithetic=False):
    """
    Simulate paths of the Heston model using the Euler-Maruyama method.
    
    Parameters:
        S0: Initial stock price
        r: Risk-free rate
        v0: Initial variance
        kappa: Mean reversion speed of the variance
        theta: Long-term mean of the variance
        xi: Volatility of volatility (vol-of-vol)
        rho: Correlation between the Brownian motions
        T: Time to maturity
        n_steps: Number of time steps
        n_paths: Number of Monte Carlo paths
        seed: RNG seed for reproducibility (optional)
        antithetic: Whether to use antithetic variates (optional)
    -----------
    Returns:
        spots: Simulated stock price paths, shape (n_paths, n_steps + 1)
        variances: Simulated variance paths, shape (n_paths, n_steps + 1)
    """
    
    # Algorithm: Full Truncation Euler scheme for the variance process to ensure positivity
    
    # Generate two independent standard normal random variables for the Brownian motions
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z1 = rng.standard_normal((n_paths // 2, n_steps))  # shape (n_paths//2, n_steps)
    Z2 = rng.standard_normal((n_paths // 2, n_steps))  # shape (n_paths//2, n_steps)
    
    # Correlate the Brownian motions
    W1 = Z1
    W2 = rho * Z1 + np.sqrt(1 - rho**2) * Z2
    if antithetic:
        W1 = np.vstack([W1, -W1])  # shape (n_paths, n_steps)
        W2 = np.vstack([W2, -W2])  # shape (n_paths, n_steps)

    spots = np.zeros((n_paths, n_steps + 1))
    variances = np.zeros((n_paths, n_steps + 1))
    spots[:, 0] = S0
    variances[:, 0] = v0
    for t in range(n_steps):
        v_plus = np.maximum(variances[:, t], 0)
        variances[:, t + 1] = variances[:, t] + kappa * (theta - v_plus) * dt + xi * np.sqrt(v_plus * dt) * W2[:, t]
        spots[:, t + 1] = spots[:, t] * np.exp((r - 0.5 * v_plus) * dt + np.sqrt(v_plus * dt) * W1[:, t])
    return spots, variances

    
    

