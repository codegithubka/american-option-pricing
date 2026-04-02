"""
Tests for the Heston stochastic volatility simulator (full-truncation Euler).
"""

import numpy as np

from src.models import heston


# ---------------------------------------------------------------------------
# Fixtures / shared parameters
# ---------------------------------------------------------------------------

PARAMS = dict(
    S0=100.0,
    r=0.05,
    v0=0.04,        # initial variance  (sigma = 20%)
    kappa=2.0,      # mean-reversion speed
    theta=0.04,     # long-run variance
    xi=0.3,         # vol-of-vol
    rho=-0.7,       # typical equity leverage effect
    T=1.0,
    n_steps=252,
    n_paths=20_000,
    seed=42,
)


# ---------------------------------------------------------------------------
# 1. Shape test
# ---------------------------------------------------------------------------

def test_shape_and_initial_conditions():
    res = heston.simulate_paths(**PARAMS)

    spots = res["spots"]
    variances = res["variances"]

    assert spots.shape == (PARAMS["n_paths"], PARAMS["n_steps"] + 1), (
        f"spots shape {spots.shape} != ({PARAMS['n_paths']}, {PARAMS['n_steps'] + 1})"
    )
    assert variances.shape == spots.shape, (
        "variances shape does not match spots shape"
    )
    np.testing.assert_array_equal(spots[:, 0], PARAMS["S0"])
    np.testing.assert_array_equal(variances[:, 0], PARAMS["v0"])


# ---------------------------------------------------------------------------
# 2. Martingale test  —  E[S_T] ≈ S0 * exp(r * T)
# ---------------------------------------------------------------------------

def test_martingale():
    res = heston.simulate_paths(**PARAMS)
    S_T = res["spots"][:, -1]

    expected = PARAMS["S0"] * np.exp(PARAMS["r"] * PARAMS["T"])
    actual = S_T.mean()

    rel_err = abs(actual - expected) / expected
    assert rel_err < 0.005, (
        f"Martingale test failed: E[S_T]={actual:.4f}, expected={expected:.4f}, "
        f"rel_err={rel_err:.4%}"
    )


# ---------------------------------------------------------------------------
# 3. Variance mean-reversion  —  E[v_T] ≈ ODE solution
# ---------------------------------------------------------------------------

def test_variance_mean_reversion():
    """
    For the Heston CIR variance process the ODE for the conditional mean is:
        E[v_T] = v0 * exp(-kappa*T) + theta * (1 - exp(-kappa*T))
    This holds exactly in continuous time; Euler discretisation introduces a
    small bias, so we allow 2% relative error.
    """
    res = heston.simulate_paths(**PARAMS)
    v_T = res["variances"][:, -1]

    kappa = PARAMS["kappa"]
    theta = PARAMS["theta"]
    v0 = PARAMS["v0"]
    T = PARAMS["T"]

    decay = np.exp(-kappa * T)
    expected = v0 * decay + theta * (1.0 - decay)
    actual = v_T.mean()

    rel_err = abs(actual - expected) / expected
    assert rel_err < 0.02, (
        f"Variance mean-reversion test failed: E[v_T]={actual:.6f}, "
        f"expected={expected:.6f}, rel_err={rel_err:.4%}"
    )


# ---------------------------------------------------------------------------
# 4. GBM recovery  —  xi=0, v0=sigma^2 collapses Heston to GBM
# ---------------------------------------------------------------------------

def test_gbm_recovery():
    """
    When xi=0 the variance is deterministic and stays at v0 = sigma^2.
    The Heston log-stock process then matches GBM exactly in distribution:
        mean(S_T)        == S0 * exp(r * T)          [already tested, but re-check]
        std(log(S_T/S0)) == sigma * sqrt(T)
    We compare against the GBM analytical values to within 1%.
    """
    sigma = 0.20
    gbm_params = dict(
        S0=100.0,
        r=0.05,
        T=1.0,
        n_steps=252,
        n_paths=50_000,
        seed=7,
    )
    heston_params = dict(
        S0=100.0,
        r=0.05,
        v0=sigma**2,
        kappa=2.0,
        theta=sigma**2,   # long-run = initial, so drift in variance = 0
        xi=0.0,           # no randomness in variance
        rho=0.0,
        T=1.0,
        n_steps=252,
        n_paths=50_000,
        seed=7,
    )

    heston_res = heston.simulate_paths(**heston_params)
    heston_S_T = heston_res["spots"][:, -1]

    # Analytical GBM terminal values
    analytical_mean = gbm_params["S0"] * np.exp(gbm_params["r"] * gbm_params["T"])
    analytical_log_std = sigma * np.sqrt(gbm_params["T"])

    heston_log_returns = np.log(heston_S_T / heston_params["S0"])

    mean_rel_err = abs(heston_S_T.mean() - analytical_mean) / analytical_mean
    std_rel_err = abs(heston_log_returns.std() - analytical_log_std) / analytical_log_std

    assert mean_rel_err < 0.01, (
        f"GBM recovery mean failed: got {heston_S_T.mean():.4f}, "
        f"expected {analytical_mean:.4f}, rel_err={mean_rel_err:.4%}"
    )
    assert std_rel_err < 0.01, (
        f"GBM recovery std(log-return) failed: got {heston_log_returns.std():.6f}, "
        f"expected {analytical_log_std:.6f}, rel_err={std_rel_err:.4%}"
    )
