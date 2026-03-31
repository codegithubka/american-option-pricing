"""
Validation tests for the Longstaff-Schwartz LSM pricer.

Test suite:
1. European put equivalence — LSM restricted to maturity-only exercise matches BS.
2. American >= European — early exercise premium is non-negative.
3. Deep ITM put — price close to discounted intrinsic value.
4. LS paper reference — S0=36, K=40, r=0.06, σ=0.20, T=1 → ~4.478.
"""

import numpy as np
import pytest
from scipy.stats import norm

from src.models.gbm import simulate_paths
from src.pricing.longstaff_schwartz import lsm_price
from src.pricing.payoffs import american_put_payoff


# ---------------------------------------------------------------------------
# Black-Scholes closed-form European put
# ---------------------------------------------------------------------------

def bs_put(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


# ---------------------------------------------------------------------------
# Shared simulation parameters
# ---------------------------------------------------------------------------

S0    = 100.0
K     = 100.0
r     = 0.05
sigma = 0.20
T     = 1.0
N_STEPS  = 50
N_PATHS  = 100_000
SEED  = 42


@pytest.fixture(scope="module")
def american_result():
    paths = simulate_paths(S0, r, sigma, T, N_STEPS, N_PATHS, seed=SEED)
    dt = T / N_STEPS
    return lsm_price(paths, american_put_payoff(K), r, dt)


# ---------------------------------------------------------------------------
# Test 1: European put equivalence
# LSM with a single time step cannot exercise early — it prices a European put.
# The result should lie within 2 standard errors of the Black-Scholes price.
# ---------------------------------------------------------------------------

def test_european_put_equivalence():
    n_steps_euro = 1  # no early-exercise steps; loop runs range(0, 0, -1) → empty
    paths = simulate_paths(S0, r, sigma, T, n_steps_euro, N_PATHS, seed=SEED)
    dt = T / n_steps_euro
    result = lsm_price(paths, american_put_payoff(K), r, dt)

    bs_price = bs_put(S0, K, r, sigma, T)
    # Within 2 standard errors of the MC estimate
    assert abs(result["price"] - bs_price) <= 2 * result["se"], (
        f"LSM European={result['price']:.4f}, BS={bs_price:.4f}, "
        f"2σ={2*result['se']:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 2: American put price >= European put price (early exercise premium >= 0)
# ---------------------------------------------------------------------------

def test_american_ge_european(american_result):
    bs_price = bs_put(S0, K, r, sigma, T)
    assert american_result["price"] >= bs_price - 1e-4, (
        f"American={american_result['price']:.4f} < European BS={bs_price:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 3: Deep ITM put — price close to discounted intrinsic value
# S0=80, K=100: intrinsic=20, discounted intrinsic ≈ 20*exp(-r*T).
# Early exercise is almost certain, so LSM price ≈ discounted intrinsic.
# Tolerance: 5% of discounted intrinsic.
# ---------------------------------------------------------------------------

def test_deep_itm_put():
    S0_deep, K_deep = 80.0, 100.0
    paths = simulate_paths(S0_deep, r, sigma, T, N_STEPS, N_PATHS, seed=SEED)
    dt = T / N_STEPS
    result = lsm_price(paths, american_put_payoff(K_deep), r, dt)

    # With deep ITM, immediate exercise is nearly always optimal → price ≈ intrinsic
    intrinsic = K_deep - S0_deep  # 20.0
    tolerance = 0.05 * intrinsic
    assert abs(result["price"] - intrinsic) <= tolerance, (
        f"Deep ITM price={result['price']:.4f}, intrinsic={intrinsic:.4f}, "
        f"tolerance={tolerance:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 4: Longstaff-Schwartz (2001) paper reference case
# S0=36, K=40, r=0.06, σ=0.20, T=1.0 → reported price ≈ 4.478
# Tolerance: ±0.10
# ---------------------------------------------------------------------------

def test_ls_paper_reference():
    S0_ref, K_ref, r_ref, sigma_ref, T_ref = 36.0, 40.0, 0.06, 0.20, 1.0
    n_steps_ref = 50
    n_paths_ref = 100_000

    paths = simulate_paths(
        S0_ref, r_ref, sigma_ref, T_ref, n_steps_ref, n_paths_ref, seed=0
    )
    dt_ref = T_ref / n_steps_ref
    result = lsm_price(paths, american_put_payoff(K_ref), r_ref, dt_ref)

    target = 4.478
    assert abs(result["price"] - target) <= 0.10, (
        f"LS paper reference: price={result['price']:.4f}, "
        f"target={target}, tolerance=0.10"
    )


# ---------------------------------------------------------------------------
# Test 5: Output shape and keys
# ---------------------------------------------------------------------------

def test_result_keys_and_boundary_shape(american_result):
    assert "price" in american_result
    assert "se" in american_result
    assert "exercise_boundary" in american_result
    assert american_result["exercise_boundary"].shape == (N_STEPS,)
    assert american_result["price"] > 0
    assert american_result["se"] > 0
