"""
Benchmark validation tests: Crank-Nicolson FD solver and LSM cross-validation.

Test suite:
1. CN vs Black-Scholes European call — American call == European call (no dividends).
2. CN American put >= European put.
3. LSM vs CN agreement — within 0.10 (key cross-validation).
4. Put-call symmetry sanity check via CN call vs BS call.
5. Output structure validation.
"""

import numpy as np
import pytest
from scipy.stats import norm

from src.models.gbm import simulate_paths
from src.pricing.finite_difference import crank_nicolson_price
from src.pricing.longstaff_schwartz import lsm_price
from src.pricing.payoffs import american_put_payoff


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def bs_put(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def bs_call(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# ---------------------------------------------------------------------------
# Shared parameters — ATM benchmark case
# ---------------------------------------------------------------------------

S0    = 100.0
K     = 100.0
r     = 0.05
sigma = 0.20
T     = 1.0


# ---------------------------------------------------------------------------
# Module-scoped fixtures (expensive computations run once)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cn_american():
    return crank_nicolson_price(S0, K, r, sigma, T, n_steps=1000, n_spots=500, option_type="put")


@pytest.fixture(scope="module")
def lsm_american():
    paths = simulate_paths(S0, r, sigma, T, n_steps=50, n_paths=100_000, seed=42)
    return lsm_price(paths, american_put_payoff(K), r, dt=T / 50)


# ---------------------------------------------------------------------------
# Test 1: CN American call == BS call
# For a non-dividend paying stock, early exercise of a call is never optimal,
# so the American call price equals the European (BS) call price.
# ---------------------------------------------------------------------------

def test_cn_call_vs_bs():
    result = crank_nicolson_price(S0, K, r, sigma, T, n_steps=1000, n_spots=500, option_type="call")
    bs = bs_call(S0, K, r, sigma, T)
    assert abs(result["price"] - bs) < 0.02, (
        f"CN call={result['price']:.5f}, BS call={bs:.5f}, "
        f"diff={abs(result['price'] - bs):.5f}"
    )


# ---------------------------------------------------------------------------
# Test 2: CN American put >= European put
# The early exercise premium must be non-negative.
# ---------------------------------------------------------------------------

def test_cn_american_ge_european(cn_american):
    bs = bs_put(S0, K, r, sigma, T)
    assert cn_american["price"] >= bs - 1e-3, (
        f"CN American={cn_american['price']:.4f} < BS European={bs:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 3: LSM vs CN agreement (key cross-validation)
# LSM with 100k paths should be within 0.10 of CN.
# ---------------------------------------------------------------------------

def test_lsm_vs_cn(lsm_american, cn_american):
    diff = abs(lsm_american["price"] - cn_american["price"])
    assert diff < 0.10, (
        f"LSM={lsm_american['price']:.4f}, CN={cn_american['price']:.4f}, "
        f"diff={diff:.4f} (limit 0.10)"
    )


# ---------------------------------------------------------------------------
# Test 4: LSM American put >= European put
# ---------------------------------------------------------------------------

def test_lsm_american_ge_european(lsm_american):
    bs = bs_put(S0, K, r, sigma, T)
    assert lsm_american["price"] >= bs - 1e-3, (
        f"LSM American={lsm_american['price']:.4f} < BS European={bs:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 5: Output structure validation
# ---------------------------------------------------------------------------

def test_cn_output_keys(cn_american):
    assert "price" in cn_american
    assert "delta" in cn_american
    assert "grid_prices" in cn_american
    assert "exercise_boundary" in cn_american
    assert cn_american["grid_prices"].shape == (501,)
    assert cn_american["exercise_boundary"].shape == (1000,)
    assert cn_american["price"] > 0


def test_lsm_output_keys(lsm_american):
    assert "price" in lsm_american
    assert "se" in lsm_american
    assert "exercise_boundary" in lsm_american
    assert lsm_american["exercise_boundary"].shape == (50,)
    assert lsm_american["price"] > 0
