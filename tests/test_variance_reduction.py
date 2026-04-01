"""
Tests for variance reduction methods: antithetic variates and control variate.

Three checks per method:
1. Variance reduction: compare empirical variance across 30 independent trials.
2. Price agreement: the variance-reduced price is within 3 combined standard
   errors of the plain LSM price.
3. Output structure validation.
"""

import numpy as np
import pytest

from src.pricing.payoffs import american_put_payoff
from src.variance_reduction.antithetic import antithetic_lsm_price
from src.variance_reduction.control_variate import control_variate_lsm_price

# Common test parameters — ATM put, standard L-S paper regime
S0 = 100.0
K = 100.0
r = 0.05
sigma = 0.20
T = 1.0
N_STEPS = 50
N_PATHS = 40_000  # for single-run quality tests
N_PATHS_SMALL = 8_000  # for 30-trial variance comparison tests
SEED = 42


@pytest.fixture(scope="module")
def anti_result():
    payoff_fn = american_put_payoff(K)
    return antithetic_lsm_price(
        S0, K, r, sigma, T, N_STEPS, N_PATHS, payoff_fn, seed=SEED
    )


@pytest.fixture(scope="module")
def cv_result():
    payoff_fn = american_put_payoff(K)
    return control_variate_lsm_price(
        S0, K, r, sigma, T, N_STEPS, N_PATHS, payoff_fn, seed=SEED
    )


# ---------------------------------------------------------------------------
# Antithetic variates
# ---------------------------------------------------------------------------

def test_antithetic_variance_reduction():
    """
    Antithetic sampling must reduce estimator variance.

    Run 30 independent trials and compare the empirical variance of the 30
    antithetic prices vs. the 30 plain prices.  This is more robust than
    comparing single-trial SE estimates, which have their own sampling noise.
    """
    payoff_fn = american_put_payoff(K)
    n_trials = 30

    prices_anti = []
    prices_plain = []
    for seed in range(n_trials):
        res = antithetic_lsm_price(
            S0, K, r, sigma, T, N_STEPS, N_PATHS_SMALL, payoff_fn, seed=seed
        )
        prices_anti.append(res["price_antithetic"])
        prices_plain.append(res["price_plain"])

    var_anti = np.var(prices_anti, ddof=1)
    var_plain = np.var(prices_plain, ddof=1)
    assert var_anti < var_plain, (
        f"Antithetic variance ({var_anti:.6f}) >= plain variance ({var_plain:.6f})"
    )


def test_antithetic_price_agreement(anti_result):
    """Antithetic price should agree with the plain price within 3 combined SE."""
    price_anti = anti_result["price_antithetic"]
    price_plain = anti_result["price_plain"]
    se_anti = anti_result["se_antithetic"]
    se_plain = anti_result["se_plain"]

    # The two estimators are independent (same seed, different draws), so their
    # standard errors add in quadrature.
    combined_se = np.sqrt(se_anti**2 + se_plain**2)
    diff = abs(price_anti - price_plain)
    assert diff < 3 * combined_se, (
        f"|price_anti - price_plain| = {diff:.4f} > 3 * combined_se = {3 * combined_se:.4f}"
    )


def test_antithetic_result_keys(anti_result):
    expected = {"price_antithetic", "se_antithetic", "price_plain", "se_plain",
                "variance_reduction_factor"}
    assert expected == set(anti_result.keys())


# ---------------------------------------------------------------------------
# Control variate
# ---------------------------------------------------------------------------

def test_cv_variance_reduction():
    """
    Control variate must reduce estimator variance.

    Run 30 independent trials and compare empirical variance of the 30
    CV-adjusted prices vs. the 30 plain prices.
    """
    payoff_fn = american_put_payoff(K)
    n_trials = 30

    prices_cv = []
    prices_plain = []
    for seed in range(n_trials):
        res = control_variate_lsm_price(
            S0, K, r, sigma, T, N_STEPS, N_PATHS_SMALL, payoff_fn, seed=seed
        )
        prices_cv.append(res["price_cv"])
        prices_plain.append(res["price_plain"])

    var_cv = np.var(prices_cv, ddof=1)
    var_plain = np.var(prices_plain, ddof=1)
    assert var_cv < var_plain, (
        f"CV variance ({var_cv:.6f}) >= plain variance ({var_plain:.6f})"
    )


def test_cv_price_agreement(cv_result):
    """CV-adjusted price should agree with the plain price within 3 combined SE."""
    price_cv = cv_result["price_cv"]
    price_plain = cv_result["price_plain"]
    se_cv = cv_result["se_cv"]
    se_plain = cv_result["se_plain"]

    # price_cv and price_plain come from the same simulation run, so they are
    # highly correlated — combined SE is a conservative upper bound.
    combined_se = np.sqrt(se_cv**2 + se_plain**2)
    diff = abs(price_cv - price_plain)
    assert diff < 3 * combined_se, (
        f"|price_cv - price_plain| = {diff:.4f} > 3 * combined_se = {3 * combined_se:.4f}"
    )


def test_cv_beta_near_one(cv_result):
    """For an ATM put the control variate coefficient should be close to 1."""
    beta = cv_result["beta"]
    assert 0.5 < beta < 2.0, f"beta = {beta:.3f} is unexpectedly far from 1"


def test_cv_result_keys(cv_result):
    expected = {"price_cv", "se_cv", "price_plain", "se_plain", "beta",
                "variance_reduction_factor"}
    assert expected == set(cv_result.keys())


# ---------------------------------------------------------------------------
# Both methods return plausible American put prices
# ---------------------------------------------------------------------------

def test_prices_in_reasonable_range(anti_result, cv_result):
    """All prices should be in a reasonable range for an ATM put."""
    for price in [
        anti_result["price_antithetic"],
        anti_result["price_plain"],
        cv_result["price_cv"],
        cv_result["price_plain"],
    ]:
        # ATM put on $100 stock, 1Y, r=5%, sigma=20% — true price ~$6–$9
        assert 4.0 < price < 15.0, f"Price {price:.4f} outside expected range [4, 15]"
