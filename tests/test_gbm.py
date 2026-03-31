import numpy as np
import pytest
from src.models.gbm import simulate_paths


S0, r, sigma, T = 100.0, 0.05, 0.20, 1.0
N_STEPS, N_PATHS = 50, 50_000
SEED = 42


@pytest.fixture(scope="module")
def paths():
    return simulate_paths(S0, r, sigma, T, N_STEPS, N_PATHS, seed=SEED)


def test_output_shape(paths):
    assert paths.shape == (N_PATHS, N_STEPS + 1)


def test_initial_price(paths):
    assert np.all(paths[:, 0] == S0)


def test_positive_prices(paths):
    assert np.all(paths > 0)


def test_risk_neutral_drift(paths):
    """E[S_T] under Q should equal S0 * exp(r*T) (martingale check)."""
    expected = S0 * np.exp(r * T)
    simulated = paths[:, -1].mean()
    # 3-sigma tolerance for 50k paths
    std_err = paths[:, -1].std() / np.sqrt(N_PATHS)
    assert abs(simulated - expected) < 3 * std_err, (
        f"E[S_T]={simulated:.4f}, expected={expected:.4f}, 3σ={3*std_err:.4f}"
    )


def test_log_return_variance(paths):
    """Var[log(S_T/S_0)] should equal sigma^2 * T."""
    log_returns = np.log(paths[:, -1] / S0)
    expected_var = sigma**2 * T
    simulated_var = log_returns.var()
    assert abs(simulated_var - expected_var) / expected_var < 0.02  # within 2%


def test_reproducibility():
    p1 = simulate_paths(S0, r, sigma, T, N_STEPS, N_PATHS, seed=0)
    p2 = simulate_paths(S0, r, sigma, T, N_STEPS, N_PATHS, seed=0)
    np.testing.assert_array_equal(p1, p2)


def test_different_seeds_differ():
    p1 = simulate_paths(S0, r, sigma, T, N_STEPS, N_PATHS, seed=0)
    p2 = simulate_paths(S0, r, sigma, T, N_STEPS, N_PATHS, seed=1)
    assert not np.array_equal(p1, p2)
