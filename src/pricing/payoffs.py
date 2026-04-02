"""
Payoff functions for American options.

Each factory function returns a vectorised callable ``payoff(S) -> np.ndarray``
that maps a stock-price array to intrinsic values.  The returned callable is
designed to be passed directly to :func:`src.pricing.longstaff_schwartz.lsm_price`.
"""

import numpy as np
from numpy.typing import NDArray


def american_put_payoff(K: float):
    """
    Return the intrinsic payoff function for an American put.

    Parameters
    ----------
    K : float
        Strike price.

    Returns
    -------
    payoff : callable
        ``payoff(S) -> np.ndarray`` — element-wise ``max(K - S, 0)``.
    """
    def payoff(S: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(K - S, 0.0)
    return payoff


def american_call_payoff(K: float):
    """
    Return the intrinsic payoff function for an American call.

    Parameters
    ----------
    K : float
        Strike price.

    Returns
    -------
    payoff : callable
        ``payoff(S) -> np.ndarray`` — element-wise ``max(S - K, 0)``.

    Notes
    -----
    By the early-exercise premium argument, it is never optimal to exercise
    an American call early on a non-dividend-paying stock.  The American call
    price therefore equals the European call price.  This payoff function is
    provided for completeness and for testing with dividend-paying underlyings.
    """
    def payoff(S: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(S - K, 0.0)
    return payoff
