import numpy as np


def american_put_payoff(K):
    def payoff(S):
        return np.maximum(K - S, 0.0)
    return payoff


def american_call_payoff(K):
    def payoff(S):
        return np.maximum(S - K, 0.0)
    return payoff
