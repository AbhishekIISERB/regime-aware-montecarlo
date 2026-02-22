import numpy as np


def compute_var_es(final_prices, S0, confidence=0.95):
    returns = np.log(final_prices / S0)

    var_level = (1 - confidence) * 100
    VaR = np.percentile(returns, var_level)

    ES = returns[returns <= VaR].mean()

    return {
        "VaR": VaR,
        "Expected Shortfall": ES
    }