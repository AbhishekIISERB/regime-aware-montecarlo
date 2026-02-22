import numpy as np


def compute_annual_stats(log_returns):
    mu_daily = log_returns.mean()
    sigma_daily = log_returns.std()

    mu_annual = mu_daily * 252
    sigma_annual = sigma_daily * np.sqrt(252)

    return {
        "mu_daily": mu_daily,
        "sigma_daily": sigma_daily,
        "mu_annual": mu_annual,
        "sigma_annual": sigma_annual
    }


def rolling_volatility(log_returns, window=30):
    return log_returns.rolling(window).std() * np.sqrt(252)