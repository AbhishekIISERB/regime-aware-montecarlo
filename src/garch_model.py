import numpy as np
from arch import arch_model


def fit_garch(log_returns):
    model = arch_model(
        log_returns * 100,  # scale for stability
        vol='Garch',
        p=1,
        q=1,
        dist='normal'
    )

    res = model.fit(disp='off')

    params = res.params

    omega = params['omega']
    alpha = params['alpha[1]']
    beta = params['beta[1]']

    cond_vol = res.conditional_volatility / 100  # rescale

    return {
        "model": res,
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "conditional_vol": cond_vol
    }