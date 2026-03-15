import pandas as pd
import numpy as np
import statsmodels.api as sm

def fit_markov_regime_model(returns):
    """
    Fits a 2-state Markov Switching Model to predict volatility regimes.
    State 0/1 are classified into Low-Volatility and High-Volatility based on their modeled variance.
    """
    # Fit the Markov Regression model
    mod = sm.tsa.MarkovRegression(returns, k_regimes=2, trend='c', switching_variance=True)
    res = mod.fit()

    params = res.params
    sigma2_0 = params.get('sigma2[0]')
    sigma2_1 = params.get('sigma2[1]')

    # 0 = Low Volatility, 1 = High Volatility
    if sigma2_0 > sigma2_1:
        # Regime 0 is actually High Vol, Regime 1 is Low Vol
        high_vol_regime_idx = 0
        low_vol_regime_idx = 1
        
        # Transition probabilities mapping
        # p_low_low = p[1->1] = 1 - p[1->0]
        # p_high_high = p[0->0]
        p_low_low = 1.0 - params.get('p[1->0]')
        p_high_high = params.get('p[0->0]')
        p_low_high = params.get('p[1->0]')
        p_high_low = 1.0 - params.get('p[0->0]')

    else:
        # Regime 0 is Low Vol, Regime 1 is High Vol
        high_vol_regime_idx = 1
        low_vol_regime_idx = 0
        
        # Transition probabilities mapping
        # p_low_low = p[0->0]
        # p_high_high = p[1->1] = 1 - p[1->0]
        p_low_low = params.get('p[0->0]')
        p_high_high = 1.0 - params.get('p[1->0]')
        p_low_high = 1.0 - params.get('p[0->0]')
        p_high_low = params.get('p[1->0]')

    # Construct standard transition matrix:
    # [ [P(L|L), P(H|L)],
    #   [P(L|H), P(H|H)] ]
    transition_matrix = pd.DataFrame(
        [[p_low_low, p_low_high], 
         [p_high_low, p_high_high]],
        index=['From Low-Vol', 'From High-Vol'],
        columns=['To Low-Vol', 'To High-Vol']
    )
    
    # Smoothed probabilities of being in High vs Low vol
    low_vol_prob = res.smoothed_marginal_probabilities[low_vol_regime_idx]
    high_vol_prob = res.smoothed_marginal_probabilities[high_vol_regime_idx]
    
    # Inferred regime discrete states (0 = Low, 1 = High)
    inferred_regimes = (high_vol_prob > 0.5).astype(int)
    
    # Get regime-specific mu and sigma
    mu_low = params.get(f'const[{low_vol_regime_idx}]')
    mu_high = params.get(f'const[{high_vol_regime_idx}]')
    
    # Needs to be annualized typically for Monte Carlo, but keep daily here
    # Volatility is sqrt of variance
    sigma_low = np.sqrt(params.get(f'sigma2[{low_vol_regime_idx}]'))
    sigma_high = np.sqrt(params.get(f'sigma2[{high_vol_regime_idx}]'))

    return {
        "regime": inferred_regimes,
        "high_vol_prob": high_vol_prob,
        "low_vol_prob": low_vol_prob,
        "transition_matrix": transition_matrix,
        "model_result": res,
        "mu_low": mu_low,
        "sigma_low": sigma_low,
        "mu_high": mu_high,
        "sigma_high": sigma_high
    }

def compute_drawdowns(returns):
    """
    Computes a drawdown series from a series of log returns.
    """
    cum_ret = np.exp(returns.cumsum())
    running_max = np.maximum.accumulate(cum_ret)
    drawdowns = (cum_ret - running_max) / running_max
    return drawdowns

def regime_stats(returns, regime):
    """
    Computes regime-wise statistics containing:
    - Annualized Mean
    - Annualized Volatility
    - Max Drawdown during the regime
    """
    drawdowns = compute_drawdowns(returns)
    
    stats = []
    regime_names = {0: 'Low-Volatility', 1: 'High-Volatility'}
    
    for state, name in regime_names.items():
        mask = (regime == state)
        if mask.sum() == 0:
            continue
            
        state_returns = returns[mask]
        state_drawdowns = drawdowns[mask]
        
        # Annualized values
        mean_ann = state_returns.mean() * 252
        vol_ann = state_returns.std() * np.sqrt(252)
        max_dd = state_drawdowns.min() * 100 # percentage
        
        stats.append({
            "Regime": name,
            "Days in Regime": mask.sum(),
            "Mean (Ann.)": f"{mean_ann:.4f}",
            "Volatility (Ann.)": f"{vol_ann:.4f}",
            "Max Drawdown": f"{max_dd:.2f}%"
        })
        
    return pd.DataFrame(stats)
