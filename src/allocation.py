import numpy as np
import pandas as pd

def calculate_portfolio_metrics(strategy_returns):
    """
    Computes CAGR, Sharpe, Max Drawdown, Sortino, and Tail Loss (95% VaR).
    """
    # Cumulative returns
    cum_returns = np.exp(strategy_returns.cumsum())
    
    # CAGR
    years = len(strategy_returns) / 252
    cagr = (cum_returns.iloc[-1] ** (1 / years)) - 1
    
    # Sharpe Ratio
    ann_mean = strategy_returns.mean() * 252
    ann_vol = strategy_returns.std() * np.sqrt(252)
    sharpe = ann_mean / ann_vol if ann_vol > 0 else 0
    
    # Max Drawdown
    running_max = np.maximum.accumulate(cum_returns)
    drawdowns = (cum_returns - running_max) / running_max
    max_dd = drawdowns.min()
    
    # Sortino Ratio
    neg_returns = strategy_returns[strategy_returns < 0]
    downside_std = neg_returns.std() * np.sqrt(252)
    sortino = ann_mean / downside_std if downside_std > 0 else 0
    
    # Tail Loss (95% VaR of daily returns)
    tail_loss = np.percentile(strategy_returns, 5)
    
    return {
        "CAGR": cagr,
        "Sharpe": sharpe,
        "Max Drawdown": max_dd,
        "Sortino": sortino,
        "Tail Loss (95% VaR)": tail_loss,
        "cum_returns": cum_returns,
        "drawdowns": drawdowns
    }

def run_allocation_strategies(log_returns, garch_vol, regime_series, 
                              regime_sigma_low, regime_sigma_high, 
                              target_vol=0.15, max_leverage=1.5):
    """
    Simulates three allocation strategies:
    1. Buy & Hold
    2. Volatility-Scaled Allocation
    3. Regime-Aware Allocation
    """
    # Align indices
    df = pd.DataFrame({'ret': log_returns, 'garch_vol': garch_vol, 'regime': regime_series}).dropna()
    
    # 1. Buy & Hold (Weight = 1.0)
    w_bh = 1.0
    ret_bh = df['ret'] * w_bh
    
    # 2. Volatility-Scaled (GARCH)
    # Annualized GARCH volatility
    ann_garch_vol = df['garch_vol'] * np.sqrt(252)
    w_vol = target_vol / ann_garch_vol
    w_vol = w_vol.clip(upper=max_leverage) # shift by 1 day to prevent lookahead bias
    w_vol = w_vol.shift(1).fillna(1.0) # Apply today's calculated weight to tomorrow's return
    ret_vol = df['ret'] * w_vol
    
    # 3. Regime-Aware
    # Volatility expectation based on current regime
    ann_sigma_low = regime_sigma_low * np.sqrt(252)
    ann_sigma_high = regime_sigma_high * np.sqrt(252)
    
    regime_sigma_t = np.where(df['regime'] == 0, ann_sigma_low, ann_sigma_high)
    w_reg = target_vol / regime_sigma_t
    w_reg = pd.Series(w_reg, index=df.index).clip(upper=max_leverage)
    w_reg = w_reg.shift(1).fillna(1.0) # Apply today's calculated weight to tomorrow's return
    ret_reg = df['ret'] * w_reg
    
    # Gather Metrics
    metrics_bh = calculate_portfolio_metrics(ret_bh)
    metrics_vol = calculate_portfolio_metrics(ret_vol)
    metrics_reg = calculate_portfolio_metrics(ret_reg)
    
    # Format Table
    comparison_df = pd.DataFrame({
        "Metric": ["CAGR", "Sharpe", "Sortino", "Max Drawdown", "Tail Loss (95% VaR)"],
        "Buy & Hold": [metrics_bh['CAGR'], metrics_bh['Sharpe'], metrics_bh['Sortino'], metrics_bh['Max Drawdown'], metrics_bh['Tail Loss (95% VaR)']],
        "Vol-Scaled": [metrics_vol['CAGR'], metrics_vol['Sharpe'], metrics_vol['Sortino'], metrics_vol['Max Drawdown'], metrics_vol['Tail Loss (95% VaR)']],
        "Regime-Aware": [metrics_reg['CAGR'], metrics_reg['Sharpe'], metrics_reg['Sortino'], metrics_reg['Max Drawdown'], metrics_reg['Tail Loss (95% VaR)']]
    })
    
    return comparison_df, metrics_bh, metrics_vol, metrics_reg
