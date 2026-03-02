import matplotlib.pyplot as plt
import numpy as np


def plot_price(price_series):
    plt.figure(figsize=(10, 5))
    plt.plot(price_series)
    plt.title("NIFTY 50 Price")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.show()


def plot_rolling_vol(vol_series):
    plt.figure(figsize=(10, 5))
    plt.plot(vol_series)
    plt.title("30-Day Rolling Annualized Volatility")
    plt.xlabel("Date")
    plt.ylabel("Volatility")
    plt.tight_layout()
    plt.show()


def plot_monte_carlo(paths):
    plt.figure(figsize=(10, 6))
    plt.plot(paths)
    plt.title("GBM Monte Carlo Simulation (1-Year)")
    plt.xlabel("Days")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.show()


def plot_percentile_band(paths):
    percentiles = np.percentile(paths, [5, 50, 95], axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(percentiles[1], label="Median")
    plt.fill_between(range(len(percentiles[1])),
                     percentiles[0],
                     percentiles[2],
                     alpha=0.3)
    plt.title("GBM Simulation with 5%-95% Band")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_garch_vol(cond_vol):
    plt.figure(figsize=(10,5))
    plt.plot(cond_vol)
    plt.title("GARCH(1,1) Conditional Volatility")
    plt.show()

def plot_tail_comparison(normal_returns, t_returns):
    plt.figure(figsize=(10, 6))
    
    # Plotting histogram
    plt.hist(normal_returns, bins=100, density=True, alpha=0.5, label='Normal GBM', color='blue')
    plt.hist(t_returns, bins=100, density=True, alpha=0.5, label='Student-t GBM', color='red')
    
    # Focus on the left tail
    p5 = np.percentile(normal_returns, 5)
    plt.axvline(p5, color='blue', linestyle='dashed', linewidth=1.5, label='Normal 95% VaR')
    
    p5_t = np.percentile(t_returns, 5)
    plt.axvline(p5_t, color='red', linestyle='dashed', linewidth=1.5, label='Student-t 95% VaR')
    
    plt.yscale('log') # Log scale helps significantly to visualize tails
    
    plt.title('Tail Distribution Comparison (Log Scale): Normal vs Student-t')
    plt.xlabel('Simulated Log Returns')
    plt.ylabel('Log Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()