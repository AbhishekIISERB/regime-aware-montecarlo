import numpy as np
from src.data_loader import load_data
from src.statistics import compute_annual_stats, rolling_volatility
from src.gbm import simulate_gbm
from src.risk import compute_var_es
from src.plots import plot_price, plot_rolling_vol, plot_monte_carlo, plot_percentile_band,plot_garch_vol
from src.garch_model import fit_garch


def main():

    # 1. Load Data
    data = load_data("^NSEI", start="2010-01-01")

    # 2. Compute Statistics
    stats = compute_annual_stats(data['log_return'])

    print("\n===== Annual Statistics =====")
    print(f"Annual Drift: {stats['mu_annual']:.4f}")
    print(f"Annual Volatility: {stats['sigma_annual']:.4f}")

    # 3. Rolling Volatility
    vol = rolling_volatility(data['log_return'])

    S0 = data['price'].iloc[-1]

    # 4. Simulate GBM
    paths = simulate_gbm(
    S0=S0,
    mu=stats['mu_annual'],      # ← change here
    sigma=stats['sigma_annual'],# ← and here
    T=1,
    N=252,
    num_paths=20000
    )
    

    print("\n===== VERIFICATION CHECKS =====")

        # Theoretical expected price
    theoretical_mean = S0 * np.exp(stats['mu_daily'] * 252)
    simulated_mean = np.mean(paths[-1])

    print("Theoretical Mean:", theoretical_mean)
    print("Simulated Mean:", simulated_mean)

    # Return distribution check
    final_returns = np.log(paths[-1] / S0)

    print("Simulated return mean:", final_returns.mean())
    print("Simulated return std:", final_returns.std())

    correct_log_mean = stats['mu_annual'] - 0.5 * stats['sigma_annual']**2
    print("Expected log-return mean:", correct_log_mean)
    print("Expected return std:", stats['sigma_daily'] * np.sqrt(252))

    # 5. Risk Metrics
    risk = compute_var_es(paths[-1], S0)

    print("\n===== Risk Metrics (1-Year Horizon) =====")
    print(f"95% VaR: {risk['VaR']:.4f}")
    print(f"Expected Shortfall: {risk['Expected Shortfall']:.4f}")

    # 6. Plots
    plot_price(data['price'])
    plot_rolling_vol(vol)
    plot_monte_carlo(paths)
    plot_percentile_band(paths)
    

    garch_results = fit_garch(data['log_return'])

    print("\n===== GARCH Parameters =====")
    print("Omega:", garch_results["omega"])
    print("Alpha:", garch_results["alpha"])
    print("Beta:", garch_results["beta"])
    print("Alpha + Beta:", garch_results["alpha"] + garch_results["beta"])
    plot_garch_vol(garch_results["conditional_vol"])

if __name__ == "__main__":
    main()