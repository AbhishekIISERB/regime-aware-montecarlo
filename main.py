import numpy as np
from src.data_loader import load_data
from src.statistics import compute_annual_stats, rolling_volatility
from src.gbm import simulate_gbm
from src.risk import compute_var_es
from src.plots import plot_price, plot_rolling_vol, plot_monte_carlo, plot_percentile_band,plot_garch_vol, plot_tail_comparison
from src.garch_model import fit_garch
from src.heavy_tails import fit_student_t
from src.gbm_student_t import simulate_gbm_student_t
import pandas as pd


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

    # 8. Fit Student-t
    print("\n===== Student-t Fit =====")
    t_fit_results = fit_student_t(data['log_return'].dropna())
    df = t_fit_results['df']
    print(f"Fitted Degrees of Freedom (df): {df:.4f}")

    # 9. Simulate GBM with Student-t
    t_paths = simulate_gbm_student_t(
        S0=S0,
        mu=stats['mu_annual'],
        sigma=stats['sigma_annual'],
        df=df,
        T=1,
        N=252,
        num_paths=20000
    )

    t_returns = np.log(t_paths[-1] / S0)
    normal_returns = final_returns

    # Compare VaR and ES
    def calc_var_es(returns):
        var95 = np.percentile(returns, 5)
        var99 = np.percentile(returns, 1)
        es95 = returns[returns <= var95].mean()
        es99 = returns[returns <= var99].mean()
        return var95, var99, es95, es99
    
    n_v95, n_v99, n_es95, n_es99 = calc_var_es(normal_returns)
    t_v95, t_v99, t_es95, t_es99 = calc_var_es(t_returns)

    print("\n===== Heavy Tail Comparison Table =====")
    comparison_df = pd.DataFrame({
        "Metric": ["95% VaR", "99% VaR", "95% Expected Shortfall"],
        "Normal": [n_v95, n_v99, n_es95],
        "Student-t": [t_v95, t_v99, t_es95],
        "Difference (%)": [(t_v95/n_v95 - 1)*100, (t_v99/n_v99 - 1)*100, (t_es95/n_es95 - 1)*100]
    })
    
    # Format properties for display
    comparison_df["Normal"] = comparison_df["Normal"].apply(lambda x: f"{x:.4f}")
    comparison_df["Student-t"] = comparison_df["Student-t"].apply(lambda x: f"{x:.4f}")
    comparison_df["Difference (%)"] = comparison_df["Difference (%)"].apply(lambda x: f"{x:+.2f}%")
    
    print(comparison_df.to_string(index=False))

    # Deliverable 1: Tail Distribution plot
    plot_tail_comparison(normal_returns, t_returns)


if __name__ == "__main__":
    main()