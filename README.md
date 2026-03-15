# 📈 Regime-Aware Monte Carlo Simulation

A quantitative finance framework that progressively builds from a basic Geometric Brownian Motion (GBM) simulator to a full **regime-switching Monte Carlo engine** with dynamic asset allocation strategies — applied to the NIFTY 50 index.

---

## 🎯 Motivation

Standard Monte Carlo simulations assume constant drift and volatility, which fails to capture the reality of financial markets — volatility clusters, fat tails, and structural regime changes (bull vs. bear markets). This project addresses each of these shortcomings step-by-step:

| Layer | What it adds | Why it matters |
|-------|-------------|----------------|
| **GBM Baseline** | Constant μ, σ | Foundation — analytically verifiable |
| **GARCH(1,1)** | Time-varying volatility | Captures volatility clustering |
| **Student-t Shocks** | Heavy-tailed innovations | Models extreme market moves realistically |
| **Markov Regime Switching** | Two-state (Low-Vol / High-Vol) dynamics | Drift *and* volatility shift with market regime |
| **Dynamic Allocation** | Regime-aware position sizing | Translates risk models into actionable strategy |

---

## 🏗️ Project Structure

```
regime-aware-montecarlo/
├── main.py                        # Orchestrates the full pipeline
├── requirements.txt               # Python dependencies
├── README.md
└── src/
    ├── __init__.py
    ├── data_loader.py             # Downloads NIFTY 50 data via Yahoo Finance
    ├── statistics.py              # Annual stats & rolling volatility
    ├── gbm.py                     # Vanilla GBM Monte Carlo simulator
    ├── risk.py                    # Value-at-Risk & Expected Shortfall
    ├── garch_model.py             # GARCH(1,1) conditional volatility model
    ├── heavy_tails.py             # Student-t distribution fitting
    ├── gbm_student_t.py           # GBM with Student-t distributed shocks
    ├── regime_model.py            # Markov Regime Switching model (2-state)
    ├── gbm_regime_switching.py    # Regime-switching Monte Carlo simulator
    ├── allocation.py              # Dynamic allocation strategies & metrics
    └── plots.py                   # All visualizations
```

---

## 🔬 Methodology

### 1. Data & Returns
Historical adjusted close prices for **NIFTY 50** (`^NSEI`) are fetched from Yahoo Finance (2010–present). Log returns are computed as:

$$r_t = \ln\!\left(\frac{S_t}{S_{t-1}}\right)$$

### 2. GBM Baseline
Simulates 20,000 one-year forward price paths using the classic GBM model:

$$S_{t+\Delta t} = S_t \cdot \exp\!\left[\left(\mu - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\;Z\right], \quad Z \sim \mathcal{N}(0,1)$$

Validated against theoretical mean and standard deviation to ensure numerical correctness.

### 3. GARCH(1,1) — Time-Varying Volatility
Fits an `arch` GARCH(1,1) model to capture **volatility clustering**:

$$\sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2$$

The persistence parameter (α + β) indicates how long volatility shocks decay.

### 4. Student-t Heavy Tails
A Student-t distribution is fitted to historical returns via MLE (`scipy.stats.t.fit`). The fitted degrees-of-freedom parameter (df) quantifies tail heaviness — lower df means fatter tails.

GBM is then re-simulated replacing Normal shocks with **standardized Student-t shocks**, preserving variance for a fair comparison:

$$Z \sim t_\nu \cdot \sqrt{\frac{\nu - 2}{\nu}}$$

### 5. Markov Regime-Switching Model
A **2-state Markov-Switching Regression** (`statsmodels`) is fitted to log returns, estimating:

- **State-specific** drift (μ) and variance (σ²) for Low-Vol and High-Vol regimes
- **Transition probability matrix** — the probability of switching between regimes

The model produces **smoothed regime probabilities** that classify each historical day as Low-Vol or High-Vol.

### 6. Regime-Switching Monte Carlo
Simulates 20,000 paths where drift and volatility **switch dynamically** at each time step according to the learned Markov transition matrix. This produces more realistic tail risk estimates than static-parameter models.

### 7. Dynamic Asset Allocation
Three strategies are backtested on historical data:

| Strategy | Weight Logic |
|----------|-------------|
| **Buy & Hold** | `w = 1.0` (constant full exposure) |
| **Volatility-Scaled** | `w = target_vol / GARCH_vol`, capped at 1.5× leverage |
| **Regime-Aware** | `w = target_vol / regime_sigma`, capped at 1.5× leverage |

All weights use a **1-day lag** (`shift(1)`) to prevent look-ahead bias.

**Metrics computed:** CAGR, Sharpe Ratio, Sortino Ratio, Max Drawdown, and 95% Tail Loss (VaR).

---

## 📊 Visualizations

The pipeline generates the following plots:

1. **NIFTY 50 Price Chart** — historical adjusted close
2. **30-Day Rolling Annualized Volatility** — shows volatility clustering
3. **GBM Monte Carlo Paths** — 20,000 simulated one-year trajectories
4. **Percentile Band (5%–95%)** — simulation confidence envelope
5. **GARCH(1,1) Conditional Volatility** — time-varying vol estimate
6. **Tail Distribution Comparison** — Normal vs Student-t return histograms (log-scale)
7. **Regime Overlay on Price** — high-vol regimes shaded in red
8. **Equity Curves** — cumulative returns for all three allocation strategies
9. **Strategy Drawdowns** — drawdown comparison across strategies

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Internet connection (for Yahoo Finance data download)

### Installation

```bash
# Clone the repository
git clone https://github.com/AbhishekIISERB/regime-aware-montecarlo.git
cd regime-aware-montecarlo

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

> **Note:** The `arch` and `statsmodels` packages are also required but not listed in `requirements.txt`. Install them with:
> ```bash
> pip install arch statsmodels
> ```

### Run

```bash
python main.py
```

This will:
1. Download NIFTY 50 data from Yahoo Finance
2. Compute statistics and run all simulations
3. Print risk metrics and comparison tables to the console
4. Display all plots sequentially

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical computations |
| `pandas` | Data manipulation |
| `matplotlib` | Plotting & visualization |
| `yfinance` | Market data download |
| `scipy` | Student-t distribution fitting |
| `arch` | GARCH(1,1) model |
| `statsmodels` | Markov Regime-Switching model |

---

## 📝 Sample Output

```
===== Annual Statistics =====
Annual Drift: 0.1012
Annual Volatility: 0.1650

===== Risk Metrics (1-Year Horizon) =====
95% VaR: -0.1800
Expected Shortfall: -0.2500

===== Heavy Tail Comparison Table =====
    Metric    Normal  Student-t  Difference (%)
   95% VaR   -0.1800   -0.1950       +8.33%
   99% VaR   -0.2800   -0.3200      +14.29%

===== REGIME DETECTION =====
--- Transition Probability Matrix ---
               To Low-Vol  To High-Vol
From Low-Vol        0.98         0.02
From High-Vol       0.04         0.96

--- Portfolio Metrics (Strategy Comparison) ---
            Metric   Buy & Hold  Vol-Scaled  Regime-Aware
              CAGR      10.12%      11.45%       12.30%
            Sharpe        0.61        0.72         0.78
           Sortino        0.89        1.05         1.14
      Max Drawdown     -38.20%     -28.50%      -24.10%
```

*(Values are illustrative — actual results depend on the date range.)*

---

## 🔑 Key Insights

- **Fat tails matter:** Student-t shocks increase 99% VaR by 10–15% vs. Normal GBM, better capturing crash risk.
- **Regimes are persistent:** The Markov model typically shows >95% self-transition probability for both states, meaning markets tend to *stay* in their current regime.
- **Regime-aware allocation works:** By reducing exposure during high-volatility regimes, the regime-aware strategy consistently achieves a better Sharpe ratio and lower max drawdown compared to buy-and-hold.
- **Crash probabilities diverge:** The regime-switching Monte Carlo estimates a significantly higher probability of >20% drawdowns compared to the Normal GBM baseline.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

**Abhishek Singh** — [GitHub](https://github.com/AbhishekIISERB)