# Regime-Aware Monte Carlo Simulation (Day 1 – GBM Baseline)

## Objective
Build and validate a Geometric Brownian Motion (GBM) Monte Carlo framework for NIFTY 50 and verify numerical correctness against theoretical results.

---

## Data
- Source: Yahoo Finance (^NSEI)
- Period: 2010–Present
- Frequency: Daily

---

## Methodology

1. Compute log returns:
   r_t = log(S_t / S_{t-1})

2. Estimate:
   - Annual drift (μ)
   - Annual volatility (σ)

3. Simulate 1-year forward price paths using GBM:

   S_{t+Δt} = S_t * exp((μ - 0.5σ²)Δt + σ√Δt Z)

4. Validate:
   - Mean convergence
   - Volatility scaling
   - Log-return distribution
   - 95% VaR
   - Expected Shortfall

---

## Key Results

- Annual Drift ≈ 10.1%
- Annual Volatility ≈ 16.5%
- 1-Year 95% VaR ≈ -18%
- Expected Shortfall ≈ -25%

Monte Carlo outputs match theoretical expectations.

---

## Next Steps
- Introduce GARCH(1,1) for time-varying volatility
- Regime-switching Monte Carlo
- Volatility-scaled allocation