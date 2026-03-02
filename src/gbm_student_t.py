import numpy as np

def simulate_gbm_student_t(S0, mu, sigma, df, T=1, N=252, num_paths=1000, seed=42):
    """
    Simulate Asset Paths using GBM but with Student-t shocks.
    This introduces 'heavy tails' representing extreme market moves.
    """
    np.random.seed(seed)
    
    dt = T / N
    paths = np.zeros((N, num_paths))
    paths[0] = S0
    
    # Scale factor for standardizing the variance of the t-distribution 
    # to match the normal distribution when df > 2, 
    # ensuring the "normal" volatility is conserved for a fair comparison.
    # Variance of standard_t is df / (df - 2)
    std_scale = np.sqrt((df - 2) / df) if df > 2 else 1.0

    for t in range(1, N):
        # Generate raw t-distributed variables and standardize them
        Z = np.random.standard_t(df, size=num_paths) * std_scale
        
        # We still use the original normal GBM drift
        paths[t] = paths[t-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )
        
    return paths
