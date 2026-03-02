import scipy.stats as stats
import numpy as np

def fit_student_t(returns):
    """
    Fits a Student-t distribution to the historical log returns.
    Returns the degrees of freedom (df), location (loc), and scale (scale).
    """
    # Exclude NaNs just in case
    returns = [r for r in returns if not np.isnan(r)]
    df, loc, scale = stats.t.fit(returns)
    return {"df": df, "loc": loc, "scale": scale}

def simulate_student_t_shocks(df, size=1):
    """
    Simulates standardized discrete Student-t shocks.
    """
    return np.random.standard_t(df, size=size)
