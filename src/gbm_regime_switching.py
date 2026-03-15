import numpy as np

def simulate_regime_switching_gbm(S0, mu_low, sigma_low, mu_high, sigma_high, 
                                  transition_matrix, current_state=0, 
                                  T=1, N=252, num_paths=10000, seed=42):
    """
    Simulates Monte Carlo paths where the drift (mu) and volatility (sigma) 
    can randomly switch between two sets of parameters (Low Vol vs High Vol)
    based on a Markov Transition Matrix.
    
    current_state: 0 for Low-Vol, 1 for High-Vol
    """
    np.random.seed(seed)
    
    dt = T / N
    paths = np.zeros((N, num_paths))
    paths[0] = S0
    
    states = np.full(num_paths, current_state)
    
    # Extract probabilities
    p00 = transition_matrix.loc['From Low-Vol', 'To Low-Vol']
    p11 = transition_matrix.loc['From High-Vol', 'To High-Vol']
    
    # Pre-annualize the daily Markov parameters
    mu_ann_low, sigma_ann_low = mu_low * 252, sigma_low * np.sqrt(252)
    mu_ann_high, sigma_ann_high = mu_high * 252, sigma_high * np.sqrt(252)

    for t in range(1, N):
        random_probs = np.random.rand(num_paths)
        
        in_state_0 = states == 0
        in_state_1 = states == 1
        
        # State transitions
        # From State 0: Stay in 0 if random < p00, else switch to 1
        # From State 1: Stay in 1 if random < p11, else switch to 0
        states[in_state_0] = np.where(random_probs[in_state_0] < p00, 0, 1)
        states[in_state_1] = np.where(random_probs[in_state_1] < p11, 1, 0)
        
        # Assign current drift and diffusion parameters
        mu_t = np.where(states == 0, mu_ann_low, mu_ann_high)
        sigma_t = np.where(states == 0, sigma_ann_low, sigma_ann_high)
        
        # Geometic Brownian Motion Step
        Z = np.random.standard_normal(num_paths)
        paths[t] = paths[t-1] * np.exp(
            (mu_t - 0.5 * sigma_t**2) * dt + sigma_t * np.sqrt(dt) * Z
        )
        
    return paths

