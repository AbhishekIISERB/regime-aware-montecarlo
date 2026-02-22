import numpy as np


def simulate_gbm(S0, mu, sigma, T=1, N=252, num_paths=1000, seed=42):
    np.random.seed(seed)

    dt = T / N
    paths = np.zeros((N, num_paths))
    paths[0] = S0

    for t in range(1, N):
        Z = np.random.standard_normal(num_paths)
        paths[t] = paths[t-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )

    return paths