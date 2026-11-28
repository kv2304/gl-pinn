import numpy as np


def make_data(xi, n, noise, rng, L=10.0):
    """Sample the exact GL order parameter tanh(x/(√2ξ)) at n random points with Gaussian noise"""
    x = np.sort(rng.uniform(0, L, n))
    psi = np.tanh(x / (np.sqrt(2) * xi)) 
    psi = psi + rng.normal(0, noise, size=n)
    return x, psi
