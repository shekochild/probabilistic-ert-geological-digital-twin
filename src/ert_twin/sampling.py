import numpy as np
from scipy.stats import qmc


def generate_lhs_samples(parameter_ranges, n_samples=120, seed=42):
    """
    Generate Latin Hypercube samples within the specified
    physical parameter ranges.

    Parameters
    ----------
    parameter_ranges : dict
        Parameter names and their (minimum, maximum) values.
    n_samples : int
        Number of samples to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    samples_lhs : numpy.ndarray
        Scaled samples in physical parameter units.
    """

    parameter_names = ["z0", "alpha", "rho1", "rho2"]

    lower_bounds = np.array([
        parameter_ranges[name][0] for name in parameter_names
    ])

    upper_bounds = np.array([
        parameter_ranges[name][1] for name in parameter_names
    ])

    sampler = qmc.LatinHypercube(
        d=len(parameter_names),
        seed=seed
    )

    samples_normalized = sampler.random(n=n_samples)

    samples_lhs = qmc.scale(
        samples_normalized,
        lower_bounds,
        upper_bounds
    )

    return samples_lhs