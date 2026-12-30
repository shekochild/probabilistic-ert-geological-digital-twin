
import numpy as np

from ..surrogates.gpr import predict_gpr
from .likelihood import gaussian_log_likelihood


# Parameter order: z0, alpha, rho1, rho2
PARAMETER_NAMES = ["z0", "alpha", "rho1", "rho2"]

PARAMETER_BOUNDS = np.array([
    [10.0, 25.0],    # Interface depth (m)
    [-10.0, 10.0],   # Interface dip (degrees)
    [100.0, 300.0],  # Upper-layer resistivity (Ohm m)
    [10.0, 80.0]     # Lower-layer resistivity (Ohm m)
])


def log_prior(theta, bounds=PARAMETER_BOUNDS):
    """
    Uniform prior within the geological parameter bounds.
    """

    theta = np.asarray(theta, dtype=float)

    if theta.shape != (4,):
        return -np.inf

    if not np.all(np.isfinite(theta)):
        return -np.inf

    if np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]):
        return -np.inf

    # Normalized uniform prior
    prior_volume = np.prod(bounds[:, 1] - bounds[:, 0])

    return float(-np.log(prior_volume))


def log_posterior(
    theta,
    gpr_model,
    observed,
    noise_std,
    bounds=PARAMETER_BOUNDS
):
    """
    Evaluate the log posterior probability of geological parameters.
    """

    prior = log_prior(theta, bounds)

    if not np.isfinite(prior):
        return -np.inf

    theta = np.asarray(theta, dtype=float).reshape(1, -1)

    predicted = predict_gpr(theta, gpr_model).reshape(-1)

    likelihood = gaussian_log_likelihood(
        observed=observed,
        predicted=predicted,
        noise_std=noise_std
    )

    return float(prior + likelihood)
