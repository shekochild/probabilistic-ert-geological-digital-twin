
import numpy as np


def gaussian_log_likelihood(
    observed,
    predicted,
    noise_std,
    surrogate_std=None
):
    """
    Calculate the Gaussian log-likelihood of observed ERT data.

    Parameters
    ----------
    observed : array-like
        Noisy observed apparent resistivities (Ohm m).

    predicted : array-like
        GPR-predicted apparent resistivities (Ohm m).

    noise_std : array-like or float
        Standard deviation of measurement noise (Ohm m).

    surrogate_std : array-like or None
        Optional GPR predictive standard deviation (Ohm m).
        If supplied, its variance is added to measurement
        noise variance.

    Returns
    -------
    float
        Gaussian log-likelihood.
    """

    observed = np.asarray(observed, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    noise_std = np.asarray(noise_std, dtype=float)

    if observed.shape != predicted.shape:
        raise ValueError(
            "Observed and predicted data must have the same shape."
        )

    if not np.all(np.isfinite(observed)):
        raise ValueError("Observed data contain non-finite values.")

    if not np.all(np.isfinite(predicted)):
        raise ValueError("Predicted data contain non-finite values.")

    if np.any(noise_std <= 0):
        raise ValueError("Measurement noise must be positive.")

    variance = noise_std**2

    if surrogate_std is not None:
        surrogate_std = np.asarray(surrogate_std, dtype=float)

        if np.any(surrogate_std < 0):
            raise ValueError(
                "Surrogate uncertainty cannot be negative."
            )

        variance = variance + surrogate_std**2

    residual = observed - predicted

    log_likelihood = -0.5 * np.sum(
        residual**2 / variance
        + np.log(2.0 * np.pi * variance)
    )

    return float(log_likelihood)
