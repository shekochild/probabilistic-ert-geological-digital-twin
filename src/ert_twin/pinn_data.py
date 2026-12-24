
import numpy as np


def extract_k_resolved_fields(
    sub_solutions,
    k_values,
    k_weights,
    n_sources,
    n_nodes
):
    """
    Extract individual 2.5D potential fields from pyGIMLi.

    Parameters
    ----------
    sub_solutions : pg.Matrix
        Matrix containing individual wavenumber solutions.
    k_values : array-like
        Fourier wavenumbers.
    k_weights : array-like
        Corresponding integration weights.
    n_sources : int
        Number of current-source patterns.
    n_nodes : int
        Number of mesh nodes.

    Returns
    -------
    dict
        Validated k-resolved potential fields and integration data.
    """

    V_k = np.asarray(sub_solutions)
    k_values = np.asarray(k_values, dtype=float)
    k_weights = np.asarray(k_weights, dtype=float)

    n_k = len(k_values)

    expected_shape = (n_k * n_sources, n_nodes)

    if V_k.shape != expected_shape:
        raise ValueError(
            f"Expected V_k shape {expected_shape}, "
            f"but received {V_k.shape}."
        )

    if len(k_weights) != n_k:
        raise ValueError("Wavenumber and weight counts do not match.")

    if not np.isfinite(V_k).all():
        raise ValueError("Potential fields contain non-finite values.")

    if not np.isfinite(k_values).all():
        raise ValueError("Wavenumbers contain non-finite values.")

    if not np.isfinite(k_weights).all():
        raise ValueError("Integration weights contain non-finite values.")

    V_k = V_k.reshape(n_k, n_sources, n_nodes)

    return {
        "V_k": V_k,
        "k_values": k_values,
        "k_weights": k_weights,
        "n_wavenumbers": n_k,
        "n_sources": n_sources,
        "n_nodes": n_nodes
    }


def reconstruct_integrated_fields(fields):
    """
    Reconstruct physical 2.5D potentials by wavenumber integration.
    """

    V_k = fields["V_k"]
    weights = fields["k_weights"]

    return np.sum(
        weights[:, None, None] * V_k,
        axis=0
    )


def create_dipole_fields(fields, source_a, source_b):
    """
    Construct k-resolved dipole potential fields.

    Parameters
    ----------
    fields : dict
        Output from extract_k_resolved_fields().
    source_a : array-like
        Current electrode A indices.
    source_b : array-like
        Current electrode B indices.

    Returns
    -------
    numpy.ndarray
        Dipole fields with shape (n_wavenumbers,
        n_measurements, n_nodes).
    """

    V_k = fields["V_k"]

    source_a = np.asarray(source_a, dtype=int)
    source_b = np.asarray(source_b, dtype=int)

    if source_a.shape != source_b.shape:
        raise ValueError("Source A and B arrays must have equal shapes.")

    n_sources = fields["n_sources"]

    if np.any(source_a < 0) or np.any(source_a >= n_sources):
        raise IndexError("Source A contains invalid indices.")

    if np.any(source_b < 0) or np.any(source_b >= n_sources):
        raise IndexError("Source B contains invalid indices.")

    dipole_fields = (
        V_k[:, source_a, :] - V_k[:, source_b, :]
    )

    if not np.isfinite(dipole_fields).all():
        raise ValueError("Dipole fields contain non-finite values.")

    return dipole_fields


def create_pinn_training_data(
    dipole_fields,
    node_positions,
    electrode_positions,
    source_a,
    source_b,
    k_values
):
    """
    Create training arrays for the 2.5D ERT PINN.

    Returns
    -------
    X : numpy.ndarray
        Inputs: [x, y, x_A, x_B, k].
    Y : numpy.ndarray
        Target: k-resolved dipole potential.
    """

    node_positions = np.asarray(node_positions, dtype=float)
    electrode_positions = np.asarray(
        electrode_positions, dtype=float
    )
    source_a = np.asarray(source_a, dtype=int)
    source_b = np.asarray(source_b, dtype=int)
    k_values = np.asarray(k_values, dtype=float)

    n_k, n_measurements, n_nodes = dipole_fields.shape

    if node_positions.shape[0] != n_nodes:
        raise ValueError("Mesh-node count does not match dipole fields.")

    if len(source_a) != n_measurements:
        raise ValueError("Source count does not match measurements.")

    if len(source_b) != n_measurements:
        raise ValueError("Source count does not match measurements.")

    if len(k_values) != n_k:
        raise ValueError("Wavenumber count does not match dipole fields.")

    if not np.isfinite(dipole_fields).all():
        raise ValueError("Dipole fields contain non-finite values.")

    coordinates = node_positions[:, :2]

    x = coordinates[:, 0]
    y = coordinates[:, 1]

    x_A = electrode_positions[source_a, 0]
    x_B = electrode_positions[source_b, 0]

    X = np.empty(
        (n_k * n_measurements * n_nodes, 5),
        dtype=float
    )

    Y = np.empty(
        (n_k * n_measurements * n_nodes, 1),
        dtype=float
    )

    row = 0

    for j in range(n_k):
        for m in range(n_measurements):

            start = row
            end = row + n_nodes

            X[start:end, 0] = x
            X[start:end, 1] = y
            X[start:end, 2] = x_A[m]
            X[start:end, 3] = x_B[m]
            X[start:end, 4] = k_values[j]

            Y[start:end, 0] = dipole_fields[j, m, :]

            row = end

    return X, Y



def fit_pinn_scalers(X, Y):
    """
    Fit normalization parameters for PINN inputs and targets.

    The wavenumber is log-transformed before standardization.

    Returns
    -------
    dict
        Parameters required to transform and inverse-transform data.
    """

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    if X.ndim != 2 or X.shape[1] != 5:
        raise ValueError("X must have five input features.")

    if Y.ndim != 2 or Y.shape[1] != 1:
        raise ValueError("Y must have one target column.")

    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Inputs and targets must be finite.")

    if np.any(X[:, 4] <= 0):
        raise ValueError("Wavenumbers must be positive.")

    X_transformed = X.copy()
    X_transformed[:, 4] = np.log10(X[:, 4])

    X_mean = X_transformed.mean(axis=0)
    X_std = X_transformed.std(axis=0)

    Y_mean = Y.mean(axis=0)
    Y_std = Y.std(axis=0)

    if np.any(X_std == 0) or np.any(Y_std == 0):
        raise ValueError("Cannot normalize a constant feature or target.")

    return {
        "X_mean": X_mean,
        "X_std": X_std,
        "Y_mean": Y_mean,
        "Y_std": Y_std
    }


def transform_pinn_data(X, Y, scalers):
    """
    Normalize PINN inputs and targets using fitted scalers.
    """

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    X_transformed = X.copy()
    X_transformed[:, 4] = np.log10(X[:, 4])

    X_normalized = (
        X_transformed - scalers["X_mean"]
    ) / scalers["X_std"]

    Y_normalized = (
        Y - scalers["Y_mean"]
    ) / scalers["Y_std"]

    return X_normalized, Y_normalized



def split_pinn_data_by_configuration(
    X,
    Y,
    validation_fraction=0.2,
    random_state=42
):
    """
    Split PINN data by complete electrode configurations.
    """

    X = np.asarray(X)
    Y = np.asarray(Y)

    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have equal row counts.")

    configurations = np.unique(X[:, 2:4], axis=0)

    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(len(configurations))

    n_validation = int(
        np.ceil(len(configurations) * validation_fraction)
    )

    validation_configs = configurations[shuffled[:n_validation]]

    config_ids = np.unique(
        X[:, 2:4],
        axis=0,
        return_inverse=True
    )[1]

    validation_ids = np.where(
        np.isin(
            np.arange(len(configurations)),
            shuffled[:n_validation]
        )
    )[0]

    val_mask = np.isin(config_ids, validation_ids)
    train_mask = ~val_mask

    return (
        X[train_mask],
        Y[train_mask],
        X[val_mask],
        Y[val_mask]
    )
