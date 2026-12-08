
import numpy as np


def build_geological_model():
    """
    Construct the synthetic two-layer geological model.

    Returns:
        dict: Geological parameters, coordinate grids,
              interface geometry and resistivity distribution.
    """

    # 1. Define geological parameter ranges
    parameter_ranges = {
        "z0": (10.0, 25.0),
        "alpha": (-10.0, 10.0),
        "rho1": (100.0, 300.0),
        "rho2": (10.0, 80.0)
    }

    # 2. Define synthetic true parameters
    true_parameters = {
        "z0": 17.5,
        "alpha": 5.0,
        "rho1": 200.0,
        "rho2": 30.0
    }

    # 3. Define model dimensions
    model_length = 46.0
    model_depth = 40.0

    # 4. Generate coordinate grid
    x = np.linspace(0, model_length, 200)
    z = np.linspace(0, model_depth, 120)

    X, Z = np.meshgrid(x, z)

    # 5. Calculate geological interface
    z0 = true_parameters["z0"]
    alpha = true_parameters["alpha"]

    x_centre = model_length / 2

    interface_depth = (
        z0 + (X - x_centre) *
        np.tan(np.radians(alpha))
    )

    # 6. Assign resistivity to geological layers
    rho1 = true_parameters["rho1"]
    rho2 = true_parameters["rho2"]

    resistivity = np.where(
        Z < interface_depth,
        rho1,
        rho2
    )

    print("Synthetic geological model constructed.")
    print("Grid shape:", X.shape)
    print("Upper layer resistivity:", rho1, "Ohm.m")
    print("Lower layer resistivity:", rho2, "Ohm.m")

    return {
        "parameter_ranges": parameter_ranges,
        "true_parameters": true_parameters,
        "model_length": model_length,
        "model_depth": model_depth,
        "x": x,
        "z": z,
        "X": X,
        "Z": Z,
        "x_centre": x_centre,
        "z0": z0,
        "alpha": alpha,
        "interface_depth": interface_depth,
        "rho1": rho1,
        "rho2": rho2,
        "resistivity": resistivity
    }
