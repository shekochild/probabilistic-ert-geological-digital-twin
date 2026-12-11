
import time
import numpy as np

from .ert_forward import assign_resistivity_to_mesh, simulate_ert

def generate_ert_dataset(
    samples,
    mesh,
    data,
    model_length=46.0,
    verbose=False
):
    """
    Run the ERT forward model for every geological parameter sample.

    Returns:
        parameter_samples: Array of geological input parameters.
        ert_responses: Array of simulated apparent-resistivity responses.
    """

    samples = np.asarray(samples)

    if samples.ndim != 2 or samples.shape[1] != 4:
        raise ValueError(
            "Samples must have four columns: z0, alpha, rho1, rho2."
        )

    ert_responses = []

    start_time = time.perf_counter()
    n_samples = len(samples)

    print(f"Generating ERT responses for {n_samples} samples...")

    for i, sample in enumerate(samples):

        z0, alpha, rho1, rho2 = sample

        mesh_resistivity = assign_resistivity_to_mesh(
            mesh=mesh,
            z0=z0,
            alpha=alpha,
            rho1=rho1,
            rho2=rho2,
            model_length=model_length
        )

        simulated_data = simulate_ert(
            mesh=mesh,
            mesh_resistivity=mesh_resistivity,
            data=data,
            verbose=verbose
        )

        ert_responses.append(
            np.asarray(simulated_data["rhoa"])
        )

        if (i + 1) % 10 == 0 or (i + 1) == n_samples:
            print(f"Completed {i + 1}/{n_samples} simulations")

    ert_responses = np.asarray(ert_responses)

    elapsed_time = time.perf_counter() - start_time

    print("\nERT dataset generation completed.")
    print("Input parameter shape:", samples.shape)
    print("ERT response shape:", ert_responses.shape)
    print(f"Total runtime: {elapsed_time:.2f} seconds")

    return samples, ert_responses