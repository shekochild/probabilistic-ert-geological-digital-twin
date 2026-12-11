
import numpy as np
import pygimli as pg



## create the electrode configuration

def create_electrodes(n_electrodes=24, electrode_spacing=2.0):
    """
    Create surface ERT electrode positions.

    Parameters
    ----------
    n_electrodes : int
        Number of electrodes.
    electrode_spacing : float
        Distance between neighbouring electrodes in metres.

    Returns
    -------
    dict
        Electrode configuration and coordinates.
    """

    electrode_x = np.arange(n_electrodes) * electrode_spacing
    electrode_z = np.zeros(n_electrodes)

    electrodes = np.column_stack((electrode_x, electrode_z))

    return {
        "n_electrodes": n_electrodes,
        "electrode_spacing": electrode_spacing,
        "electrode_x": electrode_x,
        "electrode_z": electrode_z,
        "electrodes": electrodes
    }





## Create the ERT measurement scheme

def create_measurement_scheme(electrode_x):
    """
    Create a Wenner-Schlumberger ERT measurement scheme.

    Parameters
    ----------
    electrode_x : array
        Horizontal electrode positions.

    Returns
    -------
    DataContainerERT
        ERT measurement scheme.
    """

    data = pg.physics.ert.createData(
        elecs=electrode_x,
        schemeName="slm"
    )

    return data



def create_world():
    """
    Create the 2D computational domain for ERT modelling.
    """

    world = pg.meshtools.createWorld(
        start=[-10, 0],
        end=[56, -50],
        worldMarker=True
    )

    return world



def create_ert_mesh(world, quality=34, area=2.0):
    """
    Generate a triangular finite-element mesh
    from the computational world geometry.
    """

    mesh = pg.meshtools.createMesh(
        world,
        quality=quality,
        area=area
    )

    return mesh



def assign_resistivity_to_mesh(mesh, z0, alpha, rho1, rho2, model_length=46.0):
    """
    Assign geological resistivity values to triangular mesh cells.

    Upper layer: rho1
    Lower layer: rho2
    """

    cell_centres = mesh.cellCenters()

    cell_x = cell_centres[:, 0]
    cell_depth = -cell_centres[:, 1]

    x_centre = model_length / 2

    interface_depth = (
        z0 + (cell_x - x_centre) * np.tan(np.radians(alpha))
    )

    mesh_resistivity = np.where(
        cell_depth < interface_depth,
        rho1,
        rho2
    )

    return mesh_resistivity


## Insert ERT electrodes into the mesh geometry



def insert_electrodes_into_world(world, data):
    """
    Insert ERT electrode positions into the world geometry.
    """

    for pos in data.sensorPositions():
        world.createNode(pos)
        world.createNode(pos + [0.0, -0.1])

    return world

##Regenerate the mesh after electrode insertion


def create_final_ert_mesh(world, quality=34, area=2.0):
    """
    Generate the final triangular mesh after inserting
    the ERT electrode positions into the world geometry.
    """

    mesh = pg.meshtools.createMesh(
        world,
        quality=quality,
        area=area
    )

    return mesh


### Implement the ERT forward simulation


def simulate_ert(mesh, mesh_resistivity, data, verbose=True):
    """
    Simulate apparent resistivity measurements using pyGIMLi.
    """

    data_sim = pg.physics.ert.simulate(
        mesh,
        res=mesh_resistivity,
        scheme=data,
        verbose=verbose
    )

    return data_sim

## Implement the ERT forward simulation

def simulate_ert(mesh, mesh_resistivity, data, verbose=True):
    """
    Simulate apparent resistivity measurements using pyGIMLi.
    """

    data_sim = pg.physics.ert.simulate(
        mesh,
        res=mesh_resistivity,
        scheme=data,
        verbose=verbose
    )

    return data_sim


def generate_noisy_observations(data_sim, noise_level=0.03, seed=42):
    """
    Generate synthetic noisy ERT observations by adding
    Gaussian noise to simulated apparent resistivity.

    Parameters
    ----------
    data_sim : DataContainerERT
        Clean ERT forward-model results.
    noise_level : float
        Relative Gaussian noise level (default: 3%).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    rhoa_clean : numpy.ndarray
        Clean apparent resistivity values.
    rhoa_noisy : numpy.ndarray
        Noisy synthetic observations.
    """

    rng = np.random.default_rng(seed)

    rhoa_clean = np.asarray(data_sim["rhoa"])

    noise = rng.normal(
        loc=0.0,
        scale=noise_level,
        size=rhoa_clean.shape
    )

    rhoa_noisy = rhoa_clean * (1 + noise)

    return rhoa_clean, rhoa_noisy