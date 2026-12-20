## repare PCA and train GPR
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel, RBF, WhiteKernel
)


def train_gpr(X_train, Y_train, n_components=2):
    """
    Train GPR models to predict PCA-reduced ERT outputs.
    """

    # Standardize input parameters
    X_scaler = StandardScaler()
    X_train_scaled = X_scaler.fit_transform(X_train)

    # Standardize ERT outputs
    Y_scaler = StandardScaler()
    Y_train_scaled = Y_scaler.fit_transform(Y_train)

    # PCA dimensionality reduction
    pca = PCA(n_components=n_components)
    Y_train_pca = pca.fit_transform(Y_train_scaled)

    # GPR kernel
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * RBF(
            length_scale=np.ones(X_train.shape[1]),
            length_scale_bounds=(1e-2, 1e2)
        )
        + WhiteKernel(
            noise_level=1e-5,
            noise_level_bounds=(1e-8, 1e-1)
        )
    )

    # Train one GPR for each PCA component
    models = []

    for i in range(n_components):

        model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=42
        )

        model.fit(X_train_scaled, Y_train_pca[:, i])
        models.append(model)

    return {
        "models": models,
        "X_scaler": X_scaler,
        "Y_scaler": Y_scaler,
        "pca": pca
    }


def predict_gpr(X, gpr_model):
    """
    Predict and reconstruct the original ERT outputs.
    """

    X_scaled = gpr_model["X_scaler"].transform(X)

    # Predict PCA scores
    predicted_scores = np.column_stack([
        model.predict(X_scaled)
        for model in gpr_model["models"]
    ])

    # Reconstruct standardized ERT outputs
    predicted_scaled = gpr_model["pca"].inverse_transform(
        predicted_scores
    )

    # Return to original resistivity units
    predicted_outputs = gpr_model["Y_scaler"].inverse_transform(
        predicted_scaled
    )

    return predicted_outputs
