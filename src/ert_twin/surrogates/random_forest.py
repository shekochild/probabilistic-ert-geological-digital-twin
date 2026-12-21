
import numpy as np

from sklearn.preprocessing import StandardScaler  # pyright: ignore[reportMissingModuleSource]
from sklearn.decomposition import PCA  # pyright: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestRegressor  # pyright: ignore[reportMissingModuleSource]


def train_random_forest(
    X_train,
    Y_train,
    n_components=2
):
    """
    Train a Random Forest surrogate to predict
    PCA-reduced ERT observations.
    """

    # Standardize input parameters
    X_scaler = StandardScaler()
    X_train_scaled = X_scaler.fit_transform(X_train)

    # Standardize ERT outputs
    Y_scaler = StandardScaler()
    Y_train_scaled = Y_scaler.fit_transform(Y_train)

    # Reduce output dimensionality
    pca = PCA(n_components=n_components)
    Y_train_pca = pca.fit_transform(Y_train_scaled)

    # Train Random Forest
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_scaled, Y_train_pca)

    return {
        "model": model,
        "X_scaler": X_scaler,
        "Y_scaler": Y_scaler,
        "pca": pca
    }


def predict_random_forest(X, rf_model):
    """
    Predict PCA scores and reconstruct
    the original ERT observations.
    """

    X_scaled = rf_model["X_scaler"].transform(X)

    # Predict PCA scores
    predicted_scores = rf_model["model"].predict(X_scaled)

    # Reconstruct standardized ERT outputs
    predicted_scaled = rf_model["pca"].inverse_transform(
        predicted_scores
    )

    # Return to original resistivity units
    predicted_outputs = rf_model["Y_scaler"].inverse_transform(
        predicted_scaled
    )

    return predicted_outputs
