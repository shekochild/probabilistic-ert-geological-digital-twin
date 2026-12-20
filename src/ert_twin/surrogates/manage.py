
import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from ert_twin.surrogates.gpr import (
    train_gpr,
    predict_gpr
)

from ert_twin.surrogates.random_forest import (
    train_random_forest,
    predict_random_forest
)

def run_surrogate(model_name, X_train, Y_train, X_val, Y_val,
                  n_components=2):
    """
    Train, predict and evaluate a selected surrogate model.
    """

    model_name = model_name.lower()

    # Select model
    if model_name == "gpr":
        model = train_gpr(X_train, Y_train, n_components)
        predictions = predict_gpr(X_val, model)

    elif model_name == "random_forest":
        model = train_random_forest(
            X_train, Y_train, n_components
        )
        predictions = predict_random_forest(X_val, model)

    else:
        raise ValueError(f"Unknown surrogate model: {model_name}")

    # Evaluate predictions
    residuals = Y_val - predictions

    results = {
        "RMSE": np.sqrt(mean_squared_error(Y_val, predictions)),
        "MAE": mean_absolute_error(Y_val, predictions),
        "R2": r2_score(Y_val, predictions),
        "Mean_residual": np.mean(residuals),
        "Residual_std": np.std(residuals),
        "Maximum_error": np.max(np.abs(residuals))
    }

    return model, predictions, results