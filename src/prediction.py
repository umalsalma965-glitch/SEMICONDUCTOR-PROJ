
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "superconductor_models.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run src/training.py first."
        )

    bundle = joblib.load(MODEL_PATH)
    return bundle


def predict_temperature(input_data):
    bundle = load_model()

    model = bundle["models"]["Random Forest"]
    feature_names = bundle["feature_names"]

    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        input_df = input_data.copy()
    else:
        raise TypeError(
            "Input must be a dictionary or pandas DataFrame."
        )

    missing_features = [
        feature for feature in feature_names
        if feature not in input_df.columns
    ]

    extra_features = [
        feature for feature in input_df.columns
        if feature not in feature_names
    ]

    if missing_features or extra_features:
        raise ValueError(
            f"Missing features: {missing_features}. "
            f"Unexpected features: {extra_features}."
        )

    input_df = input_df[feature_names]

    if input_df.isna().any().any():
        raise ValueError("Input contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in input_df.dtypes
    ):
        raise ValueError("All input features must be numerical.")

    predictions = model.predict(input_df)

    return predictions


if __name__ == "__main__":
    bundle = load_model()

    print("Prediction module loaded successfully!")
    print("Selected model: Random Forest")
    print("Required input features:", len(bundle["feature_names"]))
