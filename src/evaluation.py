
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import preprocess_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "superconductor_models.pkl"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_models():

    print("\n===== SUPERCONDUCTOR AI MODEL EVALUATION =====")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model file not found. Run training.py first."
        )

    data = preprocess_dataset()

    X_test = data["X_test"]
    y_test = data["y_test"]

    model_bundle = joblib.load(MODEL_PATH)
    trained_models = model_bundle["models"]

    results = []

    for name, model in trained_models.items():

        print(f"\nEvaluating {name}...")

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="RMSE",
        ascending=True
    )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    report_path = REPORT_DIR / "model_comparison.csv"
    results_df.to_csv(report_path, index=False)

    print("\nBest model:", results_df.iloc[0]["Model"])
    print("Report saved:", report_path)
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate_models()
