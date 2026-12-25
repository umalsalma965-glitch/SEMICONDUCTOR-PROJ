
from pathlib import Path

import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from preprocessing import preprocess_dataset


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_models():

    print("\n===== SUPERCONDUCTOR AI TRAINING =====")

    # Load preprocessed dataset
    data = preprocess_dataset()

    X_train = data["X_train"]
    y_train = data["y_train"]

    # Initialize models
    models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
    }

    trained_models = {}

    # Train each model
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        trained_models[name] = model

        print(f"{name} training completed!")

    # Save trained models
    model_bundle = {
        "models": trained_models,
        "feature_names": data["feature_names"],
        "target_column": "critical_temp"
    }

    model_path = MODEL_DIR / "superconductor_models.pkl"

    joblib.dump(model_bundle, model_path)

    print("\n===== TRAINING REPORT =====")
    print("Models trained:", len(trained_models))
    print("Training records:", len(X_train))
    print("Features:", len(data["feature_names"]))
    print("Saved model:", model_path)
    print("\nAll models trained successfully!")


if __name__ == "__main__":
    train_models()
