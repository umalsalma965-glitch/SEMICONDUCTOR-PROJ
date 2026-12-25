
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import preprocess_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"
ASSET_DIR = PROJECT_ROOT / "assets"
MODEL_PATH = PROJECT_ROOT / "models" / "superconductor_models.pkl"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
ASSET_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def plot_temperature_distribution(data):
    plt.figure(figsize=(10, 6))

    sns.histplot(
        data["y"],
        bins=40,
        kde=True
    )

    plt.title("Superconductor Critical Temperature Distribution")
    plt.xlabel("Critical Temperature (Kelvin)")
    plt.ylabel("Number of Materials")
    plt.tight_layout()

    plt.savefig(ASSET_DIR / "temperature_distribution.png", dpi=300)
    plt.close()


def plot_model_comparison():
    report_path = REPORT_DIR / "model_comparison.csv"

    if not report_path.exists():
        raise FileNotFoundError("Run evaluation.py first.")

    results = pd.read_csv(report_path)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=results,
        x="Model",
        y="RMSE"
    )

    plt.title("Model Comparison - RMSE")
    plt.ylabel("RMSE (Kelvin)")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(ASSET_DIR / "model_comparison.png", dpi=300)
    plt.close()


def plot_actual_vs_predicted(data):
    bundle = joblib.load(MODEL_PATH)
    model = bundle["models"]["Random Forest"]

    predictions = model.predict(data["X_test"])

    plt.figure(figsize=(8, 8))

    sns.scatterplot(
        x=data["y_test"],
        y=predictions,
        alpha=0.5
    )

    minimum = min(data["y_test"].min(), predictions.min())
    maximum = max(data["y_test"].max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.title("Actual vs Predicted Critical Temperature")
    plt.xlabel("Actual Temperature (K)")
    plt.ylabel("Predicted Temperature (K)")
    plt.tight_layout()

    plt.savefig(ASSET_DIR / "actual_vs_predicted.png", dpi=300)
    plt.close()


def plot_feature_importance():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["models"]["Random Forest"]
    feature_names = bundle["feature_names"]

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    ).head(15)

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature"
    )

    plt.title("Top 15 Important Features - Random Forest")
    plt.tight_layout()

    plt.savefig(ASSET_DIR / "feature_importance.png", dpi=300)
    plt.close()


def plot_correlation_heatmap(data):
    correlation = data["X"].copy()
    correlation["critical_temp"] = data["y"]

    plt.figure(figsize=(18, 14))

    sns.heatmap(
        correlation.corr(),
        cmap="coolwarm",
        center=0
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(ASSET_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()


def generate_visualizations():

    print("\n===== GENERATING VISUALIZATIONS =====")

    data = preprocess_dataset()

    plot_temperature_distribution(data)
    print("Temperature distribution completed.")

    plot_model_comparison()
    print("Model comparison completed.")

    plot_actual_vs_predicted(data)
    print("Actual vs predicted completed.")

    plot_feature_importance()
    print("Feature importance completed.")

    plot_correlation_heatmap(data)
    print("Correlation heatmap completed.")

    print("\nAll visualizations generated successfully!")
    print("Saved inside:", ASSET_DIR)


if __name__ == "__main__":
    generate_visualizations()
