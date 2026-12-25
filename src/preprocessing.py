
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "train.csv"

# Dataset configuration
TARGET_COLUMN = "critical_temp"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_dataset():
    """Load the superconductivity dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")

    return df


def preprocess_dataset():
    """Clean and split the dataset."""

    # Load dataset
    df = load_dataset()

    original_rows = len(df)

    # Validate target column
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    # Remove duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    removed_duplicates = original_rows - len(df)

    # Separate features and target
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Validate numerical columns
    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X.dtypes
    ):
        raise ValueError("Non-numerical features detected.")

    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Target must be numerical.")

    # Check missing and infinite values
    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid infinite values in features.")

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Invalid infinite values in target.")

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return {
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": X.columns.tolist(),
        "original_rows": original_rows,
        "cleaned_rows": len(df),
        "removed_duplicates": removed_duplicates
    }


if __name__ == "__main__":

    data = preprocess_dataset()

    print("\n========== DATASET REPORT ==========")

    print("Original records:", data["original_rows"])
    print("Cleaned records:", data["cleaned_rows"])
    print("Duplicates removed:", data["removed_duplicates"])
    print("Input features:", len(data["feature_names"]))

    print("Training records:", len(data["X_train"]))
    print("Testing records:", len(data["X_test"]))

    print("Target column:", TARGET_COLUMN)

    print("\nPreprocessing completed successfully!")