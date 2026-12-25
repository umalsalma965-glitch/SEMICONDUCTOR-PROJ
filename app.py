
from pathlib import Path
import sys

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
MODEL_PATH = PROJECT_ROOT / "models" / "superconductor_models.pkl"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
ASSET_DIR = PROJECT_ROOT / "assets"

sys.path.insert(0, str(SRC_DIR))

from prediction import predict_temperature


# Page configuration
st.set_page_config(
    page_title="Superconductor AI",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom styling
st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #38BDF8;
    }
    .subtitle {
        color: #94A3B8;
        font-size: 16px;
    }
    .metric-card {
        background-color: rgba(56, 189, 248, 0.08);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(56, 189, 248, 0.25);
    }
</style>
""", unsafe_allow_html=True)


# Load model information
@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_evaluation_report():
    if not REPORT_PATH.exists():
        return None
    return pd.read_csv(REPORT_PATH)


bundle = load_model_bundle()


# Sidebar
st.sidebar.title("⚛️ Superconductor AI")
st.sidebar.caption("Machine Learning Prediction Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Predict Temperature",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Powered by Machine Learning")


# Check model availability
if bundle is None:
    st.error("Trained model not found. Run python src/training.py first.")
    st.stop()


# Dashboard
if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Superconductor AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Predict superconducting critical temperature using machine learning.</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "21,197")
    col2.metric("Input Features", "81")
    col3.metric("Trained Models", "4")

    st.subheader("Project Overview")

    st.write(
        """
        Superconductor AI is a machine learning project that predicts
        the critical temperature of superconducting materials using
        81 numerical material descriptors.

        The application uses a trained Random Forest model for
        temperature prediction.
        """
    )

    st.subheader("Model Performance")

    report = load_evaluation_report()

    if report is not None:
        best_model = report.sort_values("RMSE").iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric("Best Model", best_model["Model"])
        col2.metric("RMSE", f'{best_model["RMSE"]:.3f} K')
        col3.metric("R² Score", f'{best_model["R2 Score"]:.4f}')

    st.info(
        "Navigate to Predict Temperature to upload material descriptors "
        "and generate predictions."
    )


# Prediction page
elif page == "Predict Temperature":

    st.title("🌡️ Critical Temperature Prediction")

    st.write(
        "Upload a CSV containing all 81 numerical material descriptors."
    )

    st.warning(
        "Your CSV must contain the exact 81 feature columns used during training. "
        "A material name alone is not sufficient for prediction."
    )

    uploaded_file = st.file_uploader(
        "Upload material dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            input_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset Preview")
            st.dataframe(input_df.head(), use_container_width=True)

            expected_features = bundle["feature_names"]

            if "critical_temp" in input_df.columns:
                st.info(
                    "The critical_temp column was detected and will be "
                    "excluded from prediction inputs."
                )
                input_df = input_df.drop(columns=["critical_temp"])

            missing = [
                col for col in expected_features
                if col not in input_df.columns
            ]

            extra = [
                col for col in input_df.columns
                if col not in expected_features
            ]

            if missing or extra:
                st.error(
                    f"CSV columns do not match the model. "
                    f"Missing: {missing}. Unexpected: {extra}."
                )

            elif input_df.empty:
                st.error("The uploaded CSV contains no records.")

            elif not all(
                pd.api.types.is_numeric_dtype(dtype)
                for dtype in input_df.dtypes
            ):
                st.error("All 81 feature columns must be numerical.")

            elif input_df.isna().any().any():
                st.error("Missing values detected. Clean the CSV first.")

            else:

                if st.button("Generate Predictions", type="primary"):

                    predictions = predict_temperature(input_df)

                    results = input_df.copy()
                    results["Predicted Critical Temperature (K)"] = predictions

                    st.success(
                        f"Successfully predicted {len(predictions)} records!"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    st.subheader("Prediction Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Average Temperature",
                        f"{predictions.mean():.2f} K"
                    )

                    col2.metric(
                        "Minimum Temperature",
                        f"{predictions.min():.2f} K"
                    )

                    col3.metric(
                        "Maximum Temperature",
                        f"{predictions.max():.2f} K"
                    )

                    csv_data = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="superconductor_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Unable to process CSV: {error}")


# Model performance page
elif page == "Model Performance":

    st.title("📊 Model Performance Analysis")

    report = load_evaluation_report()

    if report is None:
        st.warning("Evaluation report not found. Run evaluation.py first.")

    else:

        st.subheader("Model Evaluation Metrics")

        st.dataframe(
            report.style.format({
                "MAE": "{:.3f}",
                "MSE": "{:.3f}",
                "RMSE": "{:.3f}",
                "R2 Score": "{:.4f}"
            }),
            use_container_width=True
        )

        st.subheader("RMSE Comparison")

        fig = px.bar(
            report,
            x="Model",
            y="RMSE",
            color="Model",
            title="Root Mean Squared Error by Model",
            labels={"RMSE": "RMSE (Kelvin)"}
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("R² Score Comparison")

        fig = px.bar(
            report,
            x="Model",
            y="R2 Score",
            color="Model",
            title="Model R² Score Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Lower MAE, MSE and RMSE indicate lower prediction errors. "
            "Higher R² indicates a better fit to the test data."
        )


# About page
elif page == "About Project":

    st.title("About Superconductor AI")

    st.subheader("Project Objective")

    st.write(
        """
        To develop a machine learning system that predicts the critical
        temperature of superconducting materials using numerical
        material descriptors.
        """
    )

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    1. Linear Regression
    2. Decision Tree Regression
    3. Random Forest Regression
    4. Gradient Boosting Regression
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Matplotlib and Seaborn
    - Plotly
    - Streamlit
    """)

    st.subheader("Dataset Information")

    st.write("""
    - Original records: 21,263
    - Cleaned records: 21,197
    - Numerical input features: 81
    - Target: critical_temp (Kelvin)
    """)
