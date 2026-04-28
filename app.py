"""
Customer Churn Prediction — Streamlit App
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split

from main import ChurnModel, DataPreprocessor, predict_from_dataframe

TRAINING_DATA_PATH = "data/telco-customer-churn.csv"
SAMPLE_INPUT_PATH = "data/input-data.csv"

REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

RISK_COLORS = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#2ecc71"}


st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Training model on reference dataset...")
def load_trained_pipeline(data_path: str):
    """Train the pipeline once and cache the fitted preprocessor + model."""
    preprocessor = DataPreprocessor()
    model = ChurnModel()

    df = preprocessor.load_and_clean(data_path)
    X, y = preprocessor.encode_features(df, is_training=True)
    X, y = preprocessor.remove_outliers(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_test = preprocessor.scale_data(X_train, X_test)
    X_train, X_test = preprocessor.select_features(X_train, y_train, X_test, k=15)
    X_train, y_train = preprocessor.balance_classes(X_train, y_train)
    model.train(X_train, y_train)

    return preprocessor, model


def validate_input(df: pd.DataFrame) -> list[str]:
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def render_sidebar() -> None:
    with st.sidebar:
        st.title("Churn Predictor")
        st.write(
            "Upload a CSV of customer records and the app will return a "
            "churn probability and risk level for each customer."
        )

        st.divider()
        st.subheader("Required columns")
        st.code("\n".join(REQUIRED_COLUMNS), language="text")

        st.divider()
        st.subheader("Sample input")
        sample_path = Path(SAMPLE_INPUT_PATH)
        if sample_path.exists():
            st.download_button(
                label="Download sample CSV",
                data=sample_path.read_bytes(),
                file_name="sample-input.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("Sample file not available.")


def render_upload_section() -> pd.DataFrame | None:
    st.subheader("1. Upload customer data")
    uploaded = st.file_uploader(
        "Upload a CSV file with customer features",
        type=["csv"],
        accept_multiple_files=False,
    )
    if uploaded is None:
        st.info("Awaiting CSV upload to begin.")
        return None

    try:
        df = pd.read_csv(uploaded)
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV is empty.")
        return None
    except pd.errors.ParserError as exc:
        st.error(f"Could not parse CSV: {exc}")
        return None
    except UnicodeDecodeError:
        st.error("Could not decode file. Please upload a UTF-8 encoded CSV.")
        return None

    if df.empty:
        st.error("The uploaded CSV has no rows.")
        return None

    return df


def render_preview_section(df: pd.DataFrame) -> bool:
    st.subheader("2. Data preview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isna().sum().sum()))

    st.dataframe(df.head(20), use_container_width=True)

    missing = validate_input(df)
    if missing:
        st.error(
            "The uploaded file is missing required columns: "
            + ", ".join(f"`{c}`" for c in missing)
        )
        return False

    extra = [c for c in df.columns if c not in REQUIRED_COLUMNS and c != "Churn"]
    if extra:
        st.caption(f"Note: {len(extra)} extra column(s) will be ignored: {', '.join(extra)}")

    return True


def render_results_section(results: pd.DataFrame) -> None:
    st.subheader("4. Results")

    total = len(results)
    counts = results["Risk_Level"].value_counts()
    high = int(counts.get("High", 0))
    medium = int(counts.get("Medium", 0))
    low = int(counts.get("Low", 0))
    predicted_churn = int((results["Churn_Prediction"] == "Yes").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers scored", f"{total:,}")
    c2.metric("Predicted to churn", f"{predicted_churn:,}", f"{predicted_churn / total:.0%}")
    c3.metric("High risk", f"{high:,}")
    c4.metric("Medium / Low", f"{medium:,} / {low:,}")

    display_cols = ["Churn_Prediction", "Churn_Probability", "Risk_Level"] + [
        c for c in results.columns
        if c not in ("Churn_Prediction", "Churn_Probability", "Risk_Level")
    ]
    st.dataframe(results[display_cols], use_container_width=True)

    st.download_button(
        label="Download predictions as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="churn_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_chart_section(results: pd.DataFrame) -> None:
    st.subheader("5. Probability distribution")

    fig = px.histogram(
        results,
        x="Churn_Probability",
        color="Risk_Level",
        color_discrete_map=RISK_COLORS,
        category_orders={"Risk_Level": ["Low", "Medium", "High"]},
        nbins=30,
        labels={"Churn_Probability": "Predicted churn probability (%)"},
    )
    fig.update_layout(
        bargap=0.05,
        yaxis_title="Customers",
        legend_title="Risk level",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    fig.add_vline(x=50, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)

    risk_counts = (
        results["Risk_Level"]
        .value_counts()
        .reindex(["Low", "Medium", "High"], fill_value=0)
        .reset_index()
    )
    risk_counts.columns = ["Risk_Level", "Count"]

    bar = px.bar(
        risk_counts,
        x="Risk_Level",
        y="Count",
        color="Risk_Level",
        color_discrete_map=RISK_COLORS,
        labels={"Risk_Level": "Risk level", "Count": "Customers"},
    )
    bar.update_layout(showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(bar, use_container_width=True)


def main() -> None:
    st.title("Customer Churn Prediction")
    st.caption("Score customers for churn risk using a Random Forest pipeline.")

    render_sidebar()

    if not Path(TRAINING_DATA_PATH).exists():
        st.error(
            f"Training data not found at `{TRAINING_DATA_PATH}`. "
            "Place the telco churn dataset there before launching the app."
        )
        st.stop()

    try:
        preprocessor, model = load_trained_pipeline(TRAINING_DATA_PATH)
    except Exception as exc:
        st.error(f"Failed to train the model: {exc}")
        st.stop()

    df = render_upload_section()
    if df is None:
        st.stop()

    is_valid = render_preview_section(df)
    if not is_valid:
        st.stop()

    st.subheader("3. Run prediction")
    if not st.button("Predict churn", type="primary", use_container_width=True):
        st.info("Click **Predict churn** to score the uploaded customers.")
        st.stop()

    try:
        with st.spinner("Scoring customers..."):
            results = predict_from_dataframe(df, preprocessor, model)
    except KeyError as exc:
        st.error(f"Prediction failed — unexpected column issue: {exc}")
        st.stop()
    except ValueError as exc:
        st.error(f"Prediction failed — invalid values in input data: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    render_results_section(results)
    render_chart_section(results)


if __name__ == "__main__":
    main()
