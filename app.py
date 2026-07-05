"""
app.py
------
Streamlit dashboard for the AI-Based Phishing Website Detection project.

Run with:
    streamlit run app.py
"""

import os
import sys

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    BEST_MODEL_META_PATH,
    BEST_MODEL_PATH,
    DATASET_PATH,
    MODEL_COMPARISON_PATH,
)
from src.feature_extraction import FEATURE_NAMES, extract_features
from src.predict import available_models, predict_url

st.set_page_config(
    page_title="AI Phishing Website Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
import json


@st.cache_data
def load_dataset():
    if os.path.exists(DATASET_PATH):
        return pd.read_csv(DATASET_PATH)
    return None


@st.cache_data
def load_comparison():
    if os.path.exists(MODEL_COMPARISON_PATH):
        return pd.read_csv(MODEL_COMPARISON_PATH)
    return None


def load_best_model_meta():
    if os.path.exists(BEST_MODEL_META_PATH):
        with open(BEST_MODEL_META_PATH) as f:
            return json.load(f)
    return None


PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "plots")

# ----------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------
st.sidebar.title("🛡️ Phishing Detection")
page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Home",
        "📊 Dataset Overview",
        "🔍 EDA Dashboard",
        "🧠 Model Comparison",
        "🌐 Real-Time Prediction",
        "📈 Performance Metrics",
        "ℹ️ About Project",
    ],
)

st.sidebar.markdown("---")
meta = load_best_model_meta()
if meta:
    st.sidebar.success(f"Active model: **{meta['model_name']}**")
    st.sidebar.caption(f"Test F1 Score: {meta['metrics']['F1 Score']:.4f}")
else:
    st.sidebar.warning("No trained model found. Run `python src/train.py` first.")

# ----------------------------------------------------------------------
# HOME
# ----------------------------------------------------------------------
if page == "🏠 Home":
    st.title("AI-Based Phishing Website Detection")
    st.subheader("Machine Learning powered real-time URL risk analysis")

    col1, col2, col3 = st.columns(3)
    df = load_dataset()
    comp = load_comparison()

    with col1:
        st.metric("Training URLs", f"{len(df):,}" if df is not None else "—")
    with col2:
        st.metric("Engineered Features", len(FEATURE_NAMES))
    with col3:
        best_f1 = comp.iloc[0]["F1 Score"] if comp is not None else None
        st.metric("Best Model F1 Score", f"{best_f1:.3f}" if best_f1 else "—")

    st.markdown("""
    ### What this app does
    This dashboard analyzes a website's URL using **lexical and structural
    features** (no need to actually visit the site) and predicts whether it
    is **Legitimate** or **Phishing**, along with a confidence score.

    Use the sidebar to:
    - Explore the training dataset and its class balance
    - Review exploratory data analysis (EDA) charts
    - Compare 6 machine learning algorithms head-to-head
    - Try real-time prediction on any URL
    - Inspect detailed performance metrics of the best model
    """)

    st.info(
        "⚠️ **Disclaimer**: This is an educational/demonstration project. "
        "Predictions are based on URL structure only and should not be the "
        "sole basis for security decisions in production environments."
    )

# ----------------------------------------------------------------------
# DATASET OVERVIEW
# ----------------------------------------------------------------------
elif page == "📊 Dataset Overview":
    st.title("📊 Dataset Overview")
    df = load_dataset()

    if df is None:
        st.error("Dataset not found. Run `python src/generate_dataset.py` first.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", f"{df.shape[0]:,}")
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))
        col4.metric("Duplicate URLs", int(df.duplicated(subset=["url"]).sum()))

        st.subheader("Sample Rows")
        st.dataframe(df.sample(10, random_state=1), use_container_width=True)

        st.subheader("Class Distribution")
        counts = df["label"].value_counts().rename({0: "Legitimate", 1: "Phishing"})
        fig = px.pie(
            values=counts.values,
            names=counts.index,
            color=counts.index,
            color_discrete_map={"Legitimate": "#2ecc71", "Phishing": "#e74c3c"},
            title="Legitimate vs Phishing",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Data Types")
        st.dataframe(df.dtypes.astype(str).rename("dtype"), use_container_width=True)

        st.subheader("Statistical Summary")
        st.dataframe(df.describe().T, use_container_width=True)

# ----------------------------------------------------------------------
# EDA DASHBOARD
# ----------------------------------------------------------------------
elif page == "🔍 EDA Dashboard":
    st.title("🔍 Exploratory Data Analysis")
    df = load_dataset()

    if df is None:
        st.error("Dataset not found. Run `python src/generate_dataset.py` first.")
    else:
        df_display = df.copy()
        df_display["label_name"] = df_display["label"].map({0: "Legitimate", 1: "Phishing"})

        feature_choice = st.selectbox("Select a feature to explore", FEATURE_NAMES, index=0)

        fig_hist = px.histogram(
            df_display,
            x=feature_choice,
            color="label_name",
            barmode="overlay",
            nbins=40,
            color_discrete_map={"Legitimate": "#2ecc71", "Phishing": "#e74c3c"},
            title=f"Distribution of '{feature_choice}' by Class",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Correlation Matrix")
        corr = df[FEATURE_NAMES + ["label"]].corr()
        fig_corr = px.imshow(
            corr,
            color_continuous_scale="RdBu_r",
            aspect="auto",
            title="Feature Correlation Heatmap",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader("Correlation with Target (label)")
        target_corr = corr["label"].drop("label").sort_values(key=abs, ascending=False)
        fig_bar = px.bar(
            x=target_corr.values,
            y=target_corr.index,
            orientation="h",
            title="Feature Correlation with Phishing Label",
            color=target_corr.values,
            color_continuous_scale="RdBu_r",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# ----------------------------------------------------------------------
# MODEL COMPARISON
# ----------------------------------------------------------------------
elif page == "🧠 Model Comparison":
    st.title("🧠 Machine Learning Model Comparison")
    comp = load_comparison()

    if comp is None:
        st.warning("No comparison results found yet.")
        if st.button("Train models now (takes ~1 minute)"):
            with st.spinner("Training 6 models with GridSearchCV..."):
                from src.train import main as train_main
                train_main()
            st.cache_data.clear()
            st.rerun()
    else:
        st.dataframe(
            comp.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"], color="lightgreen"),
            use_container_width=True,
        )

        metric_choice = st.selectbox(
            "Compare models by metric", ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"], index=3
        )
        fig = px.bar(
            comp.sort_values(metric_choice, ascending=False),
            x="Model",
            y=metric_choice,
            color=metric_choice,
            color_continuous_scale="Blues",
            title=f"Model Comparison by {metric_choice}",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Training Time Comparison")
        fig_time = px.bar(comp, x="Model", y="Train Time (s)", title="Training Time (GridSearchCV, seconds)")
        st.plotly_chart(fig_time, use_container_width=True)

        best_row = comp.iloc[0]
        st.success(f"🏆 Best model: **{best_row['Model']}** with F1 Score = {best_row['F1 Score']:.4f}")

        if st.button("🔄 Retrain all models"):
            with st.spinner("Retraining..."):
                from src.train import main as train_main
                train_main()
            st.cache_data.clear()
            st.rerun()

# ----------------------------------------------------------------------
# REAL-TIME PREDICTION
# ----------------------------------------------------------------------
elif page == "🌐 Real-Time Prediction":
    st.title("🌐 Real-Time URL Prediction")

    models_map = available_models()
    model_options = ["Best Model (auto-selected)"] + sorted(models_map.keys())
    model_choice = st.selectbox("Choose model", model_options)
    chosen_path = BEST_MODEL_PATH if model_choice == "Best Model (auto-selected)" else models_map[model_choice]

    url_input = st.text_input("Enter a website URL", placeholder="https://example.com")

    example_cols = st.columns(4)
    examples = [
        "https://amazon.com",
        "https://google.com",
        "https://paypal-login-security.xyz/verify",
        "http://192.168.10.5/login.php",
    ]
    for col, ex in zip(example_cols, examples):
        if col.button(ex, use_container_width=True):
            url_input = ex

    if st.button("🔎 Analyze URL", type="primary") or url_input:
        if not url_input:
            st.warning("Please enter a URL.")
        else:
            try:
                result = predict_url(url_input, model_path=chosen_path)
            except FileNotFoundError as e:
                st.error(str(e))
            else:
                if result["prediction"] == "Legitimate":
                    st.success(f"✅ Result: **{result['prediction']}**")
                else:
                    st.error(f"🚨 Result: **{result['prediction']}**")

                col1, col2 = st.columns(2)
                col1.metric("Website", result["url"])
                if result["confidence"] is not None:
                    col2.metric("Confidence", f"{result['confidence']}%")

                with st.expander("View extracted features"):
                    feat_df = pd.DataFrame(
                        result["features"].items(), columns=["Feature", "Value"]
                    )
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# PERFORMANCE METRICS
# ----------------------------------------------------------------------
elif page == "📈 Performance Metrics":
    st.title("📈 Best Model - Detailed Performance")
    meta = load_best_model_meta()

    if meta is None:
        st.warning("Train the models first (`python src/train.py`).")
    else:
        st.subheader(f"Model: {meta['model_name']}")
        m = meta["metrics"]
        cols = st.columns(5)
        cols[0].metric("Accuracy", f"{m['Accuracy']:.4f}")
        cols[1].metric("Precision", f"{m['Precision']:.4f}")
        cols[2].metric("Recall", f"{m['Recall']:.4f}")
        cols[3].metric("F1 Score", f"{m['F1 Score']:.4f}")
        cols[4].metric("ROC-AUC", f"{m['ROC-AUC']:.4f}")

        st.caption(f"Best hyperparameters: `{meta['best_params']}`")

        st.markdown("---")
        plot_files = {
            "Confusion Matrix": "confusion_matrix.png",
            "ROC Curve": "roc_curve.png",
            "Precision-Recall Curve": "precision_recall_curve.png",
            "Feature Importance": "feature_importance.png",
        }
        cols2 = st.columns(2)
        for i, (title, fname) in enumerate(plot_files.items()):
            path = os.path.join(PLOTS_DIR, fname)
            with cols2[i % 2]:
                st.subheader(title)
                if os.path.exists(path):
                    st.image(path, use_container_width=True)
                else:
                    st.info("Run `python src/evaluate.py` to generate this plot.")

# ----------------------------------------------------------------------
# ABOUT
# ----------------------------------------------------------------------
elif page == "ℹ️ About Project":
    st.title("ℹ️ About This Project")
    st.markdown("""
    ## AI-Based Phishing Website Detection Using Machine Learning

    **Objective:** Predict whether a website is Legitimate or Phishing using
    engineered URL/lexical features and classic machine learning algorithms.

    ### Pipeline
    1. **Dataset** — labeled corpus of legitimate and phishing URLs
    2. **Feature Extraction** — 21 lexical/structural features (length,
       entropy, IP usage, hyphens, suspicious keywords, HTTPS, etc.)
    3. **Preprocessing** — cleaning, deduplication, StandardScaler scaling,
       stratified 80/20 split
    4. **Model Training** — Decision Tree, Random Forest, Logistic
       Regression, SVM, Naive Bayes, K-Nearest Neighbors, each tuned with
       GridSearchCV
    5. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, confusion
       matrix, ROC & PR curves, feature importance
    6. **Deployment** — this Streamlit dashboard, with real-time prediction

    ### Tech Stack
    Python · scikit-learn · pandas · Streamlit · Plotly · joblib

    ### Limitations
    - Predictions rely on URL structure only, not live page content, WHOIS,
      or DNS data (kept this way so the app works fully offline).
    - The bundled dataset is synthetically generated from documented
      phishing/legitimate URL patterns (see `src/generate_dataset.py`);
      swap in a real-world dataset (e.g. PhishTank, UCI) for production use.

    ### Project Team
    Generated as an educational ML project template.
    """)
