"""
evaluate.py
------------
Generates detailed evaluation artifacts for the best saved model:
confusion matrix, ROC curve, precision-recall curve, and (for tree-based
models) a feature importance chart. Plots are saved as PNGs into
models/plots/ and are also used by the Streamlit dashboard.

Usage:
    python src/evaluate.py
"""

import os
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    classification_report,
    confusion_matrix,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BEST_MODEL_PATH, MODELS_DIR
from src.feature_extraction import FEATURE_NAMES
from src.logger_config import get_logger
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)

PLOTS_DIR = os.path.join(MODELS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Phishing"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion Matrix - Best Model")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", path)


def plot_roc_curve(model, X_test, y_test):
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("ROC Curve - Best Model")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "roc_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", path)


def plot_precision_recall_curve(model, X_test, y_test):
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("Precision-Recall Curve - Best Model")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "precision_recall_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", path)


def plot_feature_importance(model):
    if not hasattr(model, "feature_importances_"):
        logger.info("Model has no feature_importances_ attribute; skipping.")
        return
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(
        x=importances[order],
        y=np.array(FEATURE_NAMES)[order],
        ax=ax,
        color="#4C72B0",
    )
    ax.set_title("Feature Importance - Best Model")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", path)


def main():
    model = joblib.load(BEST_MODEL_PATH)
    _, X_test, _, y_test, _ = prepare_training_data()  # re-splits identically (same random_state)
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))

    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(model, X_test, y_test)
    plot_precision_recall_curve(model, X_test, y_test)
    plot_feature_importance(model)


if __name__ == "__main__":
    main()
