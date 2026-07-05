"""
train.py
--------
Trains, tunes, and compares six classic ML algorithms for phishing URL
detection:

    1. Decision Tree
    2. Random Forest
    3. Logistic Regression
    4. Support Vector Machine (SVM)
    5. Gaussian Naive Bayes
    6. K-Nearest Neighbors

For each model a small GridSearchCV is run (5-fold, scored on F1) to pick
reasonable hyperparameters without taking forever on a laptop. The best
overall model (by test-set F1) is saved as models/best_model.pkl together
with a metadata JSON, and a full comparison table is written to
models/model_comparison.csv.

Usage:
    python src/train.py
"""

import json
import os
import sys
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BEST_MODEL_META_PATH,
    BEST_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    MODELS_DIR,
    RANDOM_STATE,
)
from src.logger_config import get_logger
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)

# ----------------------------------------------------------------------
# Model + hyperparameter grid definitions
# ----------------------------------------------------------------------
MODEL_GRIDS = {
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": [5, 10, 15, None], "min_samples_split": [2, 5, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [100, 200], "max_depth": [10, 20, None]},
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        {"C": [0.1, 1, 10]},
    ),
    "Support Vector Machine": (
        SVC(probability=True, random_state=RANDOM_STATE),
        {"C": [1, 10], "kernel": ["rbf", "linear"]},
    ),
    "Naive Bayes": (
        GaussianNB(),
        {"var_smoothing": [1e-9, 1e-8, 1e-7]},
    ),
    "K-Nearest Neighbors": (
        KNeighborsClassifier(),
        {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
    ),
}


def train_all_models(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Run GridSearchCV for every model, evaluate on the held-out test set,
    and return a comparison DataFrame. Also saves every fitted model to
    models/<name>.pkl."""
    results = []
    fitted_models = {}

    for name, (estimator, param_grid) in MODEL_GRIDS.items():
        start = time.time()
        logger.info("Training %s ...", name)

        grid = GridSearchCV(
            estimator, param_grid, cv=5, scoring="f1", n_jobs=-1, refit=True
        )
        grid.fit(X_train, y_train)
        best_estimator = grid.best_estimator_

        y_pred = best_estimator.predict(X_test)
        y_proba = (
            best_estimator.predict_proba(X_test)[:, 1]
            if hasattr(best_estimator, "predict_proba")
            else y_pred
        )

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
            "Best Params": json.dumps(grid.best_params_),
            "Train Time (s)": round(time.time() - start, 2),
        }
        results.append(metrics)
        fitted_models[name] = best_estimator

        # Save every model individually too, in case someone wants to load
        # a specific algorithm rather than only the "best" one.
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(best_estimator, os.path.join(MODELS_DIR, f"{safe_name}.pkl"))

        logger.info(
            "%s -> Acc: %.4f | F1: %.4f | ROC-AUC: %.4f (%.1fs)",
            name,
            metrics["Accuracy"],
            metrics["F1 Score"],
            metrics["ROC-AUC"],
            metrics["Train Time (s)"],
        )

    results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    return results_df, fitted_models


def save_best_model(results_df: pd.DataFrame, fitted_models: dict):
    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]

    joblib.dump(best_model, BEST_MODEL_PATH)

    meta = {
        "model_name": best_name,
        "metrics": results_df.iloc[0].drop("Best Params").to_dict(),
        "best_params": results_df.iloc[0]["Best Params"],
    }
    with open(BEST_MODEL_META_PATH, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    logger.info("Best model: %s -> saved to %s", best_name, BEST_MODEL_PATH)
    return best_name


def main():
    logger.info("Starting training pipeline")
    X_train, X_test, y_train, y_test, _ = prepare_training_data()
    logger.info("Train shape: %s | Test shape: %s", X_train.shape, X_test.shape)

    results_df, fitted_models = train_all_models(X_train, y_train, X_test, y_test)
    results_df.to_csv(MODEL_COMPARISON_PATH, index=False)
    logger.info("Model comparison table saved to %s", MODEL_COMPARISON_PATH)

    best_name = save_best_model(results_df, fitted_models)

    print("\n=== Model Comparison ===")
    print(results_df.drop(columns=["Best Params"]).to_string(index=False))
    print(f"\nBest model selected: {best_name}")


if __name__ == "__main__":
    main()
