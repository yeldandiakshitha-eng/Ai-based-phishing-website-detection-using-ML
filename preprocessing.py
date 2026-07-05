"""
preprocessing.py
-----------------
Data cleaning, scaling, and train/test splitting utilities shared by
train.py, evaluate.py, and predict.py.
"""

import json
import logging
import os
import sys

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_PATH,
    FEATURE_LIST_PATH,
    RANDOM_STATE,
    SCALER_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    URL_COLUMN,
)
from src.feature_extraction import FEATURE_NAMES

logger = logging.getLogger(__name__)


def load_raw_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load the dataset CSV from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/generate_dataset.py` first, "
            "or place your own CSV (with `url` and `label` columns) at this path."
        )
    df = pd.read_csv(path)
    logger.info("Loaded dataset with shape %s from %s", df.shape, path)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values, duplicates, and basic sanity checks.
    Returns a cleaned copy; does not mutate the input.
    """
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates(subset=[URL_COLUMN])
    logger.info("Dropped %d duplicate rows", before - len(df))

    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        # For numeric feature columns, impute with median; drop rows with missing label/url
        numeric_cols = [c for c in FEATURE_NAMES if c in df.columns]
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        df = df.dropna(subset=[URL_COLUMN, TARGET_COLUMN])
    logger.info("Filled/removed %d missing values", missing_before)

    # Ensure label is int 0/1
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    return df.reset_index(drop=True)


def get_feature_matrix(df: pd.DataFrame):
    """Split a cleaned dataframe into X (features), y (label), and the url series."""
    missing_cols = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected feature columns: {missing_cols}")
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET_COLUMN].copy()
    urls = df[URL_COLUMN].copy() if URL_COLUMN in df.columns else None
    return X, y, urls


def split_and_scale(X, y, fit_scaler: bool = True):
    """
    Stratified 80/20 train-test split, followed by StandardScaler fitting
    (fit only on the training fold to avoid leakage). Saves the fitted
    scaler and the feature column order to disk for later reuse at
    inference time.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    if fit_scaler:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        joblib.dump(scaler, SCALER_PATH)
        with open(FEATURE_LIST_PATH, "w") as f:
            json.dump(list(X.columns), f, indent=2)
        logger.info("Fitted and saved StandardScaler to %s", SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, scaler


def load_scaler_and_features():
    """Load the previously fitted scaler and expected feature column order."""
    scaler = joblib.load(SCALER_PATH)
    with open(FEATURE_LIST_PATH) as f:
        feature_columns = json.load(f)
    return scaler, feature_columns


def prepare_training_data(path: str = DATASET_PATH):
    """Full pipeline: load -> clean -> split -> scale. Used by train.py."""
    df = load_raw_dataset(path)
    df = clean_dataset(df)
    X, y, _ = get_feature_matrix(df)
    return split_and_scale(X, y, fit_scaler=True)
