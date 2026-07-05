"""
config.py
---------
Central configuration for the AI Phishing Website Detection project.
All paths and constants used across modules are defined here so that
nothing is hard-coded in more than one place.
"""

import os

# ----------------------------------------------------------------------
# Base directories
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------
DATASET_PATH = os.path.join(DATASET_DIR, "phishing_dataset.csv")

SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_LIST_PATH = os.path.join(MODELS_DIR, "feature_columns.json")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
BEST_MODEL_META_PATH = os.path.join(MODELS_DIR, "best_model_meta.json")
MODEL_COMPARISON_PATH = os.path.join(MODELS_DIR, "model_comparison.csv")
LOG_FILE = os.path.join(LOGS_DIR, "project.log")

# ----------------------------------------------------------------------
# ML constants
# ----------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "label"          # 0 = Legitimate, 1 = Phishing
URL_COLUMN = "url"

# Dataset generation size (per class)
N_LEGITIMATE = 2500
N_PHISHING = 2500

# Known URL shortener domains used as a lexical feature
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "shorte.st", "cutt.ly", "rebrand.ly", "tiny.cc",
}

# Keywords commonly seen in phishing URLs / paths
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "update", "secure", "account", "signin", "sign-in",
    "confirm", "bank", "password", "webscr", "ebayisapi", "suspend",
    "security", "billing", "recover", "unlock", "alert", "invoice",
    "support", "authenticate", "wallet", "reset",
]
