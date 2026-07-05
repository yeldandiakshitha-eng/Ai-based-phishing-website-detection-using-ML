"""
predict.py
-----------
Real-time prediction module. Given a raw URL string, this:

    1. Extracts features using the exact same function used at training
       time (src/feature_extraction.py)
    2. Scales them using the saved StandardScaler
    3. Loads the saved "best" model (or a specific named model)
    4. Returns a Legitimate/Phishing verdict with a confidence score

Usage (CLI):
    python src/predict.py "https://paypal-login-security.xyz/verify"

Usage (as a library):
    from src.predict import predict_url
    result = predict_url("https://example.com")
"""

import os
import sys

import joblib
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BEST_MODEL_PATH, MODELS_DIR
from src.feature_extraction import extract_features
from src.logger_config import get_logger
from src.preprocessing import load_scaler_and_features

logger = get_logger(__name__)

_model_cache = {}


def _load_model(model_path: str = BEST_MODEL_PATH):
    if model_path not in _model_cache:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No trained model found at {model_path}. Run `python src/train.py` first."
            )
        _model_cache[model_path] = joblib.load(model_path)
    return _model_cache[model_path]


def available_models() -> dict:
    """Return {display_name: path} for every individually saved model,
    so the UI can offer a model picker in addition to the 'best' one."""
    mapping = {}
    if not os.path.isdir(MODELS_DIR):
        return mapping
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith(".pkl") and fname not in ("scaler.pkl", "best_model.pkl"):
            name = fname[:-4].replace("_", " ").title()
            mapping[name] = os.path.join(MODELS_DIR, fname)
    return mapping


def predict_url(raw_url: str, model_path: str = BEST_MODEL_PATH) -> dict:
    """
    Predict whether a URL is legitimate or phishing.

    Returns
    -------
    dict with keys: url, prediction ("Legitimate"/"Phishing"),
    label (0/1), confidence (float 0-100), features (dict)
    """
    model = _load_model(model_path)
    scaler, feature_columns = load_scaler_and_features()

    features = extract_features(raw_url)
    X = pd.DataFrame([features])[feature_columns]
    X_scaled = scaler.transform(X)

    pred_label = int(model.predict(X_scaled)[0])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[0]
        confidence = float(proba[pred_label]) * 100
    else:
        confidence = None

    result = {
        "url": raw_url,
        "label": pred_label,
        "prediction": "Phishing" if pred_label == 1 else "Legitimate",
        "confidence": round(confidence, 2) if confidence is not None else None,
        "features": features,
    }

    logger.info(
        "Predicted '%s' for %s (confidence=%s)",
        result["prediction"],
        raw_url,
        result["confidence"],
    )
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <url>")
        sys.exit(1)

    url_arg = sys.argv[1]
    res = predict_url(url_arg)
    print(f"\nWebsite: {res['url']}")
    print(f"Result:  {res['prediction']}")
    if res["confidence"] is not None:
        print(f"Confidence: {res['confidence']}%")
