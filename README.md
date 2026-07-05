# 🛡️ AI-Based Phishing Website Detection Using Machine Learning

An end-to-end, runnable machine learning project that classifies a website
URL as **Legitimate** or **Phishing**, comparing six classic ML algorithms
and serving predictions through an interactive Streamlit dashboard.

---

## Objective

Detect phishing websites in real time by engineering lexical/structural
features from a URL (no need to visit the site) and classifying it with a
trained machine learning model, with a confidence score.

---

## Features

- Automatic feature extraction (21 features) from any raw URL
- Dataset generation script (offline, reproducible — see *Dataset* below)
- Full preprocessing pipeline: cleaning, deduplication, scaling, stratified split
- 6 ML algorithms trained and tuned with `GridSearchCV`:
  Decision Tree, Random Forest, Logistic Regression, SVM, Naive Bayes, KNN
- Automatic best-model selection (by F1 score) and serialization (`joblib`)
- Full evaluation suite: accuracy, precision, recall, F1, ROC-AUC, confusion
  matrix, ROC curve, precision-recall curve, feature importance
- Real-time prediction module (CLI + web UI)
- Interactive Streamlit dashboard with EDA, model comparison, and live
  URL analysis
- Logging to `logs/project.log`
- Clean, modular, commented source code with no placeholders

---

## Project Structure

```
AI_Phishing_Detection/
├── dataset/
│   └── phishing_dataset.csv       # generated training dataset
├── models/
│   ├── best_model.pkl             # auto-selected best model
│   ├── best_model_meta.json       # metrics + hyperparameters of best model
│   ├── model_comparison.csv       # all 6 models compared
│   ├── scaler.pkl                 # fitted StandardScaler
│   ├── feature_columns.json       # exact feature order used at inference
│   ├── decision_tree.pkl / random_forest.pkl / ... (one per algorithm)
│   └── plots/                     # confusion matrix, ROC, PR curve, feature importance
├── src/
│   ├── feature_extraction.py      # URL -> feature dict (shared by train + predict)
│   ├── generate_dataset.py        # builds dataset/phishing_dataset.csv
│   ├── preprocessing.py           # cleaning, scaling, train/test split
│   ├── train.py                   # trains + tunes + compares 6 models
│   ├── evaluate.py                # generates evaluation plots
│   ├── predict.py                 # real-time prediction (CLI + library)
│   └── logger_config.py           # shared logging setup
├── logs/
│   └── project.log
├── app.py                         # Streamlit dashboard
├── config.py                      # central paths & constants
├── requirements.txt
└── README.md
```

---

## Installation & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the training dataset (only needed once, or to regenerate)
python src/generate_dataset.py

# 3. Train and compare all 6 models (also runs automatically from the UI)
python src/train.py

# 4. Generate evaluation plots
python src/evaluate.py

# 5. Try a prediction from the command line
python src/predict.py "https://paypal-login-security.xyz/verify/account"

# 6. Launch the web dashboard
streamlit run app.py
```

The dashboard has 7 pages: Home, Dataset Overview, EDA Dashboard, Model
Comparison, Real-Time Prediction, Performance Metrics, and About Project.

---

## Dataset

**Feature set** (21 engineered features, see `src/feature_extraction.py`):
URL/domain/path length, dot/hyphen/underscore/slash/digit counts, special
character count, subdomain count, query parameter count, HTTPS flag, raw-IP
host detection, `@` symbol, `//` redirection, prefix-suffix (hyphenated
domain), URL-shortener detection, suspicious-keyword count, digit ratio,
Shannon entropy, and HTTP/HTTPS token embedded in the domain string.

**Why the dataset is generated rather than downloaded:** this project is
built to run in network-restricted environments, so it can't always reach
Kaggle / UCI / PhishTank directly, and a scraped PhishTank snapshot would go
stale as soon as the live feed rotates. Instead, `src/generate_dataset.py`
synthesizes ~5,000 URLs (legitimate and phishing) using template-based
generation that reflects documented real-world patterns for each class —
including deliberate overlap (some phishing pages served over HTTPS, some
legitimate domains with hyphens, ~1.5% label noise) so the classification
task isn't trivially easy. Every URL is passed through the same feature
extractor used at prediction time, so there is no train/serve skew.

**To use a real-world dataset instead**, replace `dataset/phishing_dataset.csv`
with any CSV containing a `url` column and a `label` column
(`0` = legitimate, `1` = phishing) — for example the UCI *Phishing Websites*
dataset or a PhishTank export — and re-run `python src/train.py`. Everything
downstream reads the schema, not the source.

---

## Machine Learning Algorithms

| Algorithm | Strengths | Weaknesses | Typical Use Case |
|---|---|---|---|
| Decision Tree | Fast, interpretable | Prone to overfitting | Quick baselines, rule extraction |
| Random Forest | Robust, handles non-linearity, gives feature importance | Slower, less interpretable | Best general-purpose tabular classifier |
| Logistic Regression | Simple, fast, interpretable coefficients | Assumes linear decision boundary | Strong linear baseline |
| SVM | Effective in high-dimensional space | Slower on large data, less interpretable | When classes are well-separated |
| Naive Bayes | Very fast, works with small data | Assumes feature independence | Quick baseline, text-like features |
| K-Nearest Neighbors | Simple, no training phase | Slow at prediction time on large data | Small-to-medium datasets |

In this project's benchmark, **Random Forest** consistently performs best,
because phishing indicators interact non-linearly (e.g. "hyphen in domain"
only matters *combined with* a suspicious keyword and a non-standard TLD),
and tree ensembles naturally capture that interaction structure without
needing feature engineering for interaction terms, while remaining robust
to noisy/overlapping samples.

---

## Results (example run)

See `models/model_comparison.csv` for the exact numbers from the last
training run, and the **Model Comparison** / **Performance Metrics** pages
in the Streamlit app for interactive charts. On the bundled dataset, Random
Forest and SVM typically achieve ~97-98% F1 score, while Naive Bayes (which
assumes feature independence) trails at ~88%, giving a realistic spread
rather than an inflated 100%-across-the-board result.

---

## Future Scope

- Add WHOIS/DNS-based features (domain age, registration length) for
  environments with unrestricted internet access
- Add a browser extension for real-time protection
- Incorporate deep learning (character-level CNN/LSTM on the raw URL string)
- Add live page-content features (favicon, iframe usage, anchor tag ratio)
  by fetching and parsing the actual HTML

---

## Disclaimer

This is an educational/demonstration project. Predictions are based on URL
structure only and should not be the sole basis for security decisions in
a production environment.
