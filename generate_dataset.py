"""
generate_dataset.py
--------------------
Builds the labeled training dataset (dataset/phishing_dataset.csv).

WHY A GENERATOR INSTEAD OF A DIRECT DOWNLOAD:
This project is designed to run in network-restricted environments, so it
cannot always reach Kaggle / UCI / PhishTank directly. Instead of shipping
a scraped copy of somebody else's dataset (which would also go stale the
moment PhishTank rotates its live URL feed), this script *synthesizes* a
large, labeled corpus of realistic legitimate and phishing URLs using
template-based generation that reflects well-documented, published
patterns of each class (long random-looking subdomains, brand-name
impersonation with hyphens, raw IP hosts, URL shorteners, suspicious
keywords, etc. for phishing; short clean domains, standard paths, and
normal query strings for legitimate sites).

Every generated URL is then passed through the SAME feature_extraction.py
used at prediction time, so there is zero risk of train/serve feature
mismatch.

TO USE A REAL DATASET INSTEAD:
Replace dataset/phishing_dataset.csv with any CSV that has a `url` column
and a `label` column (0 = legitimate, 1 = phishing) -- for example the UCI
"Phishing Websites" dataset or a PhishTank export -- and re-run
`python src/train.py`. Everything downstream (preprocessing, training,
evaluation, the Streamlit app) reads the schema, not the source.
"""

import os
import random
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATASET_PATH, N_LEGITIMATE, N_PHISHING, RANDOM_STATE
from src.feature_extraction import extract_features

random.seed(RANDOM_STATE)

# ----------------------------------------------------------------------
# Building blocks for LEGITIMATE URLs
# ----------------------------------------------------------------------
LEGIT_DOMAINS = [
    "amazon.com", "google.com", "wikipedia.org", "github.com", "microsoft.com",
    "apple.com", "netflix.com", "spotify.com", "linkedin.com", "reddit.com",
    "nytimes.com", "bbc.co.uk", "stackoverflow.com", "dropbox.com", "adobe.com",
    "salesforce.com", "shopify.com", "paypal.com", "chase.com", "hsbc.com",
    "irs.gov", "harvard.edu", "mit.edu", "who.int", "un.org",
    "cloudflare.com", "mozilla.org", "python.org", "npmjs.com", "docker.com",
    "atlassian.com", "slack.com", "zoom.us", "notion.so", "figma.com",
    "airbnb.com", "uber.com", "booking.com", "expedia.com", "target.com",
    "walmart.com", "bestbuy.com", "ebay.com", "etsy.com", "indeed.com",
    "coursera.org", "udemy.com", "khanacademy.org", "nasa.gov", "cdc.gov",
]

LEGIT_SUBDOMAINS = ["www", "shop", "support", "help", "mail", "news", "blog", "docs", ""]

LEGIT_PATHS = [
    "/", "/home", "/about", "/products", "/products/item-{n}", "/help/contact",
    "/account/settings", "/docs/getting-started", "/blog/{n}", "/search?q=term{n}",
    "/careers", "/pricing", "/login", "/signup", "/article/{n}-summary",
    "/category/electronics", "/user/profile", "/checkout", "/support/faq",
]


def _fill_template(template: str) -> str:
    return template.replace("{n}", str(random.randint(100, 99999)))


LEGIT_HYPHEN_DOMAINS = [
    "consumer-reports.org", "us-east-1.console.aws.amazon.com",
    "my-account.microsoft.com", "pay-per-view.espn.com",
    "e-commerce.shopify.com", "sign-in.aws.amazon.com",
    "customer-service.walmart.com", "account-security.google.com",
]


def _random_alnum(length):
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(random.choice(letters) for _ in range(length))


def generate_legit_urls(n: int) -> list:
    urls = set()
    while len(urls) < n:
        use_hyphen_domain = random.random() < 0.12
        if use_hyphen_domain:
            host = random.choice(LEGIT_HYPHEN_DOMAINS)
        else:
            domain = random.choice(LEGIT_DOMAINS)
            sub = random.choice(LEGIT_SUBDOMAINS)
            host = f"{sub}.{domain}" if sub else domain

        path = _fill_template(random.choice(LEGIT_PATHS))

        # Vast majority of legit sites are HTTPS today, but keep a minority
        # on HTTP so the model can't just learn "https == legitimate".
        scheme = "https" if random.random() < 0.93 else "http"

        query = ""
        if random.random() < 0.25:
            query = f"?ref={random.randint(1,99999)}&sid={_random_alnum(8)}&lang=en"
        url = f"{scheme}://{host}{path}{query}"
        urls.add(url)
    return list(urls)


# ----------------------------------------------------------------------
# Building blocks for PHISHING URLs
# ----------------------------------------------------------------------
BRANDS = [
    "paypal", "amazon", "apple", "netflix", "microsoft", "chase", "hsbc",
    "wellsfargo", "bankofamerica", "facebook", "instagram", "google",
    "irs", "dhl", "fedex", "ebay", "office365", "icloud", "coinbase", "binance",
]

SUSPICIOUS_TLDS = [".xyz", ".top", ".club", ".gq", ".tk", ".ml", ".buzz", ".icu", ".cf", ".ru"]

PHISH_KEYWORDS_PATH = [
    "login", "verify", "secure", "account", "update", "confirm", "signin",
    "password-reset", "unlock-account", "billing-issue", "suspended",
    "wallet-verify", "invoice", "support-center",
]

SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "is.gd", "cutt.ly"]


def _random_string(length):
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(random.choice(letters) for _ in range(length))


def generate_phishing_urls(n: int) -> list:
    urls = set()
    generators = ["brand_hyphen", "brand_subdomain", "raw_ip", "shortener", "suspicious_tld", "long_random"]
    while len(urls) < n:
        kind = random.choice(generators)
        brand = random.choice(BRANDS)
        keyword = random.choice(PHISH_KEYWORDS_PATH)

        # Many modern phishing kits use free TLS certs (Let's Encrypt, etc.),
        # so a large minority of phishing pages are served over HTTPS. Keep
        # this realistic instead of hard-coding http for every sample.
        scheme = "https" if random.random() < 0.45 else "http"

        if kind == "brand_hyphen":
            # e.g. paypal-login-security.xyz
            tld = random.choice(SUSPICIOUS_TLDS + [".com", ".net"])
            host = f"{brand}-{keyword}-security{tld}"
            path = f"/{keyword}/account"
            url = f"{scheme}://{host}{path}"

        elif kind == "brand_subdomain":
            # e.g. secure-signin.paypal.com.verify-account.tk
            tld = random.choice(SUSPICIOUS_TLDS)
            host = f"secure-{keyword}.{brand}.com.{_random_string(6)}{tld}"
            url = f"{scheme}://{host}/{keyword}"

        elif kind == "raw_ip":
            ip = ".".join(str(random.randint(1, 254)) for _ in range(4))
            path = f"/{brand}/{keyword}.php"
            url = f"{scheme}://{ip}{path}"

        elif kind == "shortener":
            host = random.choice(SHORTENERS)
            url = f"{scheme}://{host}/{_random_string(7)}"

        elif kind == "suspicious_tld":
            tld = random.choice(SUSPICIOUS_TLDS)
            host = f"{brand}{_random_string(4)}{tld}"
            # occasionally skip the suspicious keyword in the path, so the
            # model can't rely solely on the keyword list either
            path = f"/{keyword}/{_random_string(5)}" if random.random() < 0.7 else f"/{_random_string(6)}"
            url = f"{scheme}://{host}{path}"

        else:  # long_random -- a clean-looking typosquat with no obvious keyword
            host = f"{brand}{_random_string(3)}.{_random_string(5)}{random.choice(SUSPICIOUS_TLDS + ['.com'])}"
            path = "/" + "/".join(_random_string(random.randint(3, 7)) for _ in range(random.randint(1, 3)))
            url = f"{scheme}://{host}{path}"

        urls.add(url)
    return list(urls)


def build_dataset(n_legit: int = N_LEGITIMATE, n_phish: int = N_PHISHING) -> pd.DataFrame:
    legit_urls = generate_legit_urls(n_legit)
    phish_urls = generate_phishing_urls(n_phish)

    rows = []
    for u in legit_urls:
        feats = extract_features(u)
        feats["url"] = u
        feats["label"] = 0
        rows.append(feats)
    for u in phish_urls:
        feats = extract_features(u)
        feats["url"] = u
        feats["label"] = 1
        rows.append(feats)

    df = pd.DataFrame(rows)

    # Introduce a small amount of label noise (~1.5%) to reflect the fact
    # that real-world labeling (e.g. from PhishTank/user reports) is never
    # perfectly clean, and to avoid a trivially separable toy dataset.
    noise_frac = 0.015
    n_noisy = int(len(df) * noise_frac)
    noisy_idx = df.sample(n=n_noisy, random_state=RANDOM_STATE).index
    df.loc[noisy_idx, "label"] = 1 - df.loc[noisy_idx, "label"]

    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    # Put url + label first for readability
    cols = ["url"] + [c for c in df.columns if c not in ("url", "label")] + ["label"]
    return df[cols]


if __name__ == "__main__":
    df = build_dataset()
    df.to_csv(DATASET_PATH, index=False)
    print(f"Dataset written to {DATASET_PATH}")
    print(f"Shape: {df.shape}")
    print(df["label"].value_counts())
