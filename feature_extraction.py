"""
feature_extraction.py
----------------------
Extracts a fixed set of lexical / structural features from a raw URL string.

IMPORTANT DESIGN DECISION:
This exact function is used both when building the training dataset AND
when scoring a new URL at prediction time. Using one shared function for
both guarantees the model always sees features engineered the same way,
which is one of the most common sources of silent bugs in phishing/URL
classifiers (train/serve skew).

Only information derivable from the URL string itself is used here, so
the module works fully offline with zero external calls. An optional,
best-effort WHOIS/DNS enrichment module (src/network_features.py) can be
plugged in separately for environments with unrestricted internet access;
see that file's docstring for details.
"""

import math
import re
from urllib.parse import urlparse

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SHORTENER_DOMAINS, SUSPICIOUS_KEYWORDS

# Ordered list of feature names produced by `extract_features`.
# Kept as an explicit constant so training and inference can validate
# that the feature vector shape always matches.
FEATURE_NAMES = [
    "url_length",
    "domain_length",
    "path_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_digits",
    "num_special_chars",
    "num_subdomains",
    "num_query_params",
    "has_https",
    "has_ip_address",
    "has_at_symbol",
    "has_double_slash_redirect",
    "has_prefix_suffix",
    "is_shortened_url",
    "suspicious_word_count",
    "digit_ratio",
    "url_entropy",
    "https_token_in_domain",
]


def _shannon_entropy(s: str) -> float:
    """Compute the Shannon entropy of a string (bits per character)."""
    if not s:
        return 0.0
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(s)
    entropy = 0.0
    for count in freq.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 4)


def _has_ip_address(host: str) -> bool:
    """Check whether the host part of a URL is a raw IPv4 (or hex/octal-ish) address."""
    ipv4_pattern = r"^(\d{1,3}\.){3}\d{1,3}$"
    return bool(re.match(ipv4_pattern, host))


def _normalize_url(url: str) -> str:
    """Make sure the URL has a scheme so urlparse behaves consistently."""
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url


def extract_features(raw_url: str) -> dict:
    """
    Extract a fixed-length dict of numeric features from a raw URL string.

    Parameters
    ----------
    raw_url : str
        The URL to analyze, with or without a scheme (http/https).

    Returns
    -------
    dict
        Mapping of feature name -> numeric value, in the order defined by
        FEATURE_NAMES.
    """
    url = _normalize_url(raw_url)
    parsed = urlparse(url)

    host = parsed.netloc.lower()
    # Strip credentials (user:pass@) and port if present for domain analysis
    domain = host.split("@")[-1].split(":")[0]
    path = parsed.path or ""
    query = parsed.query or ""

    full_url_for_counts = raw_url.strip()

    subdomain_parts = domain.split(".")
    # crude subdomain count: anything beyond "domain.tld" is a subdomain level
    num_subdomains = max(len(subdomain_parts) - 2, 0)

    suspicious_hits = sum(
        1 for kw in SUSPICIOUS_KEYWORDS if kw in full_url_for_counts.lower()
    )

    is_shortened = any(shortener in domain for shortener in SHORTENER_DOMAINS)

    digits = sum(c.isdigit() for c in full_url_for_counts)

    features = {
        "url_length": len(full_url_for_counts),
        "domain_length": len(domain),
        "path_length": len(path),
        "num_dots": full_url_for_counts.count("."),
        "num_hyphens": full_url_for_counts.count("-"),
        "num_underscores": full_url_for_counts.count("_"),
        "num_slashes": full_url_for_counts.count("/"),
        "num_digits": digits,
        "num_special_chars": sum(full_url_for_counts.count(c) for c in "@%=~&#"),
        "num_subdomains": num_subdomains,
        "num_query_params": query.count("=") if query else 0,
        "has_https": int(parsed.scheme == "https"),
        "has_ip_address": int(_has_ip_address(domain)),
        "has_at_symbol": int("@" in full_url_for_counts),
        "has_double_slash_redirect": int(full_url_for_counts.rfind("//") > 7),
        "has_prefix_suffix": int("-" in domain),
        "is_shortened_url": int(is_shortened),
        "suspicious_word_count": suspicious_hits,
        "digit_ratio": round(digits / len(full_url_for_counts), 4) if full_url_for_counts else 0.0,
        "url_entropy": _shannon_entropy(full_url_for_counts),
        "https_token_in_domain": int("https" in domain or "http" in domain),
    }

    # Guarantee consistent key order matching FEATURE_NAMES
    return {name: features[name] for name in FEATURE_NAMES}


if __name__ == "__main__":
    # Quick manual sanity check
    samples = [
        "https://www.amazon.com/gp/css/homepage.html",
        "http://paypal-login-security.xyz/verify/account",
        "https://192.168.10.5/login.php",
        "https://bit.ly/3xYzAbc",
    ]
    for s in samples:
        print(s)
        print(extract_features(s))
        print("-" * 60)
