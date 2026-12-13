"""Shared domain normalisation + lexical feature extraction (no network access needed)."""
import math
import re
from collections import Counter

import tldextract

_EXT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)

IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
HOST_RE = re.compile(r"^[a-z0-9_\-\.]+$|^xn--[a-z0-9\-\.]+$")
CONS_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{4,}")
VOWELS = set("aeiou")

PHISH_KEYWORDS = [
    "login", "signin", "sign-in", "secure", "account", "verify", "verification", "update", "confirm",
    "bank", "wallet", "support", "helpdesk", "webmail", "password", "billing", "invoice", "payment",
    "recover", "unlock", "suspend", "alert", "security", "auth", "credential", "online", "service",
    "free", "bonus", "gift", "claim", "prize", "crypto", "airdrop", "metamask", "binance",
]
BRANDS = [
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "google", "gmail", "amazon",
    "facebook", "instagram", "whatsapp", "netflix", "linkedin", "dropbox", "docusign", "adobe",
    "chase", "wellsfargo", "citibank", "hsbc", "dhl", "fedex", "ups", "usps", "coinbase", "steam",
    "telegram", "twitter", "yahoo", "ebay", "walmart", "spotify",
]

TLD_VOCAB_SIZE = 200


def normalize(host):
    """Return a clean lowercase hostname or None if unusable."""
    if not isinstance(host, str):
        return None
    h = host.strip().lower()
    h = re.sub(r"^[a-z][a-z0-9+.\-]*://", "", h)
    h = h.split("/")[0].split("?")[0].split("#")[0]
    if "@" in h:
        h = h.split("@")[-1]
    h = h.split(":")[0].strip(".")
    if h.startswith("www."):
        h = h[4:]
    h = h.lstrip("*.")
    if not h or "." not in h or len(h) > 253 or IP_RE.match(h) or not HOST_RE.match(h):
        return None
    return h


def split_host(h):
    e = _EXT(h)
    return e.subdomain, e.domain, e.suffix


def registered_domain(h):
    sub, dom, suf = split_host(h)
    return f"{dom}.{suf}" if suf else dom


def entropy(s):
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def _count_any(text, words):
    return sum(1 for w in words if w in text)


FEATURE_NAMES = [
    "len_host", "len_sld", "len_sub", "len_tld", "n_dots", "n_sub_levels", "n_hyphen", "n_digit",
    "digit_ratio", "digit_ratio_sld", "hyphen_ratio", "n_underscore", "entropy_host", "entropy_sld",
    "entropy_sub", "vowel_ratio_sld", "max_cons_run_sld", "n_cons_runs", "max_digit_run",
    "max_token_len", "mean_token_len", "n_tokens", "uniq_char_ratio", "has_punycode",
    "sld_has_digit_and_alpha", "kw_count_all", "kw_count_sub", "brand_in_sub", "brand_in_sld",
    "brand_plus_kw", "tld_code",
]


def extract(h, tld_index):
    sub, sld, tld = split_host(h)
    full = h
    tokens = [t for t in re.split(r"[.\-_]", full) if t]
    sld_alpha = sum(ch.isalpha() for ch in sld)
    sld_digit = sum(ch.isdigit() for ch in sld)
    vowels = sum(ch in VOWELS for ch in sld)
    cons_runs = CONS_RUN_RE.findall(sld)
    digit_runs = re.findall(r"\d+", full)
    kw_all = _count_any(full, PHISH_KEYWORDS)
    kw_sub = _count_any(sub, PHISH_KEYWORDS) if sub else 0
    brand_sub = _count_any(sub, BRANDS) if sub else 0
    brand_sld = _count_any(sld, BRANDS)
    return [
        len(full), len(sld), len(sub), len(tld), full.count("."), (sub.count(".") + 1) if sub else 0,
        full.count("-"), sum(ch.isdigit() for ch in full), sum(ch.isdigit() for ch in full) / len(full),
        sld_digit / max(len(sld), 1), full.count("-") / len(full), full.count("_"),
        entropy(full), entropy(sld), entropy(sub), vowels / max(sld_alpha, 1),
        max((len(r) for r in cons_runs), default=0), len(cons_runs),
        max((len(r) for r in digit_runs), default=0), max((len(t) for t in tokens), default=0),
        sum(len(t) for t in tokens) / max(len(tokens), 1), len(tokens), len(set(full)) / len(full),
        int("xn--" in full), int(sld_alpha > 0 and sld_digit > 0), kw_all, kw_sub, brand_sub, brand_sld,
        int((brand_sub + brand_sld) > 0 and kw_all > 0), tld_index.get(tld, 0),
    ]
