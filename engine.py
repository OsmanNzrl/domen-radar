"""Detection engine: loads the trained model ONCE and analyses domains.

analyse(raw_input) returns a plain dict with everything the report needs:
  ML scores, rule findings, trusted-list hit, optional Gemini opinion and the final merged verdict.
"""
import os
import re
import sys
import time

import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.feature_extraction.text import HashingVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_review as AIR  # noqa: E402
import explain as E  # noqa: E402
import features as F  # noqa: E402

RESERVED = {"test", "example", "invalid", "localhost", "local", "internal", "lan", "corp", "home"}
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def to_ascii(item):
    """Accept unicode domains (bücher.de, пример.рф): convert the host part to punycode."""
    if all(ord(c) < 128 for c in item):
        return item
    m = re.match(r"^((?:[a-zA-Z][a-zA-Z0-9+.\-]*://)?)([^/?#:]+)(.*)$", item.strip())
    if not m:
        return item
    try:
        return m.group(1) + m.group(2).encode("idna").decode("ascii") + m.group(3)
    except Exception:
        return item


def clip(p):
    return float(np.clip(p, 1e-6, 1 - 1e-6))


class Detector:
    def __init__(self, model_path=None):
        self.B = joblib.load(model_path or os.path.join(HERE, "domain_model.joblib"))
        self.hv = HashingVectorizer(**self.B["hv_params"])
        self.threshold = float(self.B["threshold"])
        E._load()  # reference lists (popular domains, risky TLDs ...)

    # ------------------------------------------------------------------ input handling
    def parse(self, raw):
        """Return (host, problem). Exactly one of them is None."""
        raw = (raw or "").strip()
        if not raw:
            return None, "boş giriş"
        stripped = re.sub(r"^[a-z][a-z0-9+.\-]*://", "", raw.lower()).split("/")[0].split(":")[0]
        if IP_RE.match(stripped):
            return None, "bu IP ünvanıdır; domen adı daxil edin (məs. example.com)"
        h = F.normalize(to_ascii(raw))
        if not h:
            return None, "düzgün domen adı deyil (məs. example.com və ya https://example.com/yol)"
        tld = F.split_host(h)[2]
        last = h.rsplit(".", 1)[-1]
        if not tld and last not in RESERVED:
            return None, f"«.{last}» domen şəkilçisi deyil, fayl adı ola bilər"
        return h, None

    # ------------------------------------------------------------------ analysis
    def analyse(self, raw, use_ai=True):
        t0 = time.time()
        host, problem = self.parse(raw)
        if problem:
            return {"input": raw, "valid": False, "problem": problem}

        sub, sld, tld = F.split_host(host)
        if not tld:
            labels = host.split(".")
            sub, sld, tld = ".".join(labels[:-2]), labels[-2], labels[-1]

        # --- machine learning (two models + ensemble)
        Xt = self.B["tfidf"].transform(self.hv.transform(["^" + host + "$"]))
        Xf = np.array([F.extract(host, self.B["tld_index"])], dtype=np.float32)
        p_lin = clip(self.B["sgd"].predict_proba(Xt)[0, 1])
        p_gb = clip(self.B["hgb"].predict_proba(Xf)[0, 1])
        w = self.B["weight_linear"]
        ml = float(expit(w * logit(p_lin) + (1 - w) * logit(p_gb)))

        # --- rule layer + trusted list
        strong, medium, info = E.analyse(host)
        popular = bool(info)

        # --- decision from ML + rules
        score = max(ml, 0.95) if strong else ml
        if popular:
            verdict, score = "ok", min(score, 0.05)
        elif score >= self.threshold:
            verdict = "MALICIOUS"
        elif score >= 0.35 or len(medium) >= 2 or any(("yazı səhvi" in x or "xüsusi hərf" in x) for x in medium):
            verdict, score = "SUSPICIOUS", max(score, 0.40)
        else:
            verdict = "ok"
        pre_verdict, pre_score = verdict, score

        # --- AI opinion (always asked when a key exists; never changes trusted-list sites)
        ai, ai_effect = None, []
        if use_ai and AIR.load_key():
            ai = AIR.review(host)
            if not popular:
                verdict, score, ai_effect = AIR.combine(verdict, score, ml, ai)

        # --- what decided?
        if popular:
            basis = "Domen dünyanın ən çox açılan 1000 saytı siyahısındadır, buna görə etibarlı sayılır."
        elif ai_effect:
            basis = ai_effect[0] + "."
        elif strong:
            basis = "Güclü qayda siqnalı aşkarlandı (məsələn brend təqlidi), buna görə risk yüksək götürüldü."
        elif pre_verdict == "MALICIOUS":
            basis = "ML modelinin balı qərar həddini aşdı."
        elif pre_verdict == "SUSPICIOUS":
            basis = "Bir neçə zəif əlamət toplandı, tam əmin olmaq üçün əlavə yoxlama tövsiyə olunur."
        else:
            basis = "Nə ML modeli, nə qaydalar, nə də AI ciddi təhlükə əlaməti tapmadı."

        digits = sum(c.isdigit() for c in host)
        return {
            "input": raw, "valid": True, "host": host,
            "subdomain": sub, "sld": sld, "tld": tld, "registered": f"{sld}.{tld}",
            "facts": {"length": len(host), "hyphens": host.count("-"), "digits": digits,
                      "entropy": F.entropy(sld), "labels": host.count(".") + 1},
            "ml": ml, "ml_linear": p_lin, "ml_trees": p_gb, "threshold": self.threshold,
            "strong": strong, "medium": medium, "popular": popular, "popular_note": info[0] if info else "",
            "pre_verdict": pre_verdict, "pre_score": pre_score,
            "verdict": verdict, "score": score, "basis": basis,
            "ai": ai, "ai_effect": ai_effect, "ai_enabled": bool(use_ai and AIR.load_key()),
            "seconds": time.time() - t0,
        }
