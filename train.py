"""Train + evaluate a malicious-domain detector.

Usage: python3 -I train.py <data_root> <out_dir>
  data_root contains data_phish/, data_benign/, data_other/
"""
import gzip
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEED = 42
N_BENIGN = 450_000
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- load
def read_lines(path):
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith(("#", "!")):
                yield line.split()[-1] if " " in line else line


phish = {F.normalize(x) for x in read_lines(f"{DATA}/data_phish/phishing-domains-ACTIVE.txt")}
phish.discard(None)
malw = {F.normalize(x) for x in read_lines(f"{DATA}/data_other/antimalware.txt")}
malw.discard(None)
malw -= phish
log("phishing hosts:", len(phish), "| antimalware hosts:", len(malw))

rows = []
with gzip.open(f"{DATA}/data_benign/crux.csv.gz", "rt", encoding="utf-8", errors="ignore") as f:
    next(f)
    for line in f:
        origin, _, rank = line.rstrip("\n").rpartition(",")
        h = F.normalize(origin)
        if h:
            rows.append((h, int(rank)))
benign = pd.DataFrame(rows, columns=["host", "rank"]).drop_duplicates("host")
log("CrUX hosts:", len(benign))

mal_all = phish | malw
mal_regs = {F.registered_domain(h) for h in mal_all}
benign["reg"] = benign["host"].map(F.registered_domain)
before = len(benign)
benign = benign[~benign["host"].isin(mal_all) & ~benign["reg"].isin(mal_regs)]
log(f"benign removed because host/registered-domain appears in malicious lists: {before - len(benign)}")
benign = benign.sample(n=min(N_BENIGN, len(benign)), random_state=SEED)

mal = pd.DataFrame({"host": sorted(mal_all)})
mal["source"] = np.where(mal["host"].isin(phish), "phishing", "antimalware")
mal["reg"] = mal["host"].map(F.registered_domain)
mal["rank"] = -1
mal["label"] = 1
benign["source"] = "benign"
benign["label"] = 0
df = pd.concat([mal, benign[["host", "reg", "rank", "source", "label"]]], ignore_index=True)
log("dataset:", df["label"].value_counts().to_dict())

# split by hash of registered domain -> no registered domain appears in two splits
def bucket(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 100


b = df["reg"].map(bucket)
df["split"] = np.where(b < 70, "train", np.where(b < 85, "val", "test"))
log(df.groupby(["split", "label"]).size().unstack().to_string())

# ---------------------------------------------------------------- features
tr = df[df.split == "train"]
tld_counts = tr["host"].map(lambda h: F.split_host(h)[2]).value_counts()
tld_index = {t: i + 1 for i, t in enumerate(tld_counts.index[: F.TLD_VOCAB_SIZE])}
Xf = np.array([F.extract(h, tld_index) for h in df["host"]], dtype=np.float32)
log("handcrafted features:", Xf.shape)

hv = HashingVectorizer(analyzer="char", ngram_range=(2, 5), n_features=2 ** 21, alternate_sign=False,
                       norm=None, dtype=np.float32, lowercase=False)
Xh = hv.transform(["^" + h + "$" for h in df["host"]])
log("hashed n-grams:", Xh.shape, "nnz", Xh.nnz)

m = {k: (df.split == k).values for k in ("train", "val", "test")}
y = df["label"].values
tfidf = TfidfTransformer(sublinear_tf=True).fit(Xh[m["train"]])
Xt = tfidf.transform(Xh)

# ---------------------------------------------------------------- models
sgd = SGDClassifier(loss="log_loss", alpha=2e-7, max_iter=30, tol=1e-4, random_state=SEED)
sgd.fit(Xt[m["train"]], y[m["train"]])
log("char-ngram linear model trained")

hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, max_leaf_nodes=63,
                                     categorical_features=[len(F.FEATURE_NAMES) - 1],
                                     early_stopping=True, validation_fraction=0.1, random_state=SEED)
hgb.fit(Xf[m["train"]], y[m["train"]])
log("gradient boosting trained, iterations:", hgb.n_iter_)


def p_lin(i):
    return sgd.predict_proba(Xt[i])[:, 1]


def p_gb(i):
    return hgb.predict_proba(Xf[i])[:, 1]


def clip(p):
    return np.clip(p, 1e-6, 1 - 1e-6)


def ens(pl, pg, w):
    return expit(w * logit(clip(pl)) + (1 - w) * logit(clip(pg)))


val_l, val_g = p_lin(m["val"]), p_gb(m["val"])
best_w, best = 0.5, -1
for w in np.linspace(0, 1, 11):
    ap = average_precision_score(y[m["val"]], ens(val_l, val_g, w))
    if ap > best:
        best, best_w = ap, w
log("ensemble weight (linear share):", round(best_w, 2), "val PR-AUC", round(best, 5))

# threshold: highest recall subject to val FPR <= 1%
pv = ens(val_l, val_g, best_w)
fpr, tpr, thr = roc_curve(y[m["val"]], pv)
ok = np.where(fpr <= 0.01)[0]
threshold = float(thr[ok[-1]])
log("threshold (val FPR<=1%):", round(threshold, 4))

# ---------------------------------------------------------------- test report
te = df[m["test"]].copy()
yt = y[m["test"]]
pl, pg = p_lin(m["test"]), p_gb(m["test"])
pe = ens(pl, pg, best_w)
te["score"] = pe
te["pred"] = (pe >= threshold).astype(int)


def tpr_at(fpr_target, yy, pp):
    f, t, _ = roc_curve(yy, pp)
    return float(t[np.where(f <= fpr_target)[0][-1]])


def block(name, p):
    pr = (p >= threshold).astype(int) if name == "ensemble" else (p >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": round(roc_auc_score(yt, p), 5),
        "pr_auc": round(average_precision_score(yt, p), 5),
        "tpr@fpr1%": round(tpr_at(0.01, yt, p), 4),
        "tpr@fpr0.1%": round(tpr_at(0.001, yt, p), 4),
        "precision": round(precision_score(yt, pr), 4),
        "recall": round(recall_score(yt, pr), 4),
        "f1": round(f1_score(yt, pr), 4),
    }


res = {"models": [block("char_ngram_linear", pl), block("lexical_gradient_boosting", pg), block("ensemble", pe)]}
tn, fp, fn, tp = confusion_matrix(yt, te["pred"]).ravel()
res["confusion_matrix_ensemble"] = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
res["fpr"] = round(fp / (fp + tn), 4)
res["by_source_recall"] = te[te.label == 1].groupby("source")["pred"].mean().round(4).to_dict()
bn = te[te.label == 0].copy()
bn["rank_bucket"] = pd.cut(bn["rank"], [0, 1e3, 1e4, 1e5, 5e5, 1e6 + 1],
                           labels=["<=1k", "1k-10k", "10k-100k", "100k-500k", "500k-1M"])
res["benign_fpr_by_crux_rank"] = bn.groupby("rank_bucket", observed=True)["pred"].mean().round(4).to_dict()
res["benign_fpr_by_crux_rank"] = {str(k): v for k, v in res["benign_fpr_by_crux_rank"].items()}
fpr_ = fp / (fp + tn)
tpr_ = tp / (tp + fn)
res["precision_if_malicious_prevalence"] = {
    f"{int(pi * 100)}%": round(tpr_ * pi / (tpr_ * pi + fpr_ * (1 - pi)), 4) for pi in (0.5, 0.1, 0.02)}
res["data"] = {"train": int(m["train"].sum()), "val": int(m["val"].sum()), "test": int(m["test"].sum()),
               "malicious_total": int((y == 1).sum()), "benign_total": int((y == 0).sum()),
               "phishing_hosts": len(phish), "antimalware_hosts": len(malw),
               "threshold": round(threshold, 4), "ensemble_linear_weight": round(float(best_w), 2)}
log(json.dumps(res, indent=1))

imp_idx = np.argsort(-np.abs(np.corrcoef(Xf[m["train"]].T, y[m["train"]])[-1, :-1]))[:10]
res["top_features_by_abs_corr"] = [F.FEATURE_NAMES[i] for i in imp_idx]

with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(res, f, indent=2)
te.sort_values("score", ascending=False)[["host", "label", "source", "rank", "score", "pred"]].to_csv(
    f"{OUT}/test_predictions.csv", index=False)
te[(te.label == 0) & (te.pred == 1)].sort_values("score", ascending=False).head(300)[
    ["host", "rank", "score"]].to_csv(f"{OUT}/false_positives_sample.csv", index=False)
te[(te.label == 1) & (te.pred == 0)].sort_values("score").head(300)[
    ["host", "source", "score"]].to_csv(f"{OUT}/false_negatives_sample.csv", index=False)

joblib.dump({"hv_params": hv.get_params(), "tfidf": tfidf, "sgd": sgd, "hgb": hgb, "tld_index": tld_index,
             "weight_linear": float(best_w), "threshold": threshold, "feature_names": F.FEATURE_NAMES,
             "trained_on": "2026-11-22"}, f"{OUT}/domain_model.joblib", compress=3)
log("saved model + reports to", OUT)
