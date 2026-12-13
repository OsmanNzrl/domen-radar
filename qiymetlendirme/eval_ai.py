"""Does the Gemini second opinion actually help?  Measured on LABELLED test domains.

Takes domains from the "grey zone" (ML score between 0.35 and the decision threshold 0.787: exactly the domains our
model is unsure about), asks Gemini about each, applies the same combination rules as predict.py and compares
the outcome with the true labels (1 = malicious from blocklists, 0 = benign from CrUX).

Usage:   python eval_ai.py [--n 150] [--sleep 0.5] [--seed 1]
Needs:   gemini_key.txt (or GEMINI_API_KEY) and internet access. Answers are cached (ai_cache.json), re-runs are free.
Output:  summary on screen + eval_ai_results.csv
Note:    Only ML scores are used here (the rule layer is not involved), the test file does not store rule outputs.
"""
import argparse
import csv
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ai_review as AIR  # noqa: E402


def main(argv=None, review_fn=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--sleep", type=float, default=0.5, help="pause between API calls (seconds)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default=os.path.join(HERE, "test_predictions.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_ai_results.csv"))
    a = ap.parse_args(argv)
    review = review_fn or AIR.review
    if review_fn is None and not AIR.load_key():
        sys.exit("Gemini açarı tapılmadı (gemini_key.txt və ya GEMINI_API_KEY).")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rows = []
    with open(a.data, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sc = float(r["score"])
            if 0.35 <= sc < 0.7869:
                rows.append((r["host"], int(r["label"]), sc))
    if not rows:
        sys.exit("Boz zonada domen tapılmadı.")
    mal_share = sum(l for _, l, _ in rows) / len(rows)
    random.Random(a.seed).shuffle(rows)
    sample = rows[: a.n]
    print(f"Boz zonada {len(rows)} test domeni var; onların {mal_share:.0%}-i həqiqətən zərərlidir.")
    print(f"{len(sample)} domen Gemini-yə göndərilir...\n")

    out, errs = [], 0
    stat = dict(up_ok=0, up_bad=0, down_ok=0, down_bad=0, same=0)
    raw = {"malicious": [0, 0], "suspicious": [0, 0], "benign": [0, 0]}  # verdict -> [label0, label1]
    for i, (h, label, sc) in enumerate(sample, 1):
        ai = review(h)
        if "error" in ai:
            errs += 1
            out.append([h, label, f"{sc:.3f}", "error", "", "", "", ai["error"]])
            if errs >= 5 and errs == i:
                sys.exit(f"İlk {errs} sorğu uğursuz oldu, dayandırıldı: {ai['error']}")
            continue
        final, _, _ = AIR.combine("SUSPICIOUS", sc, sc, ai)
        raw[ai["verdict"]][label] += 1
        if final == "MALICIOUS":
            stat["up_ok" if label == 1 else "up_bad"] += 1
        elif final == "ok":
            stat["down_ok" if label == 0 else "down_bad"] += 1
        else:
            stat["same"] += 1
        out.append([h, label, f"{sc:.3f}", ai["verdict"], f"{ai['confidence']:.2f}", ai["brand"], final, ai["reasons"]])
        if review_fn is None:
            time.sleep(a.sleep)
        if i % 25 == 0:
            print(f"  {i}/{len(sample)}")

    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host", "true_label", "ml_score", "ai_verdict", "ai_confidence", "ai_brand", "final_after_combine", "ai_note"])
        w.writerows(out)

    done = len(sample) - errs
    print(f"\nCavab alınan: {done}, xəta: {errs}\n")
    print("Gemini-nin xam rəyi (sətir = AI-ın dediyi, sütun = gerçək):")
    print(f"  {'AI dedi':12} {'gerçək təmiz':>13} {'gerçək zərərli':>15}")
    for v, (c0, c1) in raw.items():
        print(f"  {v:12} {c0:>13} {c1:>15}")
    ai_mal = raw["malicious"][0] + raw["malicious"][1]
    ai_ben = raw["benign"][0] + raw["benign"][1]
    if ai_mal:
        print(f"\n  «malicious» dedikləri doğru çıxdı: {raw['malicious'][1] / ai_mal:.0%} ({raw['malicious'][1]}/{ai_mal})")
    if ai_ben:
        print(f"  «benign» dedikləri doğru çıxdı:    {raw['benign'][0] / ai_ben:.0%} ({raw['benign'][0]}/{ai_ben})")
    print(f"  (müqayisə üçün: boz zonada təsadüfi seçilən domenin zərərli olma ehtimalı {mal_share:.0%})")
    print("\nBirləşdirmə qaydası tətbiq olunsa (şübhəli -> təhlükəli / təmiz):")
    print(f"  ŞÜBHƏLİ → TƏHLÜKƏLİ: düzgün {stat['up_ok']}, SƏHV {stat['up_bad']}")
    print(f"  ŞÜBHƏLİ → TƏMİZ:     düzgün {stat['down_ok']}, SƏHV {stat['down_bad']}")
    print(f"  dəyişməyən (ŞÜBHƏLİ qalır): {stat['same']}")
    print("\nOxunuşu: SƏHV rəqəmləri 0-a nə qədər yaxındırsa, AI qərarlara bir o qədər təhlükəsiz qoşula bilər.")
    print(f"Ətraflı: {a.out}")


if __name__ == "__main__":
    main()
