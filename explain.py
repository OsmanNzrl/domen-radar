"""Rule layer: look-alike / homograph / typosquat detection + human-readable reasons.

These are heuristic indicators computed alongside the ML score. They are NOT the model's
internals, they are independent signals that explain why a domain looks suspicious.
"""
import os
import re
import unicodedata

import features as F

HERE = os.path.dirname(os.path.abspath(__file__))

# characters that are visually confusable with latin letters (cyrillic / greek / misc)
HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ѕ": "s", "ј": "j",
    "ԁ": "d", "һ": "h", "ӏ": "l", "ɡ": "g", "ο": "o", "ν": "v", "α": "a", "ρ": "p", "τ": "t", "ı": "i",
    "ё": "e", "к": "k", "м": "m", "н": "h", "т": "t", "в": "b",
}
# 1 can be 'i' or 'l', so i/l/1/| all collapse to one class when comparing
CANON = str.maketrans({"1": "l", "i": "l", "|": "l", "!": "l", "0": "o", "3": "e", "5": "s", "$": "s",
                       "@": "a", "6": "g", "9": "g"})
SCRIPT_RE = re.compile(r"[^\x00-\x7f]")

GENERIC = {"login", "online", "account", "secure", "signin", "mail", "email", "shop", "store", "news", "bank", "cloud",
           "portal", "search", "games", "music", "video", "phone", "money", "health", "travel", "download", "support", "service"}
EXTRA_KW = ["delivery", "notice", "parcel", "tracking", "refund", "statement", "session", "webmail", "reset", "authent"]

_refs = None  # host -> rank
_ref_regs = set()
_brand_regs = None  # canon sld -> (sld, registered domain, rank)
_risky = None


def _load():
    global _refs, _brand_regs, _risky, _ref_regs
    if _refs is not None:
        return
    _refs, _brand_regs = {}, {}
    p = os.path.join(HERE, "top_domains.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            h, _, r = line.strip().partition(",")
            _refs[h] = int(r)
            reg = F.registered_domain(h)
            _ref_regs.add(reg)
            sld = reg.split(".")[0]
            if len(sld) >= 4:
                key = canon(sld)
                if key not in _brand_regs or _refs[h] < _brand_regs[key][2]:
                    _brand_regs[key] = (sld, reg, _refs[h])
    g = os.path.join(HERE, "generic_words.txt")
    if os.path.exists(g):
        GENERIC.update(open(g).read().split())
    q = os.path.join(HERE, "risky_tlds.txt")
    _risky = set(open(q).read().split()) if os.path.exists(q) else set()


def decode_idna(label):
    if label.startswith("xn--"):
        try:
            return label.encode("ascii").decode("idna")
        except Exception:
            return label
    return label


def deaccent(s):
    s = "".join(HOMOGLYPHS.get(c, c) for c in s)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def canon(s):
    s = deaccent(s.lower()).translate(CANON)
    return s.replace("rn", "m").replace("vv", "w")


def within_one_edit(a, b):
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = j = 0
    edits = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            edits += 1
            if edits > 1:
                return False
            if la == lb:
                i += 1
            j += 1
    return edits + (lb - j) + (la - i) <= 1


def lev(a, b, limit=2):
    """Levenshtein distance, returns limit+1 if larger than limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


PLATFORMS = {"herokuapp", "netlify", "vercel", "duckdns", "firebaseapp", "appspot", "blogspot", "wixsite", "weebly",
             "azurewebsites", "cloudfront", "godaddysites", "myshopify", "000webhostapp"}


def decode_idna_host(h):
    return ".".join(decode_idna(l) for l in h.split("."))


def analyse(host):
    """Return (strong_reasons, medium_reasons, info_notes)."""
    _load()
    strong, medium, info = [], [], []
    sub, sld, tld = F.split_host(host)
    labels = host.split(".")
    if not tld:
        sub, sld, tld = ".".join(labels[:-2]), labels[-2], labels[-1]
    reg = f"{sld}.{tld}"
    is_idn = any(l.startswith("xn--") for l in labels)

    if host in _refs:
        info.append(f"məşhur saytdır (dünyada ən çox açılan {_refs[host]} saytdan biridir)")
        return strong, medium, info

    sld_u = decode_idna(sld)
    sld_cmp = canon(sld_u)

    # 1) IDN / homograph
    if is_idn:
        decoded = decode_idna_host(host)
        scripts = {unicodedata.name(c, "X").split()[0] for c in sld_u if c.isalpha()}
        mixed = "LATIN" in scripts and len(scripts - {"LATIN"}) > 0  # e.g. latin + cyrillic in ONE label
        if mixed:
            strong.append(f"adda iki fərqli əlifbanın hərfləri qarışdırılıb (məsələn latın a əvəzinə kiril а): «{decoded}». Gözlə eyni görünür, amma fərqli hərfdir, bu saxta sayt hiyləsidir")
        else:
            medium.append(f"adda xüsusi hərf var («{decoded}»). Belə hərflər adi hərfə oxşayıb adamı aldada bilər, yoxlayın")

    # 2) look-alike of a popular brand
    hit = _brand_regs.get(sld_cmp)
    if reg in _ref_regs:
        pass
    elif hit and reg != hit[1]:
        why = "xüsusi simvollar" if is_idn else "rəqəm/hərf əvəzləməsi"
        if sld_u != hit[0]:
            strong.append(f"«{hit[1]}» saytını təqlid edir: «{sld_u}» adı ona oxşadılıb (" + ("xüsusi hərf istifadə olunub" if is_idn else "hərf əvəzinə rəqəm/simvol yazılıb") + ")")
    elif len(sld_cmp) >= 6:
        for key, (bs, breg, rank) in _brand_regs.items():
            if rank <= 1000 and bs not in GENERIC and abs(len(key) - len(sld_cmp)) <= 1 and len(key) >= 6 and key != sld_cmp and within_one_edit(sld_cmp, key):
                if reg != breg:
                    medium.append(f"«{breg}» saytının yazı səhvinə oxşayır: «{sld}» ↔ «{bs}»")
                break

    if is_idn and not strong and reg not in _ref_regs:
        for l in labels:
            if not l.startswith("xn--"):
                continue
            dec = decode_idna(l)
            sk = canon(dec)
            if len(sk) < 6:
                continue
            found = False
            for key, (bs, breg, rank) in _brand_regs.items():
                if bs in GENERIC or len(key) < 6 or abs(len(key) - len(sk)) > 2:
                    continue
                if lev(sk, key, 1 if len(key) < 9 else 2) <= (1 if len(key) < 9 else 2):
                    strong.append(f"«{breg}» saytını təqlid edir: ad «{dec}» kimi görünür və xüsusi hərflə «{bs}»-ə oxşadılıb, amma həqiqi domen «{reg}»-dir")
                    found = True
                    break
            if found:
                break

    # 3) brand (or look-alike of a brand) used as a token while the real domain is someone else's
    if reg not in _ref_regs and not strong:
        for tok in [t for t in re.split(r"[.\-_]", decode_idna_host(host)) if len(t) >= 5]:
            hit = _brand_regs.get(canon(tok))
            if not hit:
                continue
            bs, breg, rank = hit
            if bs in GENERIC or sld == bs:
                continue
            if tok == bs:
                if (len(bs) >= 7 and rank <= 10000) or (len(bs) >= 5 and rank <= 2000):
                    where = "alt domendə" if tok in sub else "domen adında"
                    strong.append(f"«{bs}» ({breg}) adı {where} işlədilib, amma bu domen {breg} deyil, «{reg}»-dir")
                    break
            elif len(bs) >= 5:
                strong.append(f"«{tok}» adı «{breg}» saytına oxşadılıb (hərf əvəzinə rəqəm/simvol yazılıb), amma həqiqi domen «{reg}»-dir")
                break
    if reg not in _ref_regs and not strong:
        for b in F.BRANDS:
            if len(b) >= 5 and sld != b and (b in sub or b in sld):
                medium.append(f"«{b}» brend sözü adın içindədir, amma domen həmin şirkətə məxsus deyil")
                break

    # 4) lexical indicators
    host_l = host.replace("xn--", "")
    kws = [k for k in F.PHISH_KEYWORDS + EXTRA_KW if k in host_l and len(k) >= 5]
    if kws:
        medium.append("şübhəli sözlər var: " + ", ".join(sorted(set(kws))[:4]))
    if host_l.count("-") >= 2:
        medium.append(f"adda çox defis var ({host_l.count('-')}); saxta saytlarda belə uzun, defisli adlar çox olur")
    if sub and sub.count(".") >= 2:
        medium.append(f"alt domen zənciri çox uzundur ({sub.count('.') + 1} hissə)")
    if len(host) > 45:
        medium.append(f"domen çox uzundur ({len(host)} simvol)")
    digits = sum(c.isdigit() for c in sld)
    if digits >= 4 or (digits >= 2 and sum(c.isalpha() for c in sld) >= 2 and len(sld) >= 8):
        medium.append("adda hərf və rəqəm qarışıb")
    if not is_idn and not strong and re.search(r"[a-z][013458][a-z]", sld) and sum(ch.isalpha() for ch in sld) >= 4 and sum(ch.isdigit() for ch in sld) <= 2:
        medium.append("hərf əvəzinə rəqəm yazılıb (məsələn m0ney)")
    if not is_idn and not strong:
        for tok in re.split(r"[-_]", sld):  # judge each word separately, hyphens/underscores are not "random"
            if len(tok) >= 8 and sum(c in F.VOWELS for c in tok) / len(tok) < 0.3 and (F.entropy(tok) >= 3.0 or F.CONS_RUN_RE.search(tok)):
                medium.append(f"«{tok}» təsadüfi hərf yığınına oxşayır (avtomatik yaradılmış ola bilər)")
                break
    for tok in re.split(r"[.\-_]", host_l):
        if tok in PLATFORMS:
            if tld.split(".")[0] == tok:
                if tld not in _risky:
                    medium.append(f"pulsuz hostinq saytındadır («{tld}»); belə yerlərdə saxta saytlar çox olur")
            else:
                medium.append(f"«{tok}» adı işlədilib, amma bu həqiqi «{tok}» platforması deyil")
            break
    if any("brend sözü" in m for m in medium) and kws and not strong:
        strong.append("məşhur şirkət adı + şübhəli sözlər (" + ", ".join(sorted(set(kws))[:3]) + ") birlikdədir, amma domen həmin şirkətə məxsus deyil")
    if tld in _risky:
        medium.append(f"«.{tld}» şəkilçisi zərərli saytlarda çox rast gəlinir")
    return strong, medium, info
