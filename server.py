"""Domen Radar: kiçik yerli veb server.

Brauzerdə interfeys açır, arxa planda eyni engine.py (ML + qaydalar + Gemini AI) işləyir.
Yalnız bu kompüterdən (127.0.0.1) əlçatandır.
"""
import json
import os
import sys
import threading
import time
from collections import defaultdict, deque
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("Model yüklənir, bir az gözləyin...")
import ai_review as AIR  # noqa: E402
from engine import Detector  # noqa: E402

DET = Detector()
LOCK = threading.Lock()
WEB = os.path.join(HERE, "web")
PORTS = list(range(8765, 8785))
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}

# --- Render (açıq internet) rejimi: PORT mühit dəyişəni varsa aktivdir
ON_RENDER = bool(os.environ.get("PORT"))
RATE_WINDOW = 600                                   # saniyə
RATE_MAX = int(os.environ.get("RATE_MAX", "40"))    # bir IP üçün pəncərədə ümumi sorğu
AI_RATE_MAX = int(os.environ.get("AI_RATE_MAX", "15"))  # bir IP üçün pəncərədə AI sorğusu
AI_DAILY_MAX = int(os.environ.get("AI_DAILY_MAX", "300"))  # bütün sayt üçün gündəlik AI sorğusu
_hits = defaultdict(deque)
_ai_hits = defaultdict(deque)
_ai_day = {"day": "", "n": 0}
_rl_lock = threading.Lock()


def _allow(store, ip, limit):
    now = time.time()
    with _rl_lock:
        q = store[ip]
        while q and now - q[0] > RATE_WINDOW:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        if len(store) > 5000:  # yaddaşın şişməsinin qarşısı
            for k in [k for k, v in store.items() if not v]:
                store.pop(k, None)
        return True


def _ai_day_ok():
    today = time.strftime("%Y-%m-%d", time.gmtime())
    with _rl_lock:
        if _ai_day["day"] != today:
            _ai_day.update(day=today, n=0)
        if _ai_day["n"] >= AI_DAILY_MAX:
            return False
        _ai_day["n"] += 1
        return True


def load_meta():
    meta = {"total": 848268, "malicious": 398268, "benign": 450000, "roc_auc": 0.950, "recall": 0.688,
            "precision": 0.984, "fpr": 0.010}
    try:
        with open(os.path.join(HERE, "qiymetlendirme", "metrics.json"), encoding="utf-8") as f:
            m = json.load(f)
        d = m["data"]
        ens = [x for x in m["models"] if x["model"] == "ensemble"][0]
        meta.update(malicious=d["malicious_total"], benign=d["benign_total"],
                    total=d["malicious_total"] + d["benign_total"], roc_auc=ens["roc_auc"],
                    recall=ens["recall"], precision=ens["precision"], fpr=m["fpr"])
    except Exception:
        pass
    return meta


META = load_meta()


def status():
    key = bool(AIR.load_key())
    return {"ai_enabled": key, "ai_model": AIR.DEFAULT_MODEL if key else "", "threshold": DET.threshold, **META}


class Handler(BaseHTTPRequestHandler):
    server_version = "DomenRadar/1.0"

    def log_message(self, fmt, *args):  # sakit rejim
        pass

    def _host_ok(self):
        if ON_RENDER:
            return True
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ALLOWED_HOSTS

    def _ip(self):
        xff = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        return xff or self.client_address[0]

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, default=float).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "icazə yoxdur"})
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/healthz":
            return self._send(200, {"ok": True})
        if path == "/api/status":
            return self._send(200, status())
        self._send(404, {"error": "tapılmadı"})

    def do_POST(self):
        if not self._host_ok():
            return self._send(403, {"error": "icazə yoxdur"})
        if self.path != "/api/analyze":
            return self._send(404, {"error": "tapılmadı"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 4096:
                return self._send(400, {"error": "yanlış sorğu ölçüsü"})
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            raw = str(data.get("domain", ""))[:300]
            use_ai = bool(data.get("ai", True))
        except Exception:
            return self._send(400, {"error": "yanlış sorğu"})
        if ON_RENDER:
            ip = self._ip()
            if not _allow(_hits, ip, RATE_MAX):
                return self._send(429, {"error": "çox sorğu göndərdiniz, bir neçə dəqiqə sonra yenidən cəhd edin"})
            if use_ai and not (_allow(_ai_hits, ip, AI_RATE_MAX) and _ai_day_ok()):
                use_ai = False  # AI limiti dolub: ML və qaydalarla davam edir
        try:
            with LOCK:
                res = DET.analyse(raw, use_ai=use_ai)
            self._send(200, res)
        except Exception as e:  # istifadəçiyə anlaşıqlı xəta
            self._send(500, {"error": f"daxili xəta: {type(e).__name__}: {e}"})


def main():
    srv = None
    if ON_RENDER:
        srv = ThreadingHTTPServer(("0.0.0.0", int(os.environ["PORT"])), Handler)
    for port in ([] if ON_RENDER else PORTS):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if srv is None:
        print("[XƏTA] 8765-8784 portlarının hamısı məşğuldur.")
        sys.exit(1)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"\nDomen Radar işləyir: {url}")
    print("Bağlamaq üçün bu pəncərədə Ctrl+C basın və ya pəncərəni bağlayın.\n")
    if not ON_RENDER:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nBağlandı.")


if __name__ == "__main__":
    main()
