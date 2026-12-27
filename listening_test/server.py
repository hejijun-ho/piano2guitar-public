"""Listening-test web server (Python standard library only; runs on the small home server behind the router).

    python server.py --port 8082 --site site --data data --key key.json

Public:  GET /                    the test page          GET /audio/<id>.mp3   stimuli (ids are opaque)
         GET /manifest.json       ids grouped by song    POST /api/submit      one finished questionnaire (JSON)
         GET /api/count           number of submissions (shown on the thank-you screen)
Private (needs ?key=<admin key>, stored in <data>/admin_key.txt, created on first start):
         GET /api/summary         per-system means / 95% CI / n, difficulty ranking, seams, style, screening
         GET /api/export.csv      every rating, one row per (respondent, clip, question)
         GET /api/raw.jsonl       raw submissions
Every submission is appended as one line to <data>/responses.jsonl (several respondents at once are fine; a lock
serialises writes). No IP address or other identifying data is stored; respondents choose an optional nickname.
"""
import argparse
import csv
import io
import json
import math
import os
import re
import secrets
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8082)
ap.add_argument("--site", default="site")
ap.add_argument("--data", default="data")
ap.add_argument("--key", default="key.json", help="private clip -> system mapping (never served)")
args = ap.parse_args()
os.makedirs(args.data, exist_ok=True)
RESP = os.path.join(args.data, "responses.jsonl")
KEYF = os.path.join(args.data, "admin_key.txt")
if not os.path.exists(KEYF):
    open(KEYF, "w").write(secrets.token_urlsafe(16))
ADMIN = open(KEYF).read().strip()
LOCK = threading.Lock()
SITE = os.path.abspath(args.site)
ID = re.compile(r"^[0-9a-f]{12}$")
MAX_BODY = 512 * 1024
Q_MOS = ["same_song", "melody_clear", "harmony_good", "natural_guitar", "overall"]


def load_key():
    try:
        return json.load(open(args.key))["clips"]
    except Exception:
        return {}


def read_all():
    if not os.path.exists(RESP):
        return []
    out = []
    with open(RESP) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def ci(v):
    n = len(v)
    if n == 0:
        return {"n": 0}
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 3), "ci95": round(1.96 * sd / math.sqrt(n), 3) if n > 1 else None, "n": n}


def passed_screen(sub, key):
    """Attention check. Round 1: the 'catch' clip (another song) must not be rated >= 4 on 'same song'.
    Round 2: the pair made of one clip twice must be answered 'same'."""
    for p in sub.get("pairs", []):
        o = p.get("order") or []
        if len(o) == 2 and o[0] == o[1]:
            return p.get("simpler") == "same"
    for r in sub.get("mos", []):
        if key.get(r.get("clip"), {}).get("system") == "catch":
            v = r.get("same_song")
            return v is not None and v <= 3
    return True


def summary():
    key = load_key()
    subs = read_all()
    keep = [s for s in subs if passed_screen(s, key)]
    out = {"submissions": len(subs), "passed_attention_check": len(keep), "systems": {}, "preferred": {},
           "difficulty": {}, "long": {}, "style": {}, "pairs": {}, "background": {}}
    acc = {}
    for s in keep:
        for r in s.get("mos", []):
            sysn = key.get(r.get("clip"), {}).get("system", "?")
            for q in Q_MOS:
                if isinstance(r.get(q), (int, float)):
                    acc.setdefault(sysn, {}).setdefault(q, []).append(r[q])
        for p in s.get("preferred", []):
            sysn = key.get(p.get("clip"), {}).get("system", "?")
            out["preferred"][sysn] = out["preferred"].get(sysn, 0) + 1
        for d in s.get("difficulty", []):
            ranks = {key.get(c, {}).get("system", "?"): rk for c, rk in d.get("ranks", {}).items()}
            if set(ranks) >= {"beg", "int", "adv"}:
                ok = ranks["beg"] < ranks["int"] < ranks["adv"]
                pairs = [ranks["beg"] < ranks["int"], ranks["int"] < ranks["adv"], ranks["beg"] < ranks["adv"]]
                out["difficulty"].setdefault("fully_ordered", []).append(int(ok))
                out["difficulty"].setdefault("pairwise_ordered", []).append(sum(pairs) / 3)
            for c, v in d.get("same_song", {}).items():
                lv = key.get(c, {}).get("system", "?")
                out["difficulty"].setdefault(f"same_song_{lv}", []).append(v)
        for p in s.get("pairs", []):  # round 2: which of two versions sounds simpler
            o = p.get("order") or []
            if len(o) != 2 or o[0] == o[1]:
                continue
            a_, b_ = (key.get(c, {}).get("system", "?") for c in o)
            name = " vs ".join(sorted((a_, b_)))
            pick = {"A": a_, "B": b_}.get(p.get("simpler"), "same")
            out["pairs"].setdefault(name, {}).setdefault(pick, 0)
            out["pairs"][name][pick] += 1
        for lg in s.get("long", []):
            for q in ("seams_smooth", "overall"):
                if isinstance(lg.get(q), (int, float)):
                    out["long"].setdefault(q, []).append(lg[q])
            if lg.get("noticed_jump") is not None:
                out["long"].setdefault("noticed_jump", []).append(int(lg["noticed_jump"]))
            if lg.get("style"):
                out["style"][lg["style"]] = out["style"].get(lg["style"], 0) + 1
            if isinstance(lg.get("style_fit"), (int, float)):
                out["long"].setdefault("style_fit", []).append(lg["style_fit"])
        bg = s.get("background", {})
        for k in ("training", "guitar", "device"):
            if bg.get(k):
                out["background"].setdefault(k, {}).setdefault(bg[k], 0)
                out["background"][k][bg[k]] += 1
    out["systems"] = {sysn: {q: ci(v) for q, v in qs.items()} for sysn, qs in acc.items()}
    out["difficulty"] = {k: ci(v) for k, v in out["difficulty"].items()}
    out["long"] = {k: ci(v) for k, v in out["long"].items()}
    return out


def export_csv():
    key = load_key()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["respondent", "submitted", "passed_check", "part", "song_sid", "system", "clip", "question", "value"])
    for s in read_all():
        rid, ts, ok = s.get("_id"), s.get("_received"), passed_screen(s, key)
        for r in s.get("mos", []):
            k = key.get(r.get("clip"), {})
            for q in Q_MOS:
                if r.get(q) is not None:
                    w.writerow([rid, ts, ok, "mos", k.get("sid"), k.get("system"), r.get("clip"), q, r[q]])
        for p in s.get("preferred", []):
            k = key.get(p.get("clip"), {})
            w.writerow([rid, ts, ok, "preferred", k.get("sid"), k.get("system"), p.get("clip"), "preferred", 1])
        for d in s.get("difficulty", []):
            for c, rk in d.get("ranks", {}).items():
                k = key.get(c, {})
                w.writerow([rid, ts, ok, "difficulty", k.get("sid"), k.get("system"), c, "complexity_rank", rk])
            for c, v in d.get("same_song", {}).items():
                k = key.get(c, {})
                w.writerow([rid, ts, ok, "difficulty", k.get("sid"), k.get("system"), c, "same_song", v])
        for p in s.get("pairs", []):
            o = p.get("order") or []
            if len(o) == 2:
                ka, kb = key.get(o[0], {}), key.get(o[1], {})
                w.writerow([rid, ts, ok, "pair", ka.get("sid"), f"{ka.get('system')}|{kb.get('system')}", "|".join(o),
                            "simpler", {"A": ka.get("system"), "B": kb.get("system")}.get(p.get("simpler"), "same")])
        for lg in s.get("long", []):
            k = key.get(lg.get("clip"), {})
            for q in ("seams_smooth", "noticed_jump", "style", "style_fit", "overall"):
                if lg.get(q) is not None:
                    w.writerow([rid, ts, ok, "long", k.get("sid"), k.get("system"), lg.get("clip"), q, lg[q]])
    return buf.getvalue()


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=SITE, **kw)

    def log_message(self, fmt, *a):  # no IPs in the logs
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _audio(self, path):
        """mp3 with HTTP Range support (Safari / iOS refuse to play media from servers without 206 responses)."""
        if not os.path.exists(path):
            return self._send(404, b"not found", "text/plain")
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        a, b = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip()) if rng else None
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                a = int(m.group(1))
                b = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:  # suffix range: last N bytes
                a = max(0, size - int(m.group(2)))
            if a > b or a >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(a)
            self.wfile.write(f.read(b - a + 1))

    def do_HEAD(self):
        u = urlparse(self.path)
        if u.path.startswith("/audio/"):
            name = u.path[len("/audio/"):]
            if name.endswith(".mp3") and ID.match(name[:-4]):
                return self._audio(os.path.join(SITE, "audio", name))
        return self._send(404, b"", "text/plain")

    def _admin(self, q):
        return secrets.compare_digest(q.get("key", [""])[0], ADMIN)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/api/count":
            return self._send(200, json.dumps({"n": len(read_all())}).encode())
        if u.path.startswith("/api/"):
            if not self._admin(q):
                return self._send(403, b'{"error":"forbidden"}')
            if u.path == "/api/summary":
                return self._send(200, json.dumps(summary(), ensure_ascii=False, indent=1).encode())
            if u.path == "/api/export.csv":
                return self._send(200, export_csv().encode("utf-8-sig"), "text/csv; charset=utf-8")
            if u.path == "/api/raw.jsonl":
                return self._send(200, open(RESP, "rb").read() if os.path.exists(RESP) else b"",
                                  "application/x-ndjson")
            return self._send(404, b'{"error":"not found"}')
        if u.path.startswith("/audio/"):
            name = u.path[len("/audio/"):]
            if not (name.endswith(".mp3") and ID.match(name[:-4])):
                return self._send(404, b"not found", "text/plain")
            return self._audio(os.path.join(SITE, "audio", name))
        elif u.path not in ("/", "/index.html", "/manifest.json", "/app.js", "/style.css", "/favicon.ico"):
            return self._send(404, b"not found", "text/plain")
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/submit":
            return self._send(404, b'{"error":"not found"}')
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self._send(413, b'{"error":"bad size"}')
        try:
            sub = json.loads(self.rfile.read(n))
            assert isinstance(sub, dict)
        except Exception:
            return self._send(400, b'{"error":"bad json"}')
        sub["_id"] = str(uuid.uuid4())
        sub["_received"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with LOCK, open(RESP, "a") as f:
            f.write(json.dumps(sub, ensure_ascii=False) + "\n")
        return self._send(200, json.dumps({"ok": True, "id": sub["_id"]}).encode())


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), H)
    print(f"listening test on :{args.port}  (admin key in {KEYF})", flush=True)
    srv.serve_forever()
