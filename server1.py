"""NovaAI - Gemini chat app with accounts, saved chats and a Pro plan.

Run:  GEMINI_API_KEY=... python server.py        (serves index.html next to this file)
Deps: pip install google-genai   (see requirements.txt)
CLI:  python server.py makecode [days] [count]   prints NovaAI Pro redeem codes

Features
  * Streaming replies (newline-delimited JSON over a plain HTTP response)
  * Accounts (PBKDF2 passwords, HttpOnly session cookies) and chats saved per account (SQLite)
  * Guests keep chats in the browser; they are imported into the account on sign-up
  * NovaAI Pro: Stripe subscriptions and/or redeem codes. Pro unlocks Browse, file
    attachments, a stronger model chain and a much higher daily message limit
  * File attachments (images, PDFs, text/code), Google Search grounding with sources
  * Per-IP rate limits, daily per-user limits, request size limits, security headers

Environment
  GEMINI_API_KEY (or GOOGLE_API_KEY)  required for real replies
  PORT, DATA_DIR (where nova.db lives, use a persistent disk), BASE_URL (https://yourdomain.com)
  ADMIN_EMAILS            comma separated; these accounts always have Pro and can make codes
  STRIPE_SECRET_KEY, STRIPE_PRICE_ID, STRIPE_WEBHOOK_SECRET    optional card payments
  NOVA_MODELS, NOVA_PRO_MODELS            model chains tried in order
  NOVA_GUEST_LIMIT / NOVA_FREE_LIMIT / NOVA_PRO_LIMIT   messages per day (10 / 30 / 500)
  NOVA_PRO_ONLY_TOOLS=0   let free accounts use Browse and attachments too
  NOVA_RATE_LIMIT         chat requests per minute per IP (20)
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import socket
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import defaultdict, deque
from datetime import datetime, timezone
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", HERE / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "nova.db"
PORT = int(os.environ.get("PORT", "8000"))
BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")
SECURE_COOKIE = BASE_URL.startswith("https://")
FAKE = os.environ.get("NOVA_FAKE") == "1"  # offline test mode, never calls Gemini
ADMIN_EMAILS = {e.strip().lower() for e in os.environ.get("ADMIN_EMAILS", "").split(",") if e.strip()}


def _models(var: str, default: str) -> list[str]:
    return [m.strip() for m in os.environ.get(var, default).split(",") if m.strip()]


FREE_MODELS = _models("NOVA_MODELS", "gemini-4-hydrogen,gemini-flash-latest,gemini-3.5-flash-lite")
PRO_MODELS = _models("NOVA_PRO_MODELS", "gemini-4-hydrogen,gemini-flash-latest,gemini-3.5-flash-lite")
LIMITS = {"guest": int(os.environ.get("NOVA_GUEST_LIMIT", "10")),
          "free": int(os.environ.get("NOVA_FREE_LIMIT", "30")),
          "pro": int(os.environ.get("NOVA_PRO_LIMIT", "500"))}
PRO_ONLY_TOOLS = os.environ.get("NOVA_PRO_ONLY_TOOLS", "1") != "0"

STRIPE_KEY = os.environ.get("STRIPE_SECRET_KEY", "")
STRIPE_PRICE = os.environ.get("STRIPE_PRICE_ID", "")
STRIPE_WH = os.environ.get("STRIPE_WEBHOOK_SECRET", "")
SESSION_DAYS = 30

MAX_MESSAGE_CHARS = 4000
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_CHARS = 8000          # per history message
MAX_FILES = 3
MAX_FILE_BYTES = 4 * 1024 * 1024  # decoded size per file
MAX_TEXT_FILE_CHARS = 60_000
MAX_BODY_BYTES = 16 * 1024 * 1024
RATE_LIMIT = int(os.environ.get("NOVA_RATE_LIMIT", "20"))   # chat requests ...
RATE_WINDOW = 60                                            # ... per minute per IP

START_TIME = time.time()
log = logging.getLogger("novaai")

BASE_INSTRUCTION = (
    "You are NovaAI, a friendly, accurate, helpful assistant. "
    "Use clear formatting (short paragraphs, lists, and fenced code blocks where useful). "
    "Be honest about uncertainty and never invent sources or citations."
)
MODE_INSTRUCTIONS = {
    "General": "",
    "Study": "Teach step-by-step, check understanding, offer practice questions, and adapt to the learner's level.",
    "Research": "Separate established facts from uncertainty, compare viewpoints, and suggest credible sources when appropriate.",
    "Writing": "Help brainstorm, draft, revise, and explain your writing choices. Match the user's voice and goal.",
    "Coding": "Explain code clearly, provide complete runnable examples, and point out relevant bugs and security concerns.",
    "Document": "The user wants document analysis. Summarize, extract key points, answer questions about attached files, and quote sparingly.",
    "Image": "The user wants image insights. Describe what you see, read any visible text, and answer questions about attached images.",
    "Creative": "Be imaginative and original. Offer vivid ideas, stories, names, concepts, and several distinct options.",
    "Personal": "Act as a thoughtful personal assistant: plans, schedules, checklists, decisions, and practical everyday advice.",
}

IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"}
BINARY_MIMES = IMAGE_MIMES | {"application/pdf"}
TEXT_MIMES = {"application/json", "application/xml", "application/javascript",
              "application/x-yaml", "application/yaml", "application/x-sh"}
TEXT_EXTS = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".yml", ".yaml", ".html", ".css",
             ".js", ".ts", ".tsx", ".jsx", ".py", ".java", ".c", ".h", ".cpp", ".cs", ".go",
             ".rs", ".rb", ".php", ".sql", ".sh", ".toml", ".ini", ".log", ".swift", ".kt"}
EXT_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".heic": "image/heic", ".heif": "image/heif",
            ".pdf": "application/pdf"}

client = None  # created lazily so the site (and sign-in) works even before a key is set


def get_client():
    global client
    if client is None:
        key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY in your hosting provider's environment variables.")
        from google import genai
        client = genai.Client(api_key=key)
    return client


# --------------------------------------------------------------------------- #
# Rate limiting (in memory, per key)
# --------------------------------------------------------------------------- #
class RateLimiter:
    def __init__(self, limit: int, window: float):
        self.limit, self.window = limit, window
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str, limit: int | None = None, window: float | None = None) -> bool:
        limit = limit or self.limit
        window = window or self.window
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 5000:  # drop stale keys
                for k in [k for k, d in self.hits.items() if not d or d[-1] <= now - 600]:
                    self.hits.pop(k, None)
            dq = self.hits[key]
            while dq and dq[0] <= now - window:
                dq.popleft()
            if len(dq) >= limit:
                return False
            dq.append(now)
            return True


limiter = RateLimiter(RATE_LIMIT, RATE_WINDOW)

# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
_local = threading.local()


def db() -> sqlite3.Connection:
    c = getattr(_local, "c", None)
    if c is None:
        c = sqlite3.connect(DB_PATH, timeout=15)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        _local.c = c
    return c


def init_db() -> None:
    c = db()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS users(
      id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
      salt TEXT NOT NULL, pw TEXT NOT NULL, pro_until INTEGER DEFAULT 0,
      stripe_customer TEXT, created INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS sessions(
      token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
      expires INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS chats(
      id TEXT NOT NULL, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
      title TEXT NOT NULL, data TEXT NOT NULL, updated INTEGER NOT NULL, PRIMARY KEY(id, user_id));
    CREATE TABLE IF NOT EXISTS codes(
      code TEXT PRIMARY KEY, days INTEGER NOT NULL, used_by INTEGER, used_at INTEGER);
    CREATE TABLE IF NOT EXISTS usage(
      key TEXT NOT NULL, day TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(key, day));
    """)
    c.commit()


def now() -> int:
    return int(time.time())


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- #
# Accounts, plans, usage
# --------------------------------------------------------------------------- #
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")


def hash_pw(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 240_000).hex()


def hash_token(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def create_session(uid: int) -> str:
    tok = secrets.token_urlsafe(32)
    db().execute("INSERT INTO sessions VALUES(?,?,?)", (hash_token(tok), uid, now() + SESSION_DAYS * 86400))
    db().execute("DELETE FROM sessions WHERE expires<?", (now(),))
    db().commit()
    return tok


def user_from_token(tok):
    if not tok:
        return None
    return db().execute(
        "SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token=? AND s.expires>?",
        (hash_token(tok), now())).fetchone()


def is_pro(u) -> bool:
    return bool(u) and (u["pro_until"] > now() or u["email"] in ADMIN_EMAILS)


def tier(u) -> str:
    return "guest" if not u else ("pro" if is_pro(u) else "free")


def public_user(u):
    if not u:
        return None
    return {"name": u["name"], "email": u["email"], "pro": is_pro(u),
            "pro_until": u["pro_until"] if u["pro_until"] > now() else 0,
            "admin": u["email"] in ADMIN_EMAILS, "billing": bool(u["stripe_customer"])}


def usage_get(key: str) -> int:
    r = db().execute("SELECT n FROM usage WHERE key=? AND day=?", (key, today())).fetchone()
    return r["n"] if r else 0


def usage_inc(key: str) -> None:
    c = db()
    c.execute("INSERT INTO usage(key,day,n) VALUES(?,?,1) ON CONFLICT(key,day) DO UPDATE SET n=n+1", (key, today()))
    c.execute("DELETE FROM usage WHERE day<?", (datetime.fromtimestamp(time.time() - 3 * 86400, timezone.utc).strftime("%Y-%m-%d"),))
    c.commit()


def grant_pro(uid: int, days: int) -> None:
    c = db()
    r = c.execute("SELECT pro_until FROM users WHERE id=?", (uid,)).fetchone()
    base = max(now(), r["pro_until"] if r else 0)
    c.execute("UPDATE users SET pro_until=? WHERE id=?", (base + days * 86400, uid))
    c.commit()


def make_code(days: int) -> str:
    code = "NOVA-" + "-".join(secrets.token_hex(2).upper() for _ in range(3))
    db().execute("INSERT INTO codes(code,days) VALUES(?,?)", (code, days))
    db().commit()
    return code


def clean_chat(d: dict):
    """Validate a chat from the browser before storing it."""
    cid = str(d.get("id", ""))[:60]
    msgs = d.get("messages")
    if not cid or not isinstance(msgs, list):
        return None
    out = []
    for m in msgs[:300]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "ai") or not str(m.get("text", "")).strip():
            continue
        item = {"role": m["role"], "text": str(m["text"])[:30000]}
        if isinstance(m.get("files"), list):
            item["files"] = [str(x)[:120] for x in m["files"][:5]]
        if isinstance(m.get("sources"), list):
            item["sources"] = [{"url": str(s.get("url", ""))[:500], "title": str(s.get("title", ""))[:120]}
                               for s in m["sources"][:6] if isinstance(s, dict) and str(s.get("url", "")).startswith("http")]
        if m.get("error"):
            item["error"] = True
        out.append(item)
    mode = d.get("mode") if d.get("mode") in MODE_INSTRUCTIONS else "General"
    return {"id": cid, "title": str(d.get("title", "Chat"))[:80] or "Chat", "mode": mode,
            "updated": int(d.get("updated") or now() * 1000), "messages": out}


# --------------------------------------------------------------------------- #
# Stripe (plain REST, no SDK)
# --------------------------------------------------------------------------- #
def stripe_call(path: str, params: dict) -> dict:
    req = urllib.request.Request("https://api.stripe.com/v1/" + path, data=urllib.parse.urlencode(params).encode(), method="POST")
    req.add_header("Authorization", "Bearer " + STRIPE_KEY)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        log.error("Stripe error: %s", e.read()[:300])
        raise


def verify_stripe(payload: bytes, header: str) -> bool:
    try:
        parts = dict(p.split("=", 1) for p in header.split(","))
        ts, sig = parts["t"], parts["v1"]
        if abs(time.time() - int(ts)) > 600:
            return False
        exp = hmac.new(STRIPE_WH.encode(), f"{ts}.".encode() + payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(exp, sig)
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
# Request -> Gemini contents
# --------------------------------------------------------------------------- #
def _file_part(f: dict):
    from google.genai import types
    name = str(f.get("name") or "file")[:120]
    ext = os.path.splitext(name.lower())[1]
    mime = str(f.get("mime") or "").lower().split(";")[0].strip() or EXT_MIME.get(ext, "")
    try:
        raw = base64.b64decode(str(f.get("data") or ""), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"Could not read attachment: {name}")
    if not raw:
        raise ValueError(f"Attachment is empty: {name}")
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"{name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    if mime in BINARY_MIMES:
        return types.Part.from_bytes(data=raw, mime_type=mime)
    if mime.startswith("text/") or mime in TEXT_MIMES or ext in TEXT_EXTS:
        text = raw.decode("utf-8", errors="replace")[:MAX_TEXT_FILE_CHARS]
        return types.Part.from_text(text=f"[Attached file: {name}]\n```\n{text}\n```")
    raise ValueError(f"Unsupported file type: {name}")


def validate_files(files: list) -> None:
    """Cheap checks that do not need the Gemini library."""
    for f in files:
        name = str(f.get("name") or "file")[:120]
        ext = os.path.splitext(name.lower())[1]
        mime = str(f.get("mime") or "").lower().split(";")[0].strip() or EXT_MIME.get(ext, "")
        try:
            raw = base64.b64decode(str(f.get("data") or ""), validate=True)
        except (binascii.Error, ValueError):
            raise ValueError(f"Could not read attachment: {name}")
        if not raw:
            raise ValueError(f"Attachment is empty: {name}")
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"{name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        if not (mime in BINARY_MIMES or mime.startswith("text/") or mime in TEXT_MIMES or ext in TEXT_EXTS):
            raise ValueError(f"Unsupported file type: {name}")


def build_contents(history: list, message: str, files: list):
    from google.genai import types
    contents = []
    for item in history[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()[:MAX_HISTORY_CHARS]
        if not text:
            continue
        role = "user" if item.get("role") == "user" else "model"
        if not contents and role != "user":
            continue  # conversations must start with the user
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    parts = [_file_part(f) for f in files[:MAX_FILES] if isinstance(f, dict)]
    parts.append(types.Part.from_text(text=message))
    contents.append(types.Content(role="user", parts=parts))
    return contents


# --------------------------------------------------------------------------- #
# Gemini streaming
# --------------------------------------------------------------------------- #
def _retryable(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(c in msg for c in ("503", "UNAVAILABLE", "404", "NOT_FOUND", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL"))


def friendly_error(exc: Exception) -> str:
    msg = str(exc).upper()
    if isinstance(exc, RuntimeError) and "GEMINI_API_KEY" in msg:
        return "NovaAI isn't connected to an AI model yet. The site owner needs to set GEMINI_API_KEY."
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "NovaAI is handling a lot of requests right now. Please wait a moment and try again."
    if "503" in msg or "UNAVAILABLE" in msg or "OVERLOADED" in msg:
        return "The AI service is busy. Please try again shortly."
    if any(c in msg for c in ("API_KEY", "API KEY", "401", "403", "PERMISSION_DENIED", "UNAUTHENTICATED")):
        return "The server's API key was rejected. Check GEMINI_API_KEY."
    if "SAFETY" in msg or "BLOCK" in msg:
        return "That request was blocked by the AI provider's safety filters."
    return "Something went wrong while contacting the AI service. Please try again."


def _collect_sources(chunk, sources: dict) -> None:
    try:
        meta = chunk.candidates[0].grounding_metadata
        for gc in (meta.grounding_chunks or []):
            web = getattr(gc, "web", None)
            if web and web.uri and web.uri not in sources:
                sources[web.uri] = (web.title or web.uri)[:120]
    except Exception:  # noqa: BLE001
        pass


def stream_reply(history: list, message: str, files: list, mode: str, browse: bool, models: list):
    """Yield event dicts: {"t":"delta","text":...} | {"t":"sources",...}"""
    if FAKE:
        text = f"This is a **test reply** from NovaAI (offline mode).\n\n- You said: {message[:200]}\n- Mode: {mode}"
        if files:
            text += f"\n- Files: {len(files)}"
        text += "\n\n```python\nprint('hello')\n```"
        for i in range(0, len(text), 14):
            time.sleep(0.01)
            yield {"t": "delta", "text": text[i:i + 14]}
        if browse:
            yield {"t": "sources", "items": [{"url": "https://example.com", "title": "Example"}]}
        return
    from google.genai import types
    mode = mode if mode in MODE_INSTRUCTIONS else "General"
    instruction = BASE_INSTRUCTION
    if MODE_INSTRUCTIONS[mode]:
        instruction += " Mode guidance: " + MODE_INSTRUCTIONS[mode]
    config = types.GenerateContentConfig(
        system_instruction=instruction, temperature=0.7, top_p=0.9,
        tools=[types.Tool(google_search=types.GoogleSearch())] if browse else None)
    contents = build_contents(history, message, files)
    cl = get_client()
    last_exc = None
    for model in models:
        started = False
        sources: dict[str, str] = {}
        try:
            for chunk in cl.models.generate_content_stream(model=model, contents=contents, config=config):
                _collect_sources(chunk, sources)
                text = chunk.text
                if text:
                    started = True
                    yield {"t": "delta", "text": text}
            if not started:
                yield {"t": "delta", "text": "I didn't get a response from the model. It may have been blocked - try rephrasing."}
            if sources:
                yield {"t": "sources", "items": [{"url": u, "title": t} for u, t in list(sources.items())[:6]]}
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if started or not _retryable(exc):
                raise
            log.warning("Model %s failed (%s); trying next", model, exc)
    raise last_exc or RuntimeError("No models configured")


# --------------------------------------------------------------------------- #
# HTTP server
# --------------------------------------------------------------------------- #
INDEX = b""
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
}


class NovaHandler(BaseHTTPRequestHandler):
    server_version = "NovaAI"
    sys_version = ""

    # -- helpers ----------------------------------------------------------- #
    def _headers(self, status: int, content_type: str, length: int | None = None, extra: list | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if length is not None:
            self.send_header("Content-Length", str(length))
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        if SECURE_COOKIE:
            self.send_header("Strict-Transport-Security", "max-age=31536000")
        for k, v in (extra or []):
            self.send_header(k, v)
        self.end_headers()

    def _send(self, status: int, body: bytes, content_type: str, extra: list | None = None):
        self._headers(status, content_type, len(body), extra)
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: dict, extra: list | None = None):
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", extra)

    def _client_ip(self) -> str:
        fwd = self.headers.get("X-Forwarded-For", "")
        return (fwd.split(",")[0].strip() if fwd else self.client_address[0]) or "unknown"

    def _cookie(self, name: str):
        c = cookies.SimpleCookie(self.headers.get("Cookie", ""))
        return c[name].value if name in c else None

    def _user(self):
        return user_from_token(self._cookie("nova_session"))

    def _set_cookie(self, tok: str, maxage: int) -> list:
        v = f"nova_session={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age={maxage}"
        return [("Set-Cookie", v + ("; Secure" if SECURE_COOKIE else ""))]

    def _body_bytes(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0"))
        if n < 0 or n > MAX_BODY_BYTES:
            raise ValueError("Request is empty or too large.")
        return self.rfile.read(n)

    def _body(self) -> dict:
        d = json.loads(self._body_bytes().decode("utf-8") or "{}")
        if not isinstance(d, dict):
            raise ValueError("Invalid request.")
        return d

    def _same_origin(self) -> bool:
        o = self.headers.get("Origin")
        if not o:
            return True
        return urllib.parse.urlparse(o).netloc == self.headers.get("Host", "") or (BASE_URL and o == BASE_URL)

    def _origin(self) -> str:
        proto = "https" if self.headers.get("X-Forwarded-Proto") == "https" else "http"
        return BASE_URL or f"{proto}://{self.headers.get('Host')}"

    # -- routes ------------------------------------------------------------ #
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                self._send(200, INDEX, "text/html; charset=utf-8")
            elif path == "/health":
                self._json(200, {"status": "ok", "uptime_seconds": int(time.time() - START_TIME)})
            elif path == "/api/me":
                u = self._user()
                t = tier(u)
                key = f"u{u['id']}" if u else f"ip{self._client_ip()}"
                self._json(200, {"user": public_user(u), "tier": t, "used": usage_get(key), "limit": LIMITS[t],
                                 "uptime_seconds": int(time.time() - START_TIME),
                                 "stripe": bool(STRIPE_KEY and STRIPE_PRICE), "tools_need_pro": PRO_ONLY_TOOLS,
                                 "model": (PRO_MODELS if t == "pro" else FREE_MODELS)[0]})
            elif path in ("/api/chats", "/api/export"):
                u = self._user()
                if not u:
                    return self._json(401, {"error": "Sign in required."})
                rows = db().execute("SELECT data FROM chats WHERE user_id=? ORDER BY updated DESC LIMIT 200", (u["id"],)).fetchall()
                self._json(200, {"chats": [json.loads(r["data"]) for r in rows]})
            else:
                self._json(404, {"error": "Not found"})
        except Exception:  # noqa: BLE001
            log.exception("GET %s failed", path)
            self._json(500, {"error": "Server error."})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/api/stripe/webhook" and not self._same_origin():
            return self._json(403, {"error": "Bad origin."})
        routes = {"/api/signup": self.signup, "/api/login": self.login, "/api/logout": self.logout,
                  "/api/chats/save": self.save_chat, "/api/chats/delete": self.delete_chat,
                  "/api/chats/import": self.import_chats, "/api/profile": self.profile,
                  "/api/redeem": self.redeem, "/api/checkout": self.checkout, "/api/portal": self.portal,
                  "/api/admin/code": self.admin_code, "/api/delete-account": self.delete_account}
        try:
            if path == "/chat":
                return self.chat()
            if path == "/api/stripe/webhook":
                return self.webhook()
            fn = routes.get(path)
            if not fn:
                return self._json(404, {"error": "Not found"})
            if not limiter.allow("api" + self._client_ip(), 60):
                return self._json(429, {"error": "Too many requests. Please slow down."})
            fn()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._json(400, {"error": str(exc) if isinstance(exc, ValueError) else "Invalid request."})
        except Exception:  # noqa: BLE001
            log.exception("POST %s failed", path)
            try:
                self._json(500, {"error": "Server error. Please try again."})
            except Exception:  # noqa: BLE001
                pass

    # -- accounts ---------------------------------------------------------- #
    def signup(self):
        if not limiter.allow("auth" + self._client_ip(), 8, 300):
            return self._json(429, {"error": "Too many attempts. Try again in a few minutes."})
        d = self._body()
        email = str(d.get("email", "")).strip().lower()
        pw = str(d.get("password", ""))
        name = str(d.get("name", "")).strip()[:40] or email.split("@")[0]
        if not EMAIL_RE.match(email):
            return self._json(400, {"error": "Enter a valid email address."})
        if len(pw) < 8:
            return self._json(400, {"error": "Password must be at least 8 characters."})
        salt = secrets.token_hex(16)
        try:
            cur = db().execute("INSERT INTO users(email,name,salt,pw,created) VALUES(?,?,?,?,?)",
                               (email, name, salt, hash_pw(pw, salt), now()))
            db().commit()
        except sqlite3.IntegrityError:
            return self._json(409, {"error": "An account with that email already exists. Try signing in."})
        u = db().execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()
        self._json(200, {"user": public_user(u)}, self._set_cookie(create_session(cur.lastrowid), SESSION_DAYS * 86400))

    def login(self):
        if not limiter.allow("auth" + self._client_ip(), 10, 300):
            return self._json(429, {"error": "Too many attempts. Try again in a few minutes."})
        d = self._body()
        u = db().execute("SELECT * FROM users WHERE email=?", (str(d.get("email", "")).strip().lower(),)).fetchone()
        if not (u and hmac.compare_digest(hash_pw(str(d.get("password", "")), u["salt"]), u["pw"])):
            return self._json(401, {"error": "Wrong email or password."})
        self._json(200, {"user": public_user(u)}, self._set_cookie(create_session(u["id"]), SESSION_DAYS * 86400))

    def logout(self):
        t = self._cookie("nova_session")
        if t:
            db().execute("DELETE FROM sessions WHERE token=?", (hash_token(t),))
            db().commit()
        self._json(200, {"ok": True}, self._set_cookie("", 0))

    def _need_user(self):
        u = self._user()
        if not u:
            self._json(401, {"error": "Sign in required."})
        return u

    def profile(self):
        u = self._need_user()
        if not u:
            return
        name = str(self._body().get("name", "")).strip()[:40]
        if name:
            db().execute("UPDATE users SET name=? WHERE id=?", (name, u["id"]))
            db().commit()
        self._json(200, {"ok": True})

    def delete_account(self):
        u = self._need_user()
        if not u:
            return
        db().execute("DELETE FROM users WHERE id=?", (u["id"],))
        db().commit()
        self._json(200, {"ok": True}, self._set_cookie("", 0))

    # -- saved chats ------------------------------------------------------- #
    def save_chat(self):
        u = self._need_user()
        if not u:
            return
        c = clean_chat(self._body())
        if not c:
            return self._json(400, {"error": "Bad chat."})
        db().execute("INSERT INTO chats VALUES(?,?,?,?,?) ON CONFLICT(id,user_id) DO UPDATE SET title=excluded.title,data=excluded.data,updated=excluded.updated",
                     (c["id"], u["id"], c["title"], json.dumps(c), c["updated"]))
        db().commit()
        self._json(200, {"ok": True})

    def delete_chat(self):
        u = self._need_user()
        if not u:
            return
        d = self._body()
        if d.get("all"):
            db().execute("DELETE FROM chats WHERE user_id=?", (u["id"],))
        else:
            db().execute("DELETE FROM chats WHERE user_id=? AND id=?", (u["id"], str(d.get("id", ""))))
        db().commit()
        self._json(200, {"ok": True})

    def import_chats(self):
        u = self._need_user()
        if not u:
            return
        n = 0
        for raw in (self._body().get("chats") or [])[:100]:
            c = clean_chat(raw) if isinstance(raw, dict) else None
            if c and c["messages"]:
                n += db().execute("INSERT OR IGNORE INTO chats VALUES(?,?,?,?,?)",
                                  (c["id"], u["id"], c["title"], json.dumps(c), c["updated"])).rowcount
        db().commit()
        self._json(200, {"ok": True, "imported": n})

    # -- NovaAI Pro -------------------------------------------------------- #
    def redeem(self):
        u = self._need_user()
        if not u:
            return
        if not limiter.allow("redeem" + self._client_ip(), 6, 300):
            return self._json(429, {"error": "Too many attempts. Try again later."})
        code = str(self._body().get("code", "")).strip().upper()
        c = db()
        r = c.execute("SELECT * FROM codes WHERE code=? AND used_by IS NULL", (code,)).fetchone()
        if not r:
            return self._json(400, {"error": "That code isn't valid or was already used."})
        c.execute("UPDATE codes SET used_by=?, used_at=? WHERE code=?", (u["id"], now(), code))
        c.commit()
        grant_pro(u["id"], r["days"])
        self._json(200, {"ok": True, "days": r["days"]})

    def admin_code(self):
        u = self._user()
        if not u or u["email"] not in ADMIN_EMAILS:
            return self._json(403, {"error": "Admins only."})
        d = self._body()
        days = max(1, min(3650, int(d.get("days", 30))))
        self._json(200, {"codes": [make_code(days) for _ in range(max(1, min(50, int(d.get("count", 1)))))], "days": days})

    def checkout(self):
        u = self._need_user()
        if not u:
            return
        if not (STRIPE_KEY and STRIPE_PRICE):
            return self._json(503, {"error": "Card payments aren't switched on yet. If you have a Pro code, enter it instead."})
        org = self._origin()
        s = stripe_call("checkout/sessions", {
            "mode": "subscription", "line_items[0][price]": STRIPE_PRICE, "line_items[0][quantity]": "1",
            "success_url": org + "/?pro=success", "cancel_url": org + "/?pro=cancel",
            "client_reference_id": str(u["id"]), "customer_email": u["email"], "allow_promotion_codes": "true"})
        self._json(200, {"url": s["url"]})

    def portal(self):
        u = self._need_user()
        if not u:
            return
        if not u["stripe_customer"] or not STRIPE_KEY:
            return self._json(400, {"error": "There's no card subscription to manage."})
        s = stripe_call("billing_portal/sessions", {"customer": u["stripe_customer"], "return_url": self._origin()})
        self._json(200, {"url": s["url"]})

    def webhook(self):
        raw = self._body_bytes()
        if not STRIPE_WH or not verify_stripe(raw, self.headers.get("Stripe-Signature", "")):
            return self._json(400, {"error": "bad signature"})
        ev = json.loads(raw)
        obj, kind, c = ev.get("data", {}).get("object", {}), ev.get("type"), db()
        if kind == "checkout.session.completed" and obj.get("client_reference_id"):
            uid = int(obj["client_reference_id"])
            c.execute("UPDATE users SET stripe_customer=? WHERE id=?", (obj.get("customer"), uid))
            c.commit()
            grant_pro(uid, 32)
        elif kind == "invoice.paid" and obj.get("customer"):
            r = c.execute("SELECT id FROM users WHERE stripe_customer=?", (obj["customer"],)).fetchone()
            if r:
                c.execute("UPDATE users SET pro_until=? WHERE id=?", (now() + 32 * 86400, r["id"]))
                c.commit()
        elif kind == "customer.subscription.deleted" and obj.get("customer"):
            c.execute("UPDATE users SET pro_until=? WHERE stripe_customer=?", (now() + 86400, obj["customer"]))
            c.commit()
        self._json(200, {"received": True})

    # -- chat -------------------------------------------------------------- #
    def chat(self):
        try:
            if not limiter.allow(self._client_ip()):
                return self._json(429, {"error": "Too many requests. Please slow down and try again in a minute."})
            data = self._body()
            message = str(data.get("message") or "").strip()
            if not message:
                raise ValueError("Please enter a message.")
            if len(message) > MAX_MESSAGE_CHARS:
                raise ValueError(f"Message is too long (maximum {MAX_MESSAGE_CHARS} characters).")
            history = data.get("history") if isinstance(data.get("history"), list) else []
            files = [f for f in (data.get("files") if isinstance(data.get("files"), list) else []) if isinstance(f, dict)]
            if len(files) > MAX_FILES:
                raise ValueError(f"You can attach up to {MAX_FILES} files at a time.")
            mode = str(data.get("mode") or "General")
            browse = bool(data.get("browse"))
            validate_files(files)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            return self._json(400, {"error": str(exc) if isinstance(exc, ValueError) else "Invalid request."})

        u = self._user()
        t = tier(u)
        key = f"u{u['id']}" if u else f"ip{self._client_ip()}"
        if PRO_ONLY_TOOLS and t != "pro" and (browse or files):
            return self._json(402, {"error": "Browse and file attachments are NovaAI Pro features.", "upgrade": True, "signin": not u})
        if usage_get(key) >= LIMITS[t]:
            msg = {"guest": "You've used today's guest messages. Create a free account to keep chatting.",
                   "free": "You've reached today's free limit. Upgrade to NovaAI Pro for far more messages.",
                   "pro": "You've reached today's Pro limit. It resets at midnight UTC."}[t]
            return self._json(429, {"error": msg, "limit": True, "upgrade": t != "pro", "signin": t == "guest"})

        # Stream newline-delimited JSON; the connection closes when finished.
        self._headers(200, "application/x-ndjson; charset=utf-8", extra=[("X-Accel-Buffering", "no")])
        try:
            for event in stream_reply(history, message, files, mode, browse, PRO_MODELS if t == "pro" else FREE_MODELS):
                self._emit(event)
            usage_inc(key)
            self._emit({"t": "done"})
        except (BrokenPipeError, ConnectionResetError):
            return  # client stopped / navigated away
        except Exception as exc:  # noqa: BLE001
            log.exception("Generation failed")
            try:
                self._emit({"t": "error", "error": friendly_error(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _emit(self, event: dict):
        self.wfile.write((json.dumps(event) + "\n").encode("utf-8"))
        self.wfile.flush()

    def log_message(self, fmt, *args):  # quiet access log
        log.debug("%s - %s", self.address_string(), fmt % args)


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:  # noqa: BLE001
        return "127.0.0.1"


def main() -> None:
    global INDEX
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    init_db()
    if len(sys.argv) > 1 and sys.argv[1] == "makecode":
        for _ in range(int(sys.argv[3]) if len(sys.argv) > 3 else 1):
            print(make_code(int(sys.argv[2]) if len(sys.argv) > 2 else 30))
        return
    INDEX = (HERE / "index.html").read_bytes()
    if not FAKE and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        log.warning("GEMINI_API_KEY is not set: the site will load but chat won't work until it is.")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), NovaHandler)
    server.daemon_threads = True
    log.info("NovaAI listening on 0.0.0.0:%s (data in %s, models: %s)", PORT, DATA_DIR, ", ".join(FREE_MODELS))
    if not os.environ.get("PORT"):  # running on your own PC: show links and open the browser
        print(f"NovaAI running!\n  On this PC:     http://localhost:{PORT}\n  On home Wi-Fi:  http://{get_local_ip()}:{PORT}")
        webbrowser.open(f"http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
