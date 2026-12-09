#!/usr/bin/env python3
"""Small text-embedding server for EmbeddingGemma 2, shared by every pi session on a host.

One process per host: started by systemd socket activation (or launchd), it accepts connections
right away, loads the model in the background and answers 503 until the model is ready, so
clients can fall back to lexical search instead of waiting. It exits after an idle period; the
socket stays with the service manager, which starts it again on the next connection.

Endpoints
  GET  /health                     -> server, model, dims, formats, ready flag, cache size
  POST /embed {"kind": "query", "texts": [...], "dim": 768}
  POST /embed {"kind": "document", "docs": [{"title": ..., "text": ...}], "dim": 768}
Vectors are L2-normalised float32, returned base64 little-endian ("f32-b64") by default or as
JSON lists with "encoding": "json". Document vectors are cached on disk by content hash, so a
second host indexing the same vault does not recompute them.
"""
import base64
import hashlib
import json
import os
import socket
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "0.1.0"
MODEL_ID = os.environ.get("EG_MODEL", "google/embeddinggemma-2")
THREADS = int(os.environ.get("EG_THREADS", "4"))
IDLE_SEC = float(os.environ.get("EG_IDLE_MIN", "15")) * 60
CACHE_DB = os.path.expanduser(os.environ.get("EG_CACHE", "~/.cache/eg-embed/cache.sqlite"))
DTYPE = os.environ.get("EG_DTYPE", "bfloat16")
DEVICE = os.environ.get("EG_DEVICE") or None  # None lets sentence-transformers pick (cuda, mps, cpu)
MAX_ITEMS = 64
MAX_BODY = 4 << 20
DOC_BATCH = int(os.environ.get("EG_DOC_BATCH", "2"))
FULL_DIM = 768
DIMS = (768, 512, 256, 128)
QUERY_PROMPT = "SearchQuery"
DOC_FORMAT = "title: {title} | text: {text}"

state = {"model": None, "error": None, "started": time.time(), "last": time.time(), "inflight": 0}
state_lock = threading.Lock()


class PriorityLock:
    """One encode at a time; waiting queries go before waiting document batches."""

    def __init__(self):
        self.cv = threading.Condition()
        self.busy = False
        self.queries_waiting = 0

    def acquire(self, query):
        with self.cv:
            if query:
                self.queries_waiting += 1
            while self.busy or (not query and self.queries_waiting):
                self.cv.wait()
            if query:
                self.queries_waiting -= 1
            self.busy = True

    def release(self):
        with self.cv:
            self.busy = False
            self.cv.notify_all()


encode_lock = PriorityLock()


class Cache:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS vec (k TEXT PRIMARY KEY, v BLOB)")
        self.lock = threading.Lock()

    def get(self, keys):
        with self.lock:
            out = {}
            for i in range(0, len(keys), 500):
                chunk = keys[i : i + 500]
                q = "SELECT k, v FROM vec WHERE k IN (%s)" % ",".join("?" * len(chunk))
                out.update(dict(self.db.execute(q, chunk).fetchall()))
            return out

    def put(self, items):
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO vec VALUES (?, ?)", items)
            self.db.commit()

    def count(self):
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM vec").fetchone()[0]


cache = Cache(CACHE_DB)


def load_model():
    try:
        import torch

        torch.set_num_threads(THREADS)
        from sentence_transformers import SentenceTransformer

        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[DTYPE]
        state["model"] = SentenceTransformer(
            MODEL_ID,
            device=DEVICE,
            model_kwargs={"torch_dtype": dtype},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
        print(f"model ready on {state['model'].device} in {time.time() - state['started']:.1f}s", flush=True)
    except Exception as e:  # reported by /health; the process stays up so clients get a clear error
        state["error"] = f"{type(e).__name__}: {e}"
        print("model load failed:", state["error"], file=sys.stderr, flush=True)


def encode(texts, query):
    import numpy as np

    model = state["model"]
    encode_lock.acquire(query)
    try:
        kw = {"prompt_name": QUERY_PROMPT} if query else {}
        x = model.encode(texts, batch_size=len(texts), normalize_embeddings=True, show_progress_bar=False, **kw)
    finally:
        encode_lock.release()
    return np.asarray(x, dtype=np.float32)


def shrink(v, dim):
    import numpy as np

    if dim == FULL_DIM:
        return v
    v = v[:, :dim]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_docs(docs):
    import numpy as np

    texts = [DOC_FORMAT.format(title=d.get("title") or "none", text=d.get("text") or "") for d in docs]
    prefix = f"{MODEL_ID}|{DTYPE}|doc|"
    keys = [hashlib.sha256((prefix + t).encode()).hexdigest() for t in texts]
    found = cache.get(list(set(keys)))
    todo = [i for i, k in enumerate(keys) if k not in found]
    for s in range(0, len(todo), DOC_BATCH):
        idx = todo[s : s + DOC_BATCH]
        vecs = encode([texts[i] for i in idx], query=False)
        rows = [(keys[i], vecs[j].tobytes()) for j, i in enumerate(idx)]
        cache.put(rows)
        found.update(rows)
    out = np.stack([np.frombuffer(found[k], dtype=np.float32) for k in keys])
    return out, len(keys) - len(todo)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"eg-embed/{VERSION}"

    def log_message(self, fmt, *args):
        pass

    def reply(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_one_request(self):
        with state_lock:
            state["inflight"] += 1
            state["last"] = time.time()
        try:
            super().handle_one_request()
        finally:
            with state_lock:
                state["inflight"] -= 1
                state["last"] = time.time()

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {"error": "not found"})
        self.reply(
            200,
            {
                "name": "eg-embed",
                "version": VERSION,
                "model": MODEL_ID,
                "dtype": DTYPE,
                "device": str(state["model"].device) if state["model"] else None,
                "dim": FULL_DIM,
                "dims": list(DIMS),
                "query_prompt": QUERY_PROMPT,
                "doc_format": DOC_FORMAT,
                "ready": state["model"] is not None,
                "error": state["error"],
                "cache_entries": cache.count(),
                "uptime_sec": round(time.time() - state["started"], 1),
                "pid": os.getpid(),
            },
        )

    def do_POST(self):
        if self.path != "/embed":
            return self.reply(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self.reply(413, {"error": f"body must be 1..{MAX_BODY} bytes"})
        try:
            req = json.loads(self.rfile.read(n))
        except ValueError:
            return self.reply(400, {"error": "invalid JSON"})
        if state["error"]:
            return self.reply(500, {"error": state["error"]})
        if state["model"] is None:
            return self.reply(503, {"error": "loading", "retry_after_sec": 5})
        kind, dim = req.get("kind"), int(req.get("dim") or FULL_DIM)
        if dim not in DIMS:
            return self.reply(400, {"error": f"dim must be one of {list(DIMS)}"})
        t0 = time.time()
        if kind == "query":
            texts = req.get("texts")
            if not isinstance(texts, list) or not texts or len(texts) > MAX_ITEMS or not all(isinstance(t, str) for t in texts):
                return self.reply(400, {"error": f"texts must be 1..{MAX_ITEMS} strings"})
            vecs, cached = encode(texts, query=True), 0
        elif kind == "document":
            docs = req.get("docs")
            if not isinstance(docs, list) or not docs or len(docs) > MAX_ITEMS or not all(isinstance(d, dict) for d in docs):
                return self.reply(400, {"error": f"docs must be 1..{MAX_ITEMS} objects with title and text"})
            vecs, cached = embed_docs(docs)
        else:
            return self.reply(400, {"error": 'kind must be "query" or "document"'})
        vecs = shrink(vecs, dim)
        if req.get("encoding") == "json":
            data = [[round(float(x), 6) for x in v] for v in vecs]
        else:
            data = [base64.b64encode(v.astype("<f4").tobytes()).decode() for v in vecs]
        self.reply(200, {"model": MODEL_ID, "dim": dim, "encoding": req.get("encoding") or "f32-b64", "vectors": data, "cached": cached, "ms": round((time.time() - t0) * 1000, 1)})


def launchd_sockets(name):
    """Sockets that launchd opened for the plist's Sockets/<name> entry (macOS socket activation)."""
    import ctypes

    lib = ctypes.CDLL(None)
    fds, cnt = ctypes.POINTER(ctypes.c_int)(), ctypes.c_size_t()
    err = lib.launch_activate_socket(name.encode(), ctypes.byref(fds), ctypes.byref(cnt))
    if err:
        raise OSError(err, f"launch_activate_socket({name}) failed")
    out = [socket.socket(fileno=fds[i]) for i in range(cnt.value)]
    lib.free(fds)
    return out


def listening_sockets():
    if os.environ.get("EG_LAUNCHD_SOCKET"):
        return launchd_sockets(os.environ["EG_LAUNCHD_SOCKET"])
    if os.environ.get("LISTEN_PID") == str(os.getpid()):
        n = int(os.environ.get("LISTEN_FDS", "0"))
        return [socket.socket(fileno=3 + i) for i in range(n)]
    host, port = os.environ.get("EG_HOST", "127.0.0.1"), int(os.environ.get("EG_PORT", "18765"))
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    s = socket.socket(family, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))  # fails at once if another server already holds the port
    s.listen(64)
    return [s]


def make_server(sock):
    srv = ThreadingHTTPServer(sock.getsockname()[:2], Handler, bind_and_activate=False)
    srv.socket.close()
    srv.socket = sock
    srv.daemon_threads = True
    return srv


def idle_watch(servers):
    while True:
        time.sleep(10)
        with state_lock:
            idle = time.time() - state["last"]
            busy = state["inflight"]
        if IDLE_SEC > 0 and not busy and idle > IDLE_SEC:
            print(f"idle for {idle:.0f}s, exiting", flush=True)
            os._exit(0)


def main():
    servers = [make_server(s) for s in listening_sockets()]
    threading.Thread(target=load_model, daemon=True).start()
    threading.Thread(target=idle_watch, args=(servers,), daemon=True).start()
    for s in servers[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"eg-embed {VERSION} pid {os.getpid()} on {[s.server_address for s in servers]}", flush=True)
    servers[0].serve_forever()


if __name__ == "__main__":
    main()
