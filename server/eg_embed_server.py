#!/usr/bin/env python3
"""Small text-embedding server for EmbeddingGemma 2, shared by every pi session on a host.

One process per host: started by systemd socket activation (or launchd), it accepts connections
right away and loads the model in the background. Requests that are fully cached succeed while
the model loads; cache misses return 503 so clients can fall back to lexical search. By default
it exits after 30 idle minutes; the service manager keeps the socket for the next connection.

Endpoints
  GET  /health                     -> server, model, dims, formats, ready, serves_cached, cache size
  POST /embed {"kind": "query", "texts": [...], "dim": 768}
  POST /embed {"kind": "document", "docs": [{"title": ..., "text": ...}], "dim": 768}
Vectors are L2-normalised float32, returned base64 little-endian ("f32-b64") by default or as
JSON lists with "encoding": "json". Query and document vectors are cached on disk by content
hash. Embed replies report the number of inputs already in the cache.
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
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "0.2.0"
MODEL_ID = os.environ.get("EG_MODEL", "google/embeddinggemma-2")
THREADS = int(os.environ.get("EG_THREADS", "4"))
IDLE_SEC = float(os.environ.get("EG_IDLE_MIN", "30")) * 60
CACHE_DB = os.path.expanduser(os.environ.get("EG_CACHE", "~/.cache/eg-embed/cache.sqlite"))
DTYPE = os.environ.get("EG_DTYPE", "bfloat16")
DEVICE = os.environ.get("EG_DEVICE") or None  # None lets sentence-transformers pick (cuda, mps, cpu)
MAX_ITEMS = 64
MAX_BODY = 4 << 20
DOC_BATCH = int(os.environ["EG_DOC_BATCH"]) if "EG_DOC_BATCH" in os.environ else None
QUERY_BATCH = 4
FULL_DIM = 768
DIMS = (768, 512, 256, 128)
QUERY_PROMPT = "SearchQuery"
DOC_FORMAT = "title: {title} | text: {text}"

state = {"model": None, "error": None, "started": time.time(), "last": time.time(), "inflight": 0}
state_lock = threading.Lock()


class PriorityLock:
    """Serialize model compute, prioritizing interactive queries over bulk queries and documents."""

    INTERACTIVE, BULK_QUERY, DOCUMENT = range(3)

    def __init__(self):
        self.cv = threading.Condition()
        self.holder = None
        self.paused = False  # a batch stepped aside; it resumes before any other batch starts
        self.waiting = [0, 0, 0]

    @contextmanager
    def hold(self, priority):
        ticket = (priority,)
        with self.cv:
            self.waiting[priority] += 1
            try:
                while (
                    self.holder is not None
                    or (priority > self.INTERACTIVE and (self.paused or self.waiting[self.INTERACTIVE]))
                    or (priority > self.BULK_QUERY and self.waiting[self.BULK_QUERY])
                ):
                    self.cv.wait()
                self.holder = ticket
            finally:
                self.waiting[priority] -= 1
                if self.holder is not ticket:
                    self.cv.notify_all()
        try:
            yield
        finally:
            with self.cv:
                if self.holder is ticket:
                    self.holder = None
                    self.cv.notify_all()

    def yield_to_interactive(self):
        """A running batch lets queued interactive queries run before resuming."""
        with self.cv:
            ticket = self.holder
            if ticket[0] == self.INTERACTIVE or not self.waiting[self.INTERACTIVE]:
                return
            self.holder, self.paused = None, True
            try:
                self.cv.notify_all()
                while self.holder is not None or self.waiting[self.INTERACTIVE]:
                    self.cv.wait()
                self.holder = ticket
            finally:
                self.paused = False
                if self.holder is not ticket:
                    self.cv.notify_all()


encode_lock = PriorityLock()


class Cache:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS vec (k TEXT PRIMARY KEY, v BLOB)")
        self.entries = self.db.execute("SELECT COUNT(*) FROM vec").fetchone()[0]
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
            inserted = self.db.executemany("INSERT OR IGNORE INTO vec VALUES (?, ?)", items).rowcount
            self.db.commit()
            self.entries += inserted

    def count(self):
        with self.lock:
            return self.entries


cache = Cache(CACHE_DB)


def load_model():
    try:
        import torch

        torch.set_num_threads(THREADS)
        from sentence_transformers import SentenceTransformer

        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[DTYPE]
        model = SentenceTransformer(
            MODEL_ID,
            device=DEVICE,
            model_kwargs={"torch_dtype": dtype},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
        enable_cpu_layer_yield(model)
        print(f"model ready on {model.device} in {time.time() - state['started']:.1f}s", flush=True)
        state["model"] = model
    except Exception as e:  # reported by /health; the process stays up so clients get a clear error
        state["error"] = f"{type(e).__name__}: {e}"
        print("model load failed:", state["error"], file=sys.stderr, flush=True)


def enable_cpu_layer_yield(model):
    if model.device.type != "cpu":
        return
    backbone = getattr(model[0], "model", None)
    if getattr(getattr(backbone, "config", None), "model_type", None) != "embedding_gemma2":
        return
    text_model = backbone.language_model
    if any(kind != "default" for kind in text_model.rotary_emb.rope_type.values()):
        return

    # EmbeddingGemma 2 with static RoPE keeps the hidden states, masks and positions local to
    # each forward, with no KV cache. Only this audited CPU encoder may suspend a forward.
    def yield_between_layers(module, args):
        encode_lock.yield_to_interactive()

    for layer in text_model.layers:
        layer.register_forward_pre_hook(yield_between_layers)


def encode(texts, *, priority):
    import numpy as np

    model = state["model"]
    with encode_lock.hold(priority):
        kw = {"prompt_name": QUERY_PROMPT} if priority != PriorityLock.DOCUMENT else {}
        x = model.encode(texts, batch_size=len(texts), normalize_embeddings=True, show_progress_bar=False, **kw)
    return np.asarray(x, dtype=np.float32)


def shrink(v, dim):
    import numpy as np

    if dim == FULL_DIM:
        return v
    v = v[:, :dim]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed(texts, query):
    prefix = f"{MODEL_ID}|{DTYPE}|" + (f"query|{QUERY_PROMPT}|" if query else "doc|")
    keys = [hashlib.sha256((prefix + t).encode()).hexdigest() for t in texts]
    unique = dict(zip(keys, texts))
    found = cache.get(list(unique))
    hits = sum(k in found for k in keys)
    if hits != len(keys):
        model = state["model"]
        if model is None:
            return None

        missing = [(k, t) for k, t in unique.items() if k not in found]
        if query:
            priority = PriorityLock.INTERACTIVE if len(missing) == 1 else PriorityLock.BULK_QUERY
            batch_size = QUERY_BATCH
        else:
            priority = PriorityLock.DOCUMENT
            missing.sort(key=lambda item: len(item[1]))
            batch_size = DOC_BATCH
            if batch_size is None:
                batch_size = 1 if str(model.device).split(":", 1)[0] == "cpu" else 2
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            vecs = encode([t for _, t in batch], priority=priority)
            rows = [(k, v.tobytes()) for (k, _), v in zip(batch, vecs)]
            cache.put(rows)
            found.update(rows)

    return [found[k] for k in keys], hits


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"eg-embed/{VERSION}"
    disable_nagle_algorithm = True
    wbufsize = -1  # headers and body leave together; handle_one_request flushes

    def log_message(self, fmt, *args):
        pass

    def reply(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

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
                "serves_cached": True,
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
        if not isinstance(req, dict):
            return self.reply(400, {"error": "body must be a JSON object"})
        try:
            dim = int(req.get("dim") or FULL_DIM)
        except (TypeError, ValueError, OverflowError):
            dim = None
        if dim not in DIMS:
            return self.reply(400, {"error": f"dim must be one of {list(DIMS)}"})
        t0 = time.time()
        kind = req.get("kind")
        if kind == "query":
            texts = req.get("texts")
            if not isinstance(texts, list) or not texts or len(texts) > MAX_ITEMS or not all(isinstance(t, str) for t in texts):
                return self.reply(400, {"error": f"texts must be 1..{MAX_ITEMS} strings"})
        elif kind == "document":
            docs = req.get("docs")
            if not isinstance(docs, list) or not docs or len(docs) > MAX_ITEMS or not all(isinstance(d, dict) for d in docs):
                return self.reply(400, {"error": f"docs must be 1..{MAX_ITEMS} objects with title and text"})
            texts = [DOC_FORMAT.format(title=d.get("title") or "none", text=d.get("text") or "") for d in docs]
        else:
            return self.reply(400, {"error": 'kind must be "query" or "document"'})
        if state["error"]:
            return self.reply(500, {"error": state["error"]})
        result = embed(texts, query=kind == "query")
        if state["error"]:
            return self.reply(500, {"error": state["error"]})
        if result is None:
            return self.reply(503, {"error": "loading", "retry_after_sec": 5})
        blobs, cached = result
        as_json = req.get("encoding") == "json"
        if dim != FULL_DIM or as_json:
            import numpy as np  # not needed for stored bytes; importing it is slow while the model loads

            vecs = shrink(np.stack([np.frombuffer(b, dtype="<f4") for b in blobs]), dim)
            blobs = [v.tobytes() for v in vecs]
        if as_json:
            data = [[round(float(x), 6) for x in v] for v in vecs]
        else:
            data = [base64.b64encode(b).decode() for b in blobs]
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
