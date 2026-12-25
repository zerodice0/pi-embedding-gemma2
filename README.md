# pi-embedding-gemma2

pi-embedding-gemma2 gives other [pi](https://github.com/earendil-works/pi) and [omp](https://github.com/can1357/oh-my-pi) extensions access to a shared embedding server for semantic search. It connects to the server over HTTP and offers query and document vectors to consumers over the host's extension event bus. The server is optional: consumers can use keyword search when embeddings are unavailable.

## Install the extension

In pi:

```sh
pi install git:github.com/zerodice0/pi-embedding-gemma2
```

In omp:

```sh
omp plugin install github:zerodice0/pi-embedding-gemma2
```

To use a local checkout in omp, run `omp plugin link /path/to/pi-embedding-gemma2`.

Restart pi or omp after installation. pi and omp keep separate extensions and settings, so install the extension in each one you use. Install it before updating any consumer that switches from a bundled client to the event API.

## Install the server

Run `server/install.sh` on the machine that will host the server. `/embedding status` shows the installed extension's absolute script path when no address is configured or the connection fails.

```sh
server/install.sh --listen 127.0.0.1
server/install.sh --listen 127.0.0.1,192.0.2.7 --port 18765  # example private-network address
```

**The server has no login or token. The listen address is its access control.** Use loopback for local use, or bind to a trusted private network such as a VPN. Anyone who can reach the port can use the server. Do not expose it to an untrusted network.

The installer uses `uv` to create a virtual environment and download `google/embeddinggemma-2` (768 dimensions). It writes systemd user units on Linux or a LaunchAgent on macOS, then prints the commands to activate them. It does not start the service. The Python server starts on the first connection and exits after 30 idle minutes (`EG_IDLE_MIN` in the service file). It keeps a content-addressed cache of document and query vectors in SQLite, even when a client disconnects before its answer arrives. The keys are hashes; the texts are not stored. While the model loads, the server already answers requests whose vectors are all in that cache.

To update an existing installation, copy `server/eg_embed_server.py` over the installed file, rerun `server/install.sh --skip-venv` with the installation's `--listen`, `--port` and `--dir` values, reload the service manager and stop the running server. The next request starts the new version. Cached document vectors stay valid.

### Migrate the old macOS LaunchAgent

An existing `dev.pi-autolearn.eg-embed` LaunchAgent can keep serving the same protocol. To switch an existing installation to `dev.pi-embedding-gemma2.eg-embed`:

1. Unload the old agent if it is loaded: `launchctl bootout gui/$UID/dev.pi-autolearn.eg-embed`.
2. Confirm the old server process has exited. Bootstrapping too soon can leave the socket refusing connections.
3. Delete the old plist: `rm -f "$HOME/Library/LaunchAgents/dev.pi-autolearn.eg-embed.plist"`.
4. Rerun `server/install.sh --skip-venv` with the existing installation's `--listen` value and any custom `--port` or `--dir`, then follow the printed `launchctl bootstrap` instructions. If the old socket listened on multiple addresses, pass the full comma-separated list again (for example, `--listen 127.0.0.1,192.0.2.7`). Omitting `--listen` resets the socket to loopback only.

`--skip-venv` rewrites only the service files. It does not reinstall the virtual environment or torch, download the model, or copy `eg_embed_server.py`. The installer stops if it detects the old label or plist; it does not remove either. The Linux units, server installation directory, cache and `embedding.json` are unchanged.

## HTTP protocol

- `GET /health` reports `name: "eg-embed"`, `model`, `dim`, `doc_format`, `query_prompt`, `ready`, `serves_cached`, and server details such as `version` and `device`.
- `POST /embed` takes `{ "kind": "query", "texts": ["..."] }` or `{ "kind": "document", "docs": [{ "title": "...", "text": "..." }] }`, up to 64 inputs per request. It returns `model`, `dim`, `encoding: "f32-b64"`, `vectors`, `cached` and `ms`. Each vector is an L2-normalized little-endian float32 array encoded as base64. `cached` counts the vectors that came from the cache. A loading server replies with HTTP 503 and `retry_after_sec` unless it has every requested vector cached.

## Client settings

The settings file is `embedding.json` in the host's agent directory:

- pi: `~/.pi/agent/embedding.json`
- omp: `~/.omp/agent/embedding.json`, or `~/.omp/profiles/<name>/agent/embedding.json` with a named profile

`PI_CODING_AGENT_DIR` changes the directory in pi and in omp's default profile. `/embedding status` shows the path in use. pi and omp do not share settings. To use the same server in both, run `/embedding setup` in each or copy the file. Older bundled clients can read and write the same file without a migration.

```json
{ "mode": "on", "url": "http://server.example:18765", "timeoutMs": 2000, "snoozeUntil": 1796000000000 }
```

- `mode`: `"on"` (default) or `"off"`.
- `url`: Server base URL. The default is empty, which leaves semantic search unavailable until an address is set.
- `timeoutMs`: Request timeout. The default is 2000 ms; it is also the default total deadline for a query call.
- `snoozeUntil`: Optional Unix timestamp in milliseconds. The first-use question is suppressed until then.

Invalid settings are treated as off and reported in status. Writes preserve unknown keys. In a session with UI, the extension checks whether to ask for a server address on the first query embedding call, not when the session starts. If enabled with no address and no active snooze, it asks at most once per process. Choose to enter an address (with a connection test), disable embeddings, skip, or snooze for a day. The search that opens the question falls back immediately; saving an address enables later searches. pi team member processes (`PI_SUBAGENT_CHILD=1`) and omp subagents receive the API without the prompt.

## Commands

- `/embedding` or `/embedding status`: Show the settings and their path, check the connection, and report model, dimension, document format, server version, device and latency when available.
- `/embedding setup`: Turn embeddings on or off, change and test the server address, or retest the connection. Without UI, the command prints status and explains how to edit the settings file directly.

## Use from a consumer extension

Copy [`link/embedding-link.ts`](link/embedding-link.ts) byte for byte into the consumer. It has no runtime dependencies. Call `connectEmbedding(pi)` at the start of every search rather than caching the API across searches or `/reload`.

```ts
import { connectEmbedding, EMBEDDING_MISSING } from "./embedding-link.ts";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

async function embedSearch(pi: ExtensionAPI, query: string) {
  const api = connectEmbedding(pi);
  if (!api) return { fallback: EMBEDDING_MISSING };
  const result = await api.embedQueries([query]);
  return result ? { result } : { fallback: api.statusLine() };
}
```

The same code works in omp, which resolves the `@earendil-works/pi-coding-agent` import to its own copy. Each omp subagent has its own event bus and its own copy of the extensions, so call `connectEmbedding` with the `pi` object your extension factory received in that session.

The event is `embedding:connect`. The consumer emits `{ want: 1, reply }`. A compatible provider calls `reply(api)` synchronously, before yielding or returning from its event handler. If no compatible provider replies during `emit`, the result is `undefined`; use keyword search. If there are multiple replies, the first compatible one wins. `version` is the contract major, and `provider` is the provider package version for diagnostics.

The API does not throw or reject. `embedQueries` and `embedDocuments` return `undefined` if embeddings are off, unconfigured, invalid, backing off, or a request fails or times out. A query timeout on a known server pauses requests for five seconds at first. Consecutive timeouts double the pause up to five minutes; a successful response clears it. Connection failures and invalid replies still use the five-minute pause. Use `status()` or `statusLine()` for the cause. `probe()` checks the server unless it is backing off. Each result has its own shallow copy of `info`; use `model`, `dim` and `docFormat` to decide whether cached vectors still match.

To key a vector cache before the first search, call `serverInfo()` instead of embedding a dummy query. It returns the same `info` from a recent answer or `GET /health`, embeds nothing and never opens the first-use question that `embedQueries` may open. Providers before 0.2.0 lack it, so check that it exists (`api.serverInfo?.()`).

Options that are not usable numbers count as not given: a `batch` or `timeoutMs` that is not a positive finite number, or a `deadlineMs` that is not finite. A `deadlineMs` of zero or less returns `undefined` at once without sending anything.

## Use outside pi and omp

Import `api.ts` from a checkout or installed copy in a TypeScript-capable runtime. No pi or omp runtime or event bus is required. Pass the agent directory explicitly (a path or a callback returning it).

```ts
import { createEmbeddingApi } from "./pi-embedding-gemma2/api.ts";

const api = createEmbeddingApi({ agentDir: "/path/to/agent" });
const result = await api.embedQueries(["example question"]);
console.log(result?.info ?? api.statusLine());
```

## Development

```sh
npm ci
npm run typecheck
bun test
pi -ne -e ./index.ts
omp --no-extensions -e .
```

`bun test` also loads the extension in omp when `omp` is on `PATH`, and skips that test otherwise.

See [the design notes](docs/DESIGN.md) for time budgets, the link contract and transition compatibility.
