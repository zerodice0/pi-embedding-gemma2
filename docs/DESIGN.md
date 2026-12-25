# Semantic search and the embedding server

## Responsibilities

The provider talks to a small HTTP server in `server/`. The server maps queries and documents to vectors, and extensions can rank their own results by cosine similarity using `cosine` or `topK`. The provider does not own the search corpus or combine keyword and semantic scores. Consumers can fall back to keyword search and report why semantic search was unavailable.

- `index.ts` attaches the provider to pi or omp with the `embedding:connect` handler, session lifecycle and `/embedding` command.
- `api.ts` builds the versioned API. `createEmbeddingApi({ agentDir })` can be used without pi. Only the extension entry point imports the pi runtime to obtain its agent directory.
- `config.ts` reads and updates the existing settings format, with the shared `lockfile.ts` implementation.
- `client.ts` handles HTTP, server metadata, deadlines, backoff and vector math. The last outcome, metadata and retry timestamps are per client instance and keyed by server URL. They are not shared with any older bundled client.
- `screens.ts` implements the setup screen and first-use question. The extension uses the same client for its screens and its API.

## Event contract and first use

[`link/embedding-link.ts`](../link/embedding-link.ts) is the canonical version 1 contract. pi's event bus dispatches synchronously, even though pi wraps each handler in an async function. The provider's handler is not async; it calls `reply` for `want === 1` before control returns to `emit`. Consumers take the first compatible reply and reconnect for each search so they always use the active extension instance.

`session_start` stores the UI context, if present, and `session_shutdown` drops it. The first `embedQueries` call checks for a usable UI, mode on, valid settings, no saved address and no unexpired snooze. It opens the question without awaiting the answer, and returns `undefined` for that query. A process-lifetime flag prevents a second question, even if the extension reloads. Skipping or dismissing leaves settings untouched; snoozing stores the current time plus 24 hours. Team member processes never prompt but still provide the same API.

## Running in omp

omp loads the same `index.ts`, declared under `omp.extensions` in `package.json`. Its loader maps `@earendil-works/pi-coding-agent` to omp's own modules, so `getAgentDir()` returns omp's agent directory and honors its profiles. Settings are therefore separate from pi's; the extension does not fall back to `~/.pi/agent`, because a write from omp would then change pi's settings. The peer dependencies are optional so that omp's package install does not download the pi runtime.

pi team members are separate processes marked with `PI_SUBAGENT_CHILD=1`. omp subagents run in the main process, each with its own event bus and extension instance, so that variable is not set. omp starts them with `hasUI: false`, even when the main session runs in the TUI, and the usual UI check covers them. A subagent's search therefore neither prompts nor uses up the process-lifetime flag, and the main session can still ask.

omp cuts the first line of a dialog title to the dialog's width and wraps the following lines. Long titles in `screens.ts` therefore put a short question first and the details after a line break.

## Settings and transition compatibility

`embedding.json` in the agent directory has the same defaults (`mode: "on"`, empty `url`, `timeoutMs: 2000`) and optional `snoozeUntil` as the previous client. Invalid data disables embeddings and produces a status reason instead of throwing. Before writing, the provider takes `embedding.json.lock`, merges unknown keys, writes a uniquely named temporary file, and renames it over the settings file. Old clients use the same lock format, `<pid>\n<token>\n`, so they can coexist while extensions migrate.

## Protocol and time budgets

`GET /health` reports `{name, version, model, dtype, device, dim, dims, query_prompt, doc_format, ready, serves_cached, error, cache_entries, uptime_sec, pid}`. The client accepts `name === "eg-embed"`, `dim === 768`, and nonempty `doc_format` and `query_prompt`. It caches valid metadata for 10 minutes. A connection test additionally embeds a short query to verify the server works.

`POST /embed` accepts a query list or a document list of `{title, text}` pairs, up to 64 per request, and an optional `dim`. It returns `{model, dim, encoding, vectors, cached, ms}` or a loading response with HTTP 503 and `retry_after_sec`. Vector encoding is L2-normalized little-endian float32 in base64. The provider divides larger lists into batches and rejects an answer with the wrong number of vectors, the wrong length or a NaN or infinite component as invalid.

The query deadline (`opts.deadlineMs`, default `timeoutMs`) covers both a metadata refresh and all embedding requests. A consumer that also needs document embeddings within the same search can pass the remaining time as `deadlineMs`. Background document work can set a per-request `timeoutMs` without setting a total deadline. A query returns `undefined` without penalizing the server if the caller's deadline expires before a request can start or if it is more than 100 ms shorter than the request timeout. For document requests, the timeout is not held against the server when the caller's deadline limits the request time. Passing the settings' `timeoutMs` as the query deadline does not exempt a request that times out; neither does running out of the default query budget.

If a document embed request exceeds its own timeout, only documents pause for 30 seconds. A timed-out query or metadata request pauses all embedding for five seconds once the client has valid metadata for the server. Consecutive timeouts double the pause up to five minutes, and a successful server check or embedding clears it. Connection failures, unusable replies and timeouts before any valid metadata still pause all embedding for five minutes. A 503 from `/embed` uses `retry_after_sec`; `/health` reporting a model that is still loading uses a five-second retry.

`status()` reads current settings and reports `off`, `unset`, `unchecked`, `ok`, `loading`, `unreachable`, or `invalid` using the last outcome. It makes no HTTP requests. `probe()` respects the server's retry window. Embedding failures return `undefined` so consumers can return useful search results without waiting indefinitely or receiving a rejected promise.

## Latency

Encoding text the server has not seen is model compute, about 50 to 60 ms for a short query on a four-thread CPU server, and nothing around it can remove that. The other costs are avoided:

- Each client instance keeps the vectors of its last 256 distinct queries, keyed by server URL, model, query prompt and text. A repeated query sends no request while the server metadata is fresh; it still asks `/health` once the 10 minutes are over, and settings, backoff and deadlines apply first. Callers get copies.
- The server stores query vectors next to document vectors in SQLite before replying, so other processes and later server runs can reuse them even if the caller disconnects while encoding.
- `serves_cached: true` in `/health` says that a loading server answers requests it can serve from its cache. The client then sends the request instead of waiting for `ready`; a 503 means something was missing. Servers without the field are left alone until they are ready.
- A request with one uncached query goes before queued batches. Large query requests encode in groups of at most four; documents encode in groups of one on a CPU and two on an accelerator unless `EG_DOC_BATCH` is set.
- On a CPU, the default EmbeddingGemma 2 encoder pauses a running document or bulk query between transformer layers to let a waiting single query run, then resumes without changing its result. Only one encode computes at a time; on MPS and CUDA a running encode is not interrupted.
- The server exits after 30 idle minutes, not 15: a cold start takes 8 to 16 seconds, and a client that came back about every 16 minutes hit one each time.

## Vector caches

The provider does not store consumers' document vectors. Each consumer decides how to store a vector, detect content changes, and rebuild its own cache. Results preserve `model`, `dim`, `docFormat` and `queryPrompt`; changing a returned `info` object cannot change cached server metadata.

For example, pi-autolearn sends one document per lesson, using its title and `${topic}\n${body}` as the text. Its vector cache is outside the vault, in `<agent dir>/cache/autolearn-embeddings/`, keyed by a hash of the vault path. Entries use model, document format, title, topic and body. The consumer rebuilds when the model, dimension or format changes, and it can fill missing vectors in the background while returning keyword results. The consumer, not the provider, owns single-writer locking and read-only access for team members. This keeps embedding transport separate from search and cache policy.
