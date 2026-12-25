import { loadEmbeddingConfig, normalizeServerUrl } from "./config.ts";
import type { EmbedOptions, EmbedResult, EmbeddingInfo, EmbeddingStatus } from "./link/embedding-link.ts";

type Raw = Record<string, unknown>;
const isObj = (v: unknown): v is Raw => typeof v === "object" && v !== null && !Array.isArray(v);

export const EMBEDDING_DIM = 768;
/** Documents per request; the server accepts at most this many. */
export const MAX_BATCH = 64;
/** How long the server is left alone after a connection failure, an unknown server timing out or an unusable answer. */
export const UNREACHABLE_BACKOFF_MS = 5 * 60 * 1000;
const SLOW_BACKOFF_MS = 5 * 1000;
/** How long document embedding (only) is paused after a document request timed out. */
export const DOC_RETRY_MS = 30 * 1000;
const DEFAULT_RETRY_SEC = 5;
const INFO_TTL_MS = 10 * 60 * 1000;
const QUERY_CACHE_SIZE = 256;
const SERVER_NAME = "eg-embed";
const NATIVE_LITTLE_ENDIAN = new Uint8Array(Uint32Array.of(1).buffer)[0] === 1;
/** How much shorter than the per-request timeout a caller's deadline must be to count as cutting requests short. */
const CUT_SLACK_MS = 100;
/** A connection test may need a cold server; it waits at least this long. */
export const TEST_MIN_TIMEOUT_MS = 5000;

type Failure = "loading" | "unreachable" | "invalid";
type ServerInfo = { info: EmbeddingInfo; loading: boolean };
type ClientStatus = EmbeddingStatus & { slow?: boolean };
interface ClientState {
	/** Per server address: the last outcome, and the time before which the server is not tried. */
	last: Record<string, { state: "ok" | Failure; error?: string; latencyMs?: number }>;
	backoff: Record<string, { until: number; slowMs?: number }>;
	/** Per server address: document embedding is paused until then after a document timeout (queries are not). */
	docBackoff: Record<string, { until: number; error: string }>;
	/** Known metadata remains available even when it needs a refresh before reuse. */
	info: Record<string, ServerInfo & { at?: number }>;
	queryCache: Map<string, Float32Array>;
}

function queryCachePrefix(url: string, info?: EmbeddingInfo): string {
	const prefix = `${JSON.stringify(url)}\n`;
	return info ? `${prefix}${JSON.stringify([info.model, info.queryPrompt])}\n` : prefix;
}

/** One line for a status display. */
export function embeddingStatusLine(st: ClientStatus): string {
	const wait = st.retryAt ? Math.max(0, Math.ceil((st.retryAt - Date.now()) / 1000)) : 0;
	const later = !wait ? "" : wait >= 90 ? ` (${Math.round(wait / 60)}분 뒤 다시 시도)` : ` (${wait}초 뒤 다시 시도)`;
	switch (st.state) {
		case "off":
			return "꺼짐";
		case "unset":
			return "서버 주소가 설정되지 않음";
		case "unchecked":
			return `${st.url} · 아직 확인하지 않음`;
		case "ok": {
			const slow = st.docRetryAt ? ` · 문서 임베딩이 느려 ${Math.max(1, Math.ceil((st.docRetryAt - Date.now()) / 1000))}초 뒤 다시 시도` : "";
			return `연결됨 (${st.url}${st.info ? ` · ${st.info.model} ${st.info.dim}차원` : ""}${st.latencyMs !== undefined ? ` · ${Math.round(st.latencyMs)}ms` : ""})${slow}`;
		}
		case "loading":
			return `서버가 모델을 읽는 중${later}`;
		case "unreachable":
			return `${st.slow ? "서버 응답 지연" : "연결할 수 없음"}: ${st.error ?? "알 수 없는 오류"}${later}`;
		case "invalid":
			return `사용할 수 없음: ${st.error ?? "알 수 없는 오류"}${later}`;
	}
}

class Fail extends Error {
	state: Failure;
	retrySec?: number;
	/** The server did not answer in time (as opposed to a refused or failed connection). */
	timeout: boolean;
	/** The call's deadline ran out before a request could be sent; no request timed out. */
	exhausted = false;
	constructor(state: Failure, message: string, retrySec?: number, timeout = false) {
		super(message);
		this.state = state;
		this.retrySec = retrySec;
		this.timeout = timeout;
	}
}

/** An overall deadline that the requests of one call share. */
class Budget {
	private readonly end: number;
	/** The last timeout handed out was set by the deadline (it was no longer than the per-request timeout), not by the per-request timeout. */
	clamped = false;
	constructor(totalMs: number | undefined) {
		this.end = totalMs === undefined ? Number.POSITIVE_INFINITY : Date.now() + totalMs;
	}
	/** The timeout for the next request: `perRequest`, or what is left of the deadline when that is less. */
	next(perRequest: number): number {
		const left = this.end - Date.now();
		this.clamped = left <= perRequest;
		if (left < 1) {
			const f = new Fail("unreachable", "제한 시간 안에 끝내지 못함", undefined, true);
			f.exhausted = true;
			throw f;
		}
		return Math.min(perRequest, left);
	}
}

async function call(url: string, route: string, timeoutMs: number, body?: unknown): Promise<{ status: number; json: any }> {
	let res: Response;
	try {
		res = await fetch(`${url}${route}`, {
			method: body === undefined ? "GET" : "POST",
			headers: body === undefined ? undefined : { "content-type": "application/json" },
			body: body === undefined ? undefined : JSON.stringify(body),
			signal: AbortSignal.timeout(timeoutMs),
			redirect: "error",
		});
	} catch (e: any) {
		const timedOut = e?.name === "TimeoutError" || e?.name === "AbortError";
		const code = e?.cause?.code ?? e?.code;
		throw new Fail("unreachable", timedOut ? `${Math.round(timeoutMs / 100) / 10}초 안에 답하지 않음` : `연결 실패${code ? ` (${code})` : `: ${e?.message ?? e}`}`, undefined, timedOut);
	}
	let json: any;
	try {
		json = await res.json();
	} catch (e: any) {
		if (e?.name === "TimeoutError" || e?.name === "AbortError") throw new Fail("unreachable", `${Math.round(timeoutMs / 100) / 10}초 안에 답하지 않음`, undefined, true);
		json = undefined;
	}
	return { status: res.status, json };
}

function readInfo(h: unknown, allowLoading: boolean): ServerInfo {
	if (!isObj(h)) throw new Fail("invalid", "서버가 /health에 JSON 객체로 답하지 않음");
	if (h.name !== SERVER_NAME) throw new Fail("invalid", `${SERVER_NAME} 서버가 아님 (name: ${JSON.stringify(h.name)})`);
	if (h.dim !== EMBEDDING_DIM) throw new Fail("invalid", `벡터 차원이 ${EMBEDDING_DIM}이(가) 아님 (dim: ${JSON.stringify(h.dim)})`);
	if (typeof h.doc_format !== "string" || !h.doc_format) throw new Fail("invalid", "서버가 doc_format을 알려 주지 않음");
	if (typeof h.query_prompt !== "string" || !h.query_prompt) throw new Fail("invalid", "서버가 query_prompt를 알려 주지 않음");
	const info: EmbeddingInfo = {
		model: typeof h.model === "string" && h.model ? h.model : "unknown",
		dim: EMBEDDING_DIM,
		docFormat: h.doc_format,
		queryPrompt: h.query_prompt,
	};
	if (typeof h.version === "string") info.version = h.version;
	if (typeof h.device === "string") info.device = h.device;
	const loading = h.ready === false;
	if (loading) {
		if (typeof h.error === "string" && h.error) throw new Fail("unreachable", `서버가 모델을 읽지 못함: ${h.error}`);
		if (!allowLoading || h.serves_cached !== true || h.error != null) throw new Fail("loading", "서버가 모델을 읽는 중", DEFAULT_RETRY_SEC);
	}
	return { info, loading };
}

async function fetchInfo(url: string, timeoutMs: number, allowLoading = false): Promise<ServerInfo> {
	const { status, json } = await call(url, "/health", timeoutMs);
	if (status !== 200) throw new Fail(status === 404 ? "invalid" : "unreachable", `/health가 HTTP ${status}로 답함`);
	return readInfo(json, allowLoading);
}

function decodeVector(b64: unknown, dim: number): Float32Array {
	if (typeof b64 !== "string") throw new Fail("invalid", "벡터가 base64 문자열이 아님");
	const buf = Buffer.from(b64, "base64");
	if (buf.length !== dim * 4) throw new Fail("invalid", `벡터 길이가 ${dim * 4}바이트가 아님 (${buf.length})`);
	const out = new Float32Array(dim);
	if (NATIVE_LITTLE_ENDIAN && buf.byteOffset % 4 === 0) {
		out.set(new Float32Array(buf.buffer, buf.byteOffset, dim));
	} else {
		const view = new DataView(buf.buffer, buf.byteOffset, buf.length);
		for (let i = 0; i < dim; i++) out[i] = view.getFloat32(i * 4, true);
	}
	for (let i = 0; i < dim; i++) {
		if (!Number.isFinite(out[i])) throw new Fail("invalid", "벡터에 NaN이나 무한대 값이 있음");
	}
	return out;
}

/** A positive finite number, or undefined (NaN, infinities, zero, negatives and non-numbers are "not given"). */
function positive(v: unknown): number | undefined {
	return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : undefined;
}

/** Requests per call: `batch` rounded down and kept within 1..MAX_BATCH; anything unusable means MAX_BATCH. */
function batchSize(batch: unknown): number {
	const b = positive(batch);
	return b === undefined ? MAX_BATCH : Math.min(MAX_BATCH, Math.max(1, Math.floor(b)));
}

type EmbedResponse = { vectors: Float32Array[]; model: string; ms: number };
type SendEmbed = (body: Raw, count: number) => Promise<EmbedResponse>;

async function embedRequest(url: string, body: Raw, count: number, timeoutMs: number): Promise<EmbedResponse> {
	const t0 = Date.now();
	const { status, json } = await call(url, "/embed", timeoutMs, body);
	const ms = Date.now() - t0;
	if (status === 503) throw new Fail("loading", "서버가 모델을 읽는 중", Number.isFinite(json?.retry_after_sec) ? Math.max(1, Number(json.retry_after_sec)) : DEFAULT_RETRY_SEC);
	if (status !== 200) throw new Fail("unreachable", `/embed가 HTTP ${status}로 답함${typeof json?.error === "string" ? `: ${json.error}` : ""}`);
	if (!isObj(json) || json.encoding !== "f32-b64") throw new Fail("invalid", "서버가 f32-b64 형식으로 답하지 않음");
	if (json.dim !== EMBEDDING_DIM) throw new Fail("invalid", `벡터 차원이 ${EMBEDDING_DIM}이(가) 아님 (dim: ${JSON.stringify(json.dim)})`);
	if (!Array.isArray(json.vectors) || json.vectors.length !== count) throw new Fail("invalid", "서버가 요청한 개수만큼 벡터를 돌려주지 않음");
	return { vectors: json.vectors.map((v: unknown) => decodeVector(v, EMBEDDING_DIM)), model: typeof json.model === "string" ? json.model : "unknown", ms };
}

export interface HealthResult {
	ok: boolean;
	info?: EmbeddingInfo;
	/** Round trip of the test query. */
	latencyMs?: number;
	error?: string;
	state: "ok" | Failure;
}

function chunks<T>(items: T[], size: number): T[][] {
	const out: T[][] = [];
	for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size));
	return out;
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
	const n = Math.min(a.length, b.length);
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < n; i++) {
		const x = a[i], y = b[i];
		dot += x * y;
		na += x * x;
		nb += y * y;
	}
	return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

type Match = { index: number; score: number };

function compareScores(a: number, b: number): number {
	if (a > b) return -1;
	if (a < b) return 1;
	if (a === b) return 0;
	return Number.isNaN(a) ? Number.isNaN(b) ? 0 : 1 : -1;
}

const compareMatches = (a: Match, b: Match) => compareScores(a.score, b.score) || a.index - b.index;

/** The `k` vectors closest to `query` by cosine, best first; ties keep their input order. */
export function topK(query: ArrayLike<number>, vectors: ArrayLike<number>[], k: number): Match[] {
	const limit = Math.min(Math.trunc(k), vectors.length);
	if (!(limit > 0)) return [];
	const n = query.length;
	let queryNorm: number | undefined;
	function score(v: ArrayLike<number>): number {
		if (v.length !== n) return cosine(query, v);
		if (queryNorm === undefined) {
			let norm = 0;
			for (let i = 0; i < n; i++) {
				const x = query[i];
				norm += x * x;
			}
			queryNorm = norm;
		}
		let dot = 0, norm = 0;
		for (let i = 0; i < n; i++) {
			const x = v[i];
			dot += query[i] * x;
			norm += x * x;
		}
		return queryNorm && norm ? dot / Math.sqrt(queryNorm * norm) : 0;
	}

	const best: Match[] = [];
	for (let index = 0; index < limit; index++) best.push({ index, score: score(vectors[index]) });
	if (limit === vectors.length) return best.sort(compareMatches);

	// Keep the worst selected match at the root, so only better candidates enter the heap.
	function siftDown(index: number): void {
		const m = best[index];
		for (let child = index * 2 + 1; child < limit; child = index * 2 + 1) {
			if (child + 1 < limit && compareMatches(best[child], best[child + 1]) < 0) child++;
			if (compareMatches(m, best[child]) >= 0) break;
			best[index] = best[child];
			index = child;
		}
		best[index] = m;
	}
	for (let i = Math.floor(limit / 2) - 1; i >= 0; i--) siftDown(i);
	for (let index = limit; index < vectors.length; index++) {
		const s = score(vectors[index]);
		const worst = best[0];
		// Every new index comes after all selected indices, so a tie cannot improve the result.
		if (compareScores(s, worst.score) >= 0) continue;
		worst.score = s;
		worst.index = index;
		siftDown(0);
	}
	return best.sort(compareMatches);
}

/** One independent client; no in-memory state is shared with older embedding copies. */
export function createEmbeddingClient(agentDir: string | (() => string)) {
	const s: ClientState = { last: {}, backoff: {}, docBackoff: {}, info: {}, queryCache: new Map() };

	/** Forget the in-memory state (tests, and a settings change that should be tried at once). */
	function resetEmbeddingState(url?: string): void {
		if (url === undefined) {
			s.last = {};
			s.backoff = {};
			s.docBackoff = {};
			s.info = {};
			s.queryCache.clear();
			return;
		}
		delete s.last[url];
		delete s.backoff[url];
		delete s.docBackoff[url];
		delete s.info[url];
		const prefix = queryCachePrefix(url);
		for (const key of s.queryCache.keys()) {
			if (key.startsWith(prefix)) s.queryCache.delete(key);
		}
	}

	function record(url: string, state: "ok" | Failure, o: { error?: string; latencyMs?: number; retrySec?: number; timeout?: boolean } = {}): void {
		s.last[url] = { state, error: o.error, latencyMs: o.latencyMs };
		if (state === "ok") {
			delete s.backoff[url];
			return;
		}
		const previous = s.backoff[url]?.slowMs;
		const slowMs = o.timeout && s.info[url]
			? Math.min(previous === undefined ? SLOW_BACKOFF_MS : previous * 2, UNREACHABLE_BACKOFF_MS)
			: undefined;
		const delay = state === "loading" ? (o.retrySec ?? DEFAULT_RETRY_SEC) * 1000 : slowMs ?? UNREACHABLE_BACKOFF_MS;
		s.backoff[url] = { until: Date.now() + delay, slowMs };
	}

	function recordFailure(url: string, f: Fail): void {
		record(url, f.state, { error: f.message, retrySec: f.retrySec, timeout: f.timeout });
	}

	/** The state of the embedding server as this process last saw it. Reads the settings file, so it is cheap but not free. */
	function embeddingStatus(): ClientStatus {
		const { config, invalid } = loadEmbeddingConfig(agentDir);
		if (invalid) return { state: "invalid", error: invalid };
		if (config.mode === "off") return { state: "off" };
		if (!config.url) return { state: "unset" };
		const last = s.last[config.url];
		const cached = s.info[config.url]?.info;
		const info = cached && { ...cached };
		if (!last) return { state: "unchecked", url: config.url, info };
		const wait = s.backoff[config.url];
		const docUntil = s.docBackoff[config.url]?.until;
		return {
			state: last.state,
			error: last.error,
			latencyMs: last.latencyMs,
			retryAt: wait && wait.until > Date.now() ? wait.until : undefined,
			slow: wait?.slowMs === undefined ? undefined : true,
			docRetryAt: docUntil && docUntil > Date.now() ? docUntil : undefined,
			info,
			url: config.url,
		};
	}

	/**
	 * Ask `GET /health`, then embed one short query to prove the server works. Valid only for an
	 * `eg-embed` server with 768-dimensional vectors that names its document format and query prompt.
	 * Ignores any backoff and updates the status that `embeddingStatus()` reports. `timeoutMs` is the
	 * deadline for both requests together.
	 */
	async function checkHealth(url: string, timeoutMs = TEST_MIN_TIMEOUT_MS): Promise<HealthResult> {
		const target = normalizeServerUrl(url) ?? url;
		// One deadline for /health and the test query together.
		const budget = new Budget(timeoutMs);
		try {
			const server = await fetchInfo(target, budget.next(timeoutMs));
			s.info[target] = { ...server, at: Date.now() };
			const { info } = server;
			const r = await embedRequest(target, { kind: "query", texts: ["health check"] }, 1, budget.next(timeoutMs));
			const full = { ...info, model: r.model !== "unknown" ? r.model : info.model };
			s.info[target] = { info: full, loading: false, at: Date.now() };
			record(target, "ok", { latencyMs: r.ms });
			return { ok: true, info: { ...full }, latencyMs: r.ms, state: "ok" };
		} catch (e) {
			const f = e instanceof Fail ? e : new Fail("unreachable", String((e as any)?.message ?? e));
			recordFailure(target, f);
			return { ok: false, error: f.message, state: f.state };
		}
	}

	// ---------------------------------------------------------------- embedding
	/** The server to use now, or undefined when it is off, unset, unusable or being left alone. */
	function usable(kind: "query" | "document"): { url: string; timeoutMs: number } | undefined {
		const { config, invalid } = loadEmbeddingConfig(agentDir);
		if (invalid || config.mode !== "on" || !config.url) return undefined;
		const wait = s.backoff[config.url];
		if (wait && wait.until > Date.now()) return undefined;
		const docWait = s.docBackoff[config.url];
		if (kind === "document" && docWait && docWait.until > Date.now()) return undefined;
		return { url: config.url, timeoutMs: config.timeoutMs };
	}

	async function serverInfo(url: string, perRequest: number, budget: Budget, allowLoading = false): Promise<ServerInfo> {
		const cached = s.info[url];
		if (cached?.at !== undefined && Date.now() - cached.at < INFO_TTL_MS) return cached;
		const server = await fetchInfo(url, budget.next(perRequest), allowLoading);
		s.info[url] = { ...server, at: server.loading ? undefined : Date.now() };
		return server;
	}

	function responseInfo(url: string, info: EmbeddingInfo, model: string): EmbeddingInfo {
		if (model === info.model) return info;
		// The server switched models since /health: keep the new name and refresh metadata before reusing it.
		const updated = { ...info, model };
		const cached = s.info[url];
		if (cached) s.info[url] = { ...cached, info: updated, at: undefined };
		return updated;
	}

	async function queryVectors(url: string, server: ServerInfo, send: SendEmbed, texts: string[], batch: number): Promise<EmbedResult & { sent: boolean }> {
		let { info } = server;
		const cache = s.queryCache;
		const prefix = queryCachePrefix(url, info);
		const byText = new Map<string, Float32Array | undefined>();
		let missing: string[] = [];
		let haveVectors = false;
		for (const text of texts) {
			if (byText.has(text)) continue;
			const key = prefix + text;
			// Loading health only authorizes a request to the server's cache.
			const v = server.loading ? undefined : cache.get(key);
			byText.set(text, v);
			if (v) {
				cache.delete(key);
				cache.set(key, v);
				haveVectors = true;
			} else {
				missing.push(text);
			}
		}

		let ms = 0;
		let repeated = false;
		for (let i = 0; i < missing.length;) {
			const part = missing.slice(i, i + batch);
			const r = await send({ kind: "query", texts: part }, part.length);
			ms += r.ms;
			if (r.model !== info.model) {
				info = responseInfo(url, info, r.model);
				if (repeated) throw new Fail("invalid", "요청을 처리하는 중 서버 모델이 다시 바뀜");
				if (haveVectors) {
					repeated = true;
					haveVectors = false;
					missing = [...byText.keys()];
					i = 0;
					continue;
				}
			}
			for (let j = 0; j < part.length; j++) byText.set(part[j], r.vectors[j]);
			haveVectors = true;
			i += part.length;
		}

		if (missing.length) {
			const finalPrefix = info === server.info ? prefix : queryCachePrefix(url, info);
			for (let i = Math.max(0, missing.length - QUERY_CACHE_SIZE); i < missing.length; i++) {
				const text = missing[i];
				const key = finalPrefix + text;
				cache.delete(key);
				cache.set(key, byText.get(text)!.slice());
				if (cache.size > QUERY_CACHE_SIZE) cache.delete(cache.keys().next().value!);
			}
		}
		return { vectors: texts.map((text) => byText.get(text)!.slice()), info, ms, sent: missing.length > 0 };
	}

	/**
	 * The deadline a caller passed, normalized. `undefined`: none given (anything but a finite number counts as none).
	 * `0`: the caller has no time left, so nothing is sent and nothing is held against the server.
	 */
	function callerDeadline(deadlineMs: unknown): number | undefined {
		if (typeof deadlineMs !== "number" || !Number.isFinite(deadlineMs)) return undefined;
		return deadlineMs > 0 ? deadlineMs : 0;
	}

	/**
	 * Whether a query-like call failed only because of the caller's deadline: the deadline was clearly shorter than a
	 * request's own timeout, or it ran out between requests without any request timing out. A caller that passes the
	 * settings' timeoutMs as its deadline gives its requests their full time, so a hung server is still left alone.
	 */
	function cutByCaller(f: Fail, deadline: number | undefined, perRequest: number): boolean {
		return f.timeout && deadline !== undefined && (f.exhausted || deadline < perRequest - CUT_SLACK_MS);
	}

	async function embedWith(
		kind: "query" | "document",
		opts: EmbedOptions,
		run: (url: string, server: ServerInfo, send: SendEmbed) => Promise<EmbedResult & { sent: boolean }>,
	): Promise<EmbedResult | undefined> {
		const use = usable(kind);
		if (!use) return undefined;
		const perRequest = positive(opts.timeoutMs) ?? use.timeoutMs;
		const deadline = callerDeadline(opts.deadlineMs);
		if (deadline === 0) return undefined;
		const budget = new Budget(deadline ?? (kind === "query" ? use.timeoutMs : undefined));
		const cached = s.info[use.url];
		let phase: "health" | "embed" = "health";
		try {
			const server = await serverInfo(use.url, perRequest, budget, true);
			phase = "embed";
			if (kind === "query") budget.next(perRequest);
			const { vectors, info, ms, sent } = await run(use.url, server, (body, count) => embedRequest(use.url, body, count, budget.next(perRequest)));
			if (sent) record(use.url, "ok", { latencyMs: ms });
			// Vectors from memory say nothing about the server, but a /health answer on the way does.
			else if (s.info[use.url] !== cached) record(use.url, "ok", { latencyMs: s.last[use.url]?.latencyMs });
			if (kind === "document") delete s.docBackoff[use.url];
			return { vectors, info: { ...info }, ms };
		} catch (e) {
			const f = e instanceof Fail ? e : new Fail("unreachable", String((e as any)?.message ?? e));
			// A request cut short by a deadline the caller passed says nothing about the server. Without one, a query's
			// deadline is the settings' timeoutMs, and running out of it counts as a query timeout.
			if (kind === "document" ? f.timeout && deadline !== undefined && budget.clamped : cutByCaller(f, deadline, perRequest)) return undefined;
			if (kind === "document" && f.timeout) {
				// The server is slow with documents: that does not say it is down, so queries keep working.
				// A real document timeout pauses document embedding for a short while.
				if (phase === "embed") {
					s.docBackoff[use.url] = { until: Date.now() + DOC_RETRY_MS, error: f.message };
					return undefined;
				}
			}
			recordFailure(use.url, f);
			return undefined;
		}
	}

	/**
	 * Embed search queries within one deadline (`opts.deadlineMs`, default the settings' `timeoutMs`).
	 * Returns undefined, never throws, when the server cannot be used or does not answer in time.
	 * For a known server, timeouts start with a short pause; connection failures use the full backoff.
	 */
	function embedQueries(texts: string[], opts: EmbedOptions = {}): Promise<EmbedResult | undefined> {
		if (!texts.length) return Promise.resolve(undefined);
		const batch = batchSize(opts.batch);
		return embedWith("query", opts, (url, server, send) => queryVectors(url, server, send, texts, batch));
	}

	/**
	 * Embed documents in requests of at most 64. Returns undefined, never throws, when the server cannot
	 * be used. With `opts.deadlineMs` (what is left of the caller's budget) the call ends in time; a request
	 * cut short by it is not counted against the server. A request that exceeds its own `timeoutMs` pauses
	 * document embedding for `DOC_RETRY_MS` and does not affect `embedQueries`.
	 */
	function embedDocuments(docs: { title: string; text: string }[], opts: EmbedOptions = {}): Promise<EmbedResult | undefined> {
		if (!docs.length) return Promise.resolve(undefined);
		const batch = batchSize(opts.batch);
		return embedWith("document", opts, async (url, server, send) => {
			let { info } = server;
			const vectors: Float32Array[] = [];
			let ms = 0;
			for (const part of chunks(docs, batch)) {
				const r = await send({ kind: "document", docs: part }, part.length);
				info = responseInfo(url, info, r.model);
				vectors.push(...r.vectors);
				ms += r.ms;
			}
			return { vectors, info, ms, sent: true };
		});
	}

	/**
	 * The server's model, dimensions and document format, without embedding anything: from the last answer
	 * when it is recent, otherwise from `GET /health`. Returns undefined, never throws, when the server cannot
	 * be used. Failures count like a query's; a deadline the caller passed is not held against the server.
	 */
	async function currentServerInfo(opts: { deadlineMs?: number } = {}): Promise<EmbeddingInfo | undefined> {
		const use = usable("query");
		if (!use) return undefined;
		const deadline = callerDeadline(opts.deadlineMs);
		if (deadline === 0) return undefined;
		const budget = new Budget(deadline ?? use.timeoutMs);
		const cached = s.info[use.url];
		try {
			const { info } = await serverInfo(use.url, use.timeoutMs, budget);
			// Only an answer from the server says it is up; a cached answer leaves the status as it was.
			if (s.info[use.url] !== cached) record(use.url, "ok", { latencyMs: s.last[use.url]?.latencyMs });
			return { ...info };
		} catch (e) {
			const f = e instanceof Fail ? e : new Fail("unreachable", String((e as any)?.message ?? e));
			if (cutByCaller(f, deadline, use.timeoutMs)) return undefined;
			recordFailure(use.url, f);
			return undefined;
		}
	}

	/** Look at the server now unless it is being left alone, so a status display is current. Never throws. */
	async function probeEmbedding(): Promise<EmbeddingStatus> {
		const use = usable("query");
		if (use) await checkHealth(use.url, Math.max(use.timeoutMs, TEST_MIN_TIMEOUT_MS));
		return embeddingStatus();
	}

	return {
		resetEmbeddingState, record, checkHealth, embeddingStatus,
		embeddingStatusLine: (status = embeddingStatus()) => embeddingStatusLine(status),
		embedQueries, embedDocuments, probeEmbedding, currentServerInfo,
	};
}
