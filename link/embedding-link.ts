/**
 * Consumer side of the pi-embedding-gemma2 API, version 1.
 *
 * Copy this file byte for byte into an extension that wants embeddings; it has no runtime dependencies.
 * The original lives in the pi-embedding-gemma2 repository (`link/embedding-link.ts`); change it there
 * and copy it again. Additions to the API do not change `version`; only incompatible changes do.
 *
 * Usage: call `connectEmbedding(pi)` each time a search starts (do not keep the result for long; after
 * `/reload` the old `pi` throws and the old API belongs to an unloaded extension). `undefined` means the
 * provider extension is not installed or not loaded; answer without vectors and say so with
 * `EMBEDDING_MISSING`.
 */

/** The event the provider answers. */
export const EMBEDDING_CONNECT = "embedding:connect";
/** The API version this file describes. */
export const EMBEDDING_API_VERSION = 1;
/** Reason to show when no provider answered. */
export const EMBEDDING_MISSING = "임베딩 확장(pi-embedding-gemma2)을 찾지 못함";

/** What a consumer sends on `embedding:connect`. */
export interface EmbeddingConnect {
	/** The API major version the consumer understands. The provider calls `reply` only when it can give that version. */
	want: number;
	/** Called by the provider synchronously, before its handler returns. Not called when it cannot answer. */
	reply(api: EmbeddingApi): void;
}

export type EmbeddingState = "off" | "unset" | "unchecked" | "ok" | "loading" | "unreachable" | "invalid";

/** What a caller needs to know to decide whether vectors it stored earlier still fit. Treat as read-only. */
export interface EmbeddingInfo {
	model: string;
	dim: number;
	/** How the server formats a document before encoding, e.g. `title: {title} | text: {text}`. */
	docFormat: string;
	queryPrompt: string;
	version?: string;
	device?: string;
}

export interface EmbeddingStatus {
	state: EmbeddingState;
	error?: string;
	latencyMs?: number;
	/** When the server is tried again (ms since the epoch), while it is being left alone. */
	retryAt?: number;
	/** When document embedding is tried again, after a document request timed out. Queries are not affected. */
	docRetryAt?: number;
	info?: EmbeddingInfo;
	url?: string;
}

export interface EmbeddingSettings {
	mode: "on" | "off";
	/** Server address; empty when none was chosen yet. */
	url: string;
	timeoutMs: number;
	/** Why the settings file could not be used; the settings are then treated as `off`. */
	invalid?: string;
}

export interface EmbedResult {
	vectors: Float32Array[];
	/** Read-only; consumers key their vector caches on `model`, `dim` and `docFormat`. */
	info: EmbeddingInfo;
	/** Server time of the request(s) in milliseconds. */
	ms: number;
}

export interface EmbedOptions {
	/** Timeout of each request, instead of `timeoutMs` from the settings (document batches are slower than a query). */
	timeoutMs?: number;
	/**
	 * Overall deadline in milliseconds for the whole call. Defaults to the settings' `timeoutMs` for
	 * `embedQueries` and to no deadline for `embedDocuments`. A caller that must answer within the
	 * settings' `timeoutMs` passes what is left of its budget here.
	 */
	deadlineMs?: number;
	/** Documents per request, at most `maxBatch`. */
	batch?: number;
	// A `timeoutMs` or `batch` that is not a positive finite number, or a `deadlineMs` that is not finite, counts as not
	// given. A `deadlineMs` of zero or less means no time is left: nothing is sent and the call returns undefined without
	// counting against the server, and neither does a request that the caller's deadline cut short.
}

/**
 * The provider's API. No method throws or returns a rejected promise. The embed methods return
 * `undefined` when the feature is off, has no address, the settings file is unusable, the server is
 * being left alone after a failure, or the request failed; `status()` says why.
 */
export interface EmbeddingApi {
	readonly version: 1;
	/** The provider's package version, for diagnostics. */
	readonly provider: string;
	readonly dim: number;
	readonly maxBatch: number;
	/** The settings file now. */
	settings(): EmbeddingSettings;
	/** The state now, from the settings and what the last requests found. Does not contact the server. */
	status(): EmbeddingStatus;
	/** One line for a status display. */
	statusLine(status?: EmbeddingStatus): string;
	/** Contact the server now unless it is being left alone, so a status display is current. */
	probe(): Promise<EmbeddingStatus>;
	/**
	 * The server's model, dimensions and document format without embedding anything (a recent answer, or
	 * `GET /health`), for keying a vector cache before any search. Unlike `embedQueries` it never opens the
	 * first-use question. `undefined` when the server cannot be used. Added after the first release of
	 * version 1, so an older provider lacks it: check that it exists before calling it.
	 */
	serverInfo?(opts?: { deadlineMs?: number }): Promise<EmbeddingInfo | undefined>;
	/** Embed search queries. Overall deadline `opts.deadlineMs`, default the settings' `timeoutMs`. */
	embedQueries(texts: string[], opts?: EmbedOptions): Promise<EmbedResult | undefined>;
	/** Embed documents. `opts.deadlineMs` is what is left of the caller's budget; without it there is no overall deadline. */
	embedDocuments(docs: { title: string; text: string }[], opts?: EmbedOptions): Promise<EmbedResult | undefined>;
	cosine(a: ArrayLike<number>, b: ArrayLike<number>): number;
	/** The `k` vectors closest to `query` by cosine, best first; ties keep their input order. */
	topK(query: ArrayLike<number>, vectors: ArrayLike<number>[], k: number): { index: number; score: number }[];
}

/** The part of the pi extension API this file uses. */
export interface EmbeddingEventSource {
	events: { emit(channel: string, data: unknown): void };
}

/** Ask the provider for its API. `undefined` when no provider answered; never throws. */
export function connectEmbedding(pi: EmbeddingEventSource): EmbeddingApi | undefined {
	let found: EmbeddingApi | undefined;
	const request: EmbeddingConnect = {
		want: EMBEDDING_API_VERSION,
		reply(api) {
			if (!found && api && api.version === EMBEDDING_API_VERSION) found = api;
		},
	};
	try {
		pi.events.emit(EMBEDDING_CONNECT, request);
	} catch {
		// A stale `pi` (after /reload) or a failing bus counts as "no answer".
	}
	return found;
}
