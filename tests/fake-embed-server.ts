// A stand-in for the embedding server: same protocol, deterministic vectors built from word
// concepts, so a query can match a lesson that shares no word with it (like a real model would).
export const CONCEPTS: string[][] = [
	["car", "automobile", "vehicle"],
	["build", "compile", "assemble"],
	["fail", "error", "break"],
	["sign", "codesign", "signature"],
	["retry", "again", "repeat"],
	["vault", "notes", "obsidian"],
];
const DIM = 768;

export function encode(text: string): Float32Array {
	const v = new Float32Array(DIM);
	for (const w of text.toLowerCase().split(/[^a-z가-힣0-9]+/).filter(Boolean)) {
		const c = CONCEPTS.findIndex((group) => group.includes(w));
		let h = 0;
		for (const ch of w) h = (h * 31 + ch.codePointAt(0)!) % (DIM - CONCEPTS.length);
		v[c >= 0 ? c : CONCEPTS.length + h] += c >= 0 ? 2 : 1;
	}
	const n = Math.hypot(...v) || 1;
	return v.map((x) => x / n);
}

const b64 = (v: Float32Array) => Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString("base64");

export interface FakeOptions {
	name?: string;
	dim?: number;
	model?: string;
	docFormat?: string | null;
	/** /health says ready: false, and /embed answers 503 for uncached texts. */
	loading?: boolean;
	servesCached?: boolean;
	cachedTexts?: readonly string[];
	vectorPrefix?: string;
	/** Only /embed answers 503 (the model is being reloaded). */
	embedLoading?: boolean;
	retryAfterSec?: number;
	/** Delay every answer (ms). */
	delayMs?: number;
	/** Extra delay (ms) of /health, of query requests and of document requests; they add to `delayMs`. */
	healthDelayMs?: number;
	queryDelayMs?: number;
	docDelayMs?: number;
	/** /embed answers vectors whose first component is NaN. */
	nanVectors?: boolean;
}

export function fakeServer(options: FakeOptions = {}) {
	const opt: FakeOptions = { name: "eg-embed", dim: 768, model: "test/embed-1", docFormat: "title: {title} | text: {text}", retryAfterSec: 5, ...options };
	const log: { path: string; body?: any }[] = [];
	const docTitles: string[] = [];
	const server = Bun.serve({
		port: 0,
		hostname: "127.0.0.1",
		async fetch(req) {
			const url = new URL(req.url);
			const body = req.method === "POST" ? await req.json() : undefined;
			log.push({ path: url.pathname, body });
			const extra = url.pathname === "/health" ? opt.healthDelayMs : body?.kind === "query" ? opt.queryDelayMs : body?.kind === "document" ? opt.docDelayMs : 0;
			const wait = (opt.delayMs ?? 0) + (extra ?? 0);
			if (wait) await new Promise((r) => setTimeout(r, wait));
			if (url.pathname === "/health")
				return Response.json({
					name: opt.name, version: "0.1.0", model: opt.model, dtype: "float32", device: "cpu", dim: opt.dim, dims: [768, 512, 256, 128],
					query_prompt: "SearchQuery", ...(opt.docFormat === null ? {} : { doc_format: opt.docFormat }),
					ready: !opt.loading, error: null, cache_entries: opt.cachedTexts?.length ?? 0, uptime_sec: 1, pid: 1,
					...(opt.servesCached === undefined ? {} : { serves_cached: opt.servesCached }),
				});
			if (url.pathname === "/embed") {
				const docs: { title: string; text: string }[] = body.kind === "document" ? body.docs : [];
				const items: string[] = body.kind === "query" ? body.texts : docs.map((d) => `${d.title} ${d.text}`);
				let cached = 0;
				if (opt.cachedTexts) for (const t of items) if (opt.cachedTexts.includes(t)) cached++;
				if (opt.embedLoading || (opt.loading && !(opt.servesCached && cached === items.length))) {
					return Response.json({ error: "loading", retry_after_sec: opt.retryAfterSec }, { status: 503 });
				}
				for (const d of docs) docTitles.push(d.title);
				return Response.json({
					model: opt.model, dim: opt.dim, encoding: "f32-b64", cached, ms: 1,
					vectors: items.map((t) => {
						const v = opt.dim === 768 ? encode((opt.vectorPrefix ?? "") + t) : new Float32Array(opt.dim!);
						if (opt.nanVectors) v[0] = Number.NaN;
						return b64(v);
					}),
				});
			}
			return Response.json({ error: "not found" }, { status: 404 });
		},
	});
	return {
		url: `http://127.0.0.1:${server.port}`,
		port: server.port,
		opt,
		log,
		docTitles,
		embedRequests: () => log.filter((l) => l.path === "/embed"),
		stop: () => server.stop(true),
	};
}
