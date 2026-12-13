import { readFileSync } from "node:fs";
import { createEmbeddingClient, cosine, EMBEDDING_DIM, MAX_BATCH, topK } from "./client.ts";
import { loadEmbeddingConfig } from "./config.ts";
import { EMBEDDING_API_VERSION, type EmbeddingApi } from "./link/embedding-link.ts";

type Options = { agentDir: string | (() => string); provider?: string };
const packageVersion: string = JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf8")).version;

/** Create an embedding API without loading pi or any of its extensions. */
export function createEmbeddingApi(opts: Options): EmbeddingApi {
	return createEmbeddingService(opts).api;
}

/** The extension pairs this API with screens that use the same client's connection state. */
export function createEmbeddingService({ agentDir, provider = packageVersion }: Options) {
	const client = createEmbeddingClient(agentDir);
	const api: EmbeddingApi = {
		version: EMBEDDING_API_VERSION,
		provider,
		dim: EMBEDDING_DIM,
		maxBatch: MAX_BATCH,
		settings() {
			const { config: { mode, url, timeoutMs }, invalid } = loadEmbeddingConfig(agentDir);
			return invalid === undefined ? { mode, url, timeoutMs } : { mode, url, timeoutMs, invalid };
		},
		status: client.embeddingStatus,
		statusLine(status) {
			try { return client.embeddingStatusLine(status); } catch { return client.embeddingStatusLine(); }
		},
		async probe() {
			try { return await client.probeEmbedding(); } catch { return client.embeddingStatus(); }
		},
		async serverInfo(opts) {
			try { return await client.currentServerInfo(opts); } catch { return undefined; }
		},
		async embedQueries(texts, opts) {
			try { return await client.embedQueries(texts, opts); } catch { return undefined; }
		},
		async embedDocuments(docs, opts) {
			try { return await client.embedDocuments(docs, opts); } catch { return undefined; }
		},
		cosine(a, b) {
			try { return cosine(a, b); } catch { return 0; }
		},
		topK(query, vectors, k) {
			try { return topK(query, vectors, k); } catch { return []; }
		},
	};
	return { api, client };
}
