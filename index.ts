import { fileURLToPath } from "node:url";
import { getAgentDir, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import { createEmbeddingService } from "./api.ts";
import { embeddingConfigPath } from "./config.ts";
import { EMBEDDING_API_VERSION, EMBEDDING_CONNECT, type EmbeddingApi, type EmbeddingConnect } from "./link/embedding-link.ts";
import { createEmbeddingScreens } from "./screens.ts";

const installScript = fileURLToPath(new URL("./server/install.sh", import.meta.url));
// pi loads fresh modules on /reload. Only the prompt latch lives for the lifetime of the process.
const prompted = Symbol.for("pi-embedding-gemma2.prompted");
const lifetime = process as typeof process & { [prompted]?: true };

function show(ctx: ExtensionContext, message: string) {
	if (ctx.hasUI) ctx.ui.notify(message, "info");
	else console.log(message);
}

export default function embeddingExtension(pi: ExtensionAPI) {
	const { api: core, client } = createEmbeddingService({ agentDir: getAgentDir });
	const screens = createEmbeddingScreens(getAgentDir, client);
	const child = process.env.PI_SUBAGENT_CHILD === "1";
	let ui: ExtensionContext["ui"] | undefined;
	let firstQuery = true;

	const api: EmbeddingApi = {
		...core,
		async embedQueries(texts, opts) {
			if (firstQuery) {
				firstQuery = false;
				if (ui && !child && !lifetime[prompted]) {
					const question = screens.askEmbeddingChoice(ui);
					if (question) {
						lifetime[prompted] = true;
						// No address for this search. Do not make it wait for an answer to the dialog.
						void question;
						return undefined;
					}
				}
			}
			return core.embedQueries(texts, opts);
		},
	};

	// The caller only accepts replies delivered during emit(), before the loader's first await.
	pi.events.on(EMBEDDING_CONNECT, (data: unknown) => {
		const request = data as Partial<EmbeddingConnect> | null | undefined;
		if (request?.want === EMBEDDING_API_VERSION && typeof request.reply === "function") request.reply(api);
	});

	if (child) return;
	pi.on("session_start", (_event, ctx) => {
		ui = ctx.hasUI ? ctx.ui : undefined;
	});
	pi.on("session_shutdown", () => {
		ui = undefined;
	});

	pi.registerCommand("embedding", {
		description: "Check the embedding server (status) or change its address and mode (setup)",
		async handler(args, ctx) {
			const command = args.trim();
			if (command && command !== "status" && command !== "setup") {
				show(ctx, "Usage: /embedding [status|setup]");
				return;
			}
			if (command === "setup" && ctx.hasUI) {
				await screens.embeddingSettings(ctx.ui);
				return;
			}
			const file = embeddingConfigPath(getAgentDir());
			const { mode, url, timeoutMs } = api.settings();
			const status = await api.probe();
			const lines = [
				`Settings: ${file}`,
				`mode: ${mode} · url: ${url || "(not set)"} · timeoutMs: ${timeoutMs}`,
				`Status (${status.state}): ${api.statusLine(status)}`,
			];
			const { info, latencyMs } = status;
			if (info) {
				lines.push(`Model: ${info.model} · dimensions: ${info.dim}`, `docFormat: ${info.docFormat}`);
				lines.push(`Server version: ${info.version ?? "(not reported)"} · device: ${info.device ?? "(not reported)"}`);
			}
			if (latencyMs !== undefined) lines.push(`Latency: ${Math.round(latencyMs)} ms`);
			if (!url || status.state === "unreachable" || status.state === "invalid") {
				lines.push(`To install the embedding server, run: ${JSON.stringify(installScript)}`);
			}
			if (command === "setup") {
				lines.push(`Edit ${file} and set "mode" to "on" and "url" to your server's http(s) address. Set "mode" to "off" to disable embeddings.`);
			}
			show(ctx, lines.join("\n"));
		},
	});
}
