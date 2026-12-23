// Loads the package in a real omp process. Slash commands run without a model request, so the key is a dummy.
import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fakeServer } from "./fake-embed-server.ts";

const root = join(import.meta.dir, "..");
const omp = Bun.which("omp");

async function runOmp(dir: string, command: string) {
	const env: Record<string, string | undefined> = { ...process.env, PI_CODING_AGENT_DIR: dir, ANTHROPIC_API_KEY: "dummy" };
	// A named profile would ignore PI_CODING_AGENT_DIR; a child marker would drop the command.
	for (const name of ["OMP_PROFILE", "PI_PROFILE", "PI_SUBAGENT_CHILD"]) delete env[name];
	const args = ["-p", "--no-session", "--no-extensions", "--model", "anthropic/claude-haiku-5-5", "-e", root, "-e", join(dir, "consumer.ts"), command];
	const proc = Bun.spawn([omp!, ...args], { cwd: dir, env, stdin: "ignore", stdout: "pipe", stderr: "pipe" });
	const [out, err] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited]);
	return out + err;
}

test.skipIf(!omp)("omp loads the package, reads its own agent directory and serves another extension", async () => {
	const dir = mkdtempSync(join(tmpdir(), "embedding-omp-"));
	const server = fakeServer();
	try {
		writeFileSync(join(dir, "embedding.json"), JSON.stringify({ url: server.url }));
		writeFileSync(join(dir, "consumer.ts"), `
import { connectEmbedding } from ${JSON.stringify(join(root, "link/embedding-link.ts"))};
export default function (pi) {
	pi.registerCommand("consumer", { description: "test", async handler() {
		const result = await connectEmbedding(pi)?.embedQueries(["car"]);
		console.log("CONSUMER", result?.vectors[0].length, result?.info.model);
	} });
}
`);
		const status = await runOmp(dir, "/embedding status");
		expect(status).toContain(`Settings: ${join(dir, "embedding.json")}`);
		expect(status).toContain("Status (ok)");
		expect(await runOmp(dir, "/consumer")).toContain("CONSUMER 768 test/embed-1");
	} finally {
		server.stop();
		rmSync(dir, { recursive: true, force: true });
	}
}, 60_000);
