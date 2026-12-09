// server/install.sh: argument checks and the service files it renders (a dry run: no virtualenv, no model).
import { test, expect, beforeAll, afterAll } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";

const repo = path.resolve(import.meta.dir, "..");
const script = path.join(repo, "server", "install.sh");
let suiteDir: string;
let n = 0;

beforeAll(() => {
	fs.mkdirSync(path.join(repo, ".test-tmp"), { recursive: true });
	suiteDir = fs.mkdtempSync(path.join(repo, ".test-tmp", "install-"));
});
afterAll(() => {
	if (suiteDir) fs.rmSync(suiteDir, { recursive: true, force: true });
});

function install(args: string[], os: "Linux" | "Darwin", legacy?: "plist" | "loaded") {
	const dir = path.join(suiteDir, `install-${++n}`);
	const units = path.join(dir, "units");
	const home = path.join(dir, "home");
	const stub = path.join(dir, "bin");
	const plist = path.join(home, "Library/LaunchAgents/dev.pi-autolearn.eg-embed.plist");
	const log = path.join(dir, "launchctl.log");
	fs.mkdirSync(stub, { recursive: true });
	fs.writeFileSync(path.join(stub, "uname"), `#!/bin/sh\necho ${os}\n`, { mode: 0o755 });
	fs.writeFileSync(path.join(stub, "launchctl"), `#!/bin/sh
printf '%s\\n' "$*" >> "$LAUNCHCTL_LOG"
[ "$1" = print ] && [ "$2" = "gui/$(id -u)/dev.pi-autolearn.eg-embed" ] && [ "$LEGACY_LOADED" = 1 ]
`, { mode: 0o755 });
	if (legacy === "plist") {
		fs.mkdirSync(path.dirname(plist), { recursive: true });
		fs.writeFileSync(plist, "original plist");
	}
	const r = Bun.spawnSync(["bash", script, "--skip-venv", "--units-dir", units, ...args], {
		env: { ...process.env, HOME: home, PATH: `${stub}:${process.env.PATH ?? ""}`, LAUNCHCTL_LOG: log, LEGACY_LOADED: legacy === "loaded" ? "1" : "0" },
	});
	return { code: r.exitCode, err: r.stderr.toString(), out: r.stdout.toString(), units, plist, log };
}
const read = (units: string, name: string) => fs.readFileSync(path.join(units, name), "utf8");

test("install: the chosen model is written into the launchd agent", () => {
	const r = install(["--model", "acme/embed-small_v2.1", "--dir", "/opt/eg"], "Darwin");
	expect(r.code).toBe(0);
	const plist = read(r.units, "dev.pi-embedding-gemma2.eg-embed.plist");
	expect(plist).toContain("<key>Label</key>\n\t<string>dev.pi-embedding-gemma2.eg-embed</string>");
	expect(r.out).toContain("/embedding setup");
	expect(plist).toContain("<key>EG_MODEL</key>\n\t\t<string>acme/embed-small_v2.1</string>");
	expect(plist).not.toContain("@");
	expect(read(install([], "Darwin").units, "dev.pi-embedding-gemma2.eg-embed.plist")).toContain("<string>google/embeddinggemma-2</string>");
});

test("install: the chosen model is written into the systemd service (Linux branch, stubbed uname)", () => {
	const r = install(["--model", "acme/embed-small_v2.1", "--dir", "/opt/eg"], "Linux");
	expect(r.code).toBe(0);
	const service = read(r.units, "eg-embed.service");
	expect(service).toContain("Environment=EG_MODEL=acme/embed-small_v2.1 EG_THREADS=4");
	expect(service).toContain("ExecStart=/opt/eg/.venv/bin/python /opt/eg/eg_embed_server.py");
	expect(service).not.toContain("@");
	expect(read(install([], "Linux").units, "eg-embed.service")).toContain("EG_MODEL=google/embeddinggemma-2 ");
});

test("install: a model id with unsafe characters, or a relative --dir, is refused before anything is written", () => {
	for (const model of ["bad model", "a;b", "$(x)", "a\"b", "-flag", "a&b"]) {
		const r = install(["--model", model], "Linux");
		expect(r.code).toBe(1);
		expect(r.err).toContain("--model");
		expect(fs.existsSync(r.units)).toBe(false);
	}
	for (const dir of ["relative/dir", "~/x", "./x"]) {
		const r = install(["--dir", dir], "Linux");
		expect(r.code).toBe(1);
		expect(r.err).toContain("--dir must be an absolute path");
		expect(fs.existsSync(r.units)).toBe(false);
	}
});

for (const legacy of ["plist", "loaded"] as const) {
	test(`install: a legacy LaunchAgent (${legacy}) blocks installation without changing it`, () => {
		const r = install([], "Darwin", legacy);
		expect(r.code).toBe(1);
		expect(r.err).toContain("launchctl bootout gui/$UID/dev.pi-autolearn.eg-embed");
		expect(r.err).toContain('rm -f "$HOME/Library/LaunchAgents/dev.pi-autolearn.eg-embed.plist"');
		expect(r.err).toContain("Confirm the old process has exited");
		expect(r.out).not.toContain("bootstrap");
		expect(fs.existsSync(r.units)).toBe(false);
		if (legacy === "plist") {
			expect(fs.readFileSync(r.plist, "utf8")).toBe("original plist");
			expect(fs.existsSync(r.log)).toBe(false);
		} else {
			expect(fs.readFileSync(r.log, "utf8")).toBe(`print gui/${process.getuid!()}/dev.pi-autolearn.eg-embed\n`);
		}
	});
}
