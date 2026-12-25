// The embedding client: settings file, health check, embedding calls with their fallbacks,
// the one-time question and the settings screen.
import { test, expect, beforeAll, afterAll, beforeEach, spyOn } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { createEmbeddingClient, cosine, DOC_RETRY_MS, topK, UNREACHABLE_BACKOFF_MS } from "../client.ts";
import { embeddingConfigPath as configPath, loadEmbeddingConfig as loadConfig, normalizeServerUrl, updateEmbeddingConfig as updateConfig } from "../config.ts";
import { tryLockFile, withFileLockSync } from "../lockfile.ts";
import { createEmbeddingScreens, type EmbeddingUI } from "../screens.ts";
import { encode, fakeServer } from "./fake-embed-server.ts";

const repo = path.resolve(import.meta.dir, "..");
let suiteDir: string;
let agentDir: string;
let n = 0;

beforeAll(() => {
	fs.mkdirSync(path.join(repo, ".test-tmp"), { recursive: true });
	suiteDir = fs.mkdtempSync(path.join(repo, ".test-tmp", "embedding-"));
});
afterAll(() => {
	if (suiteDir) fs.rmSync(suiteDir, { recursive: true, force: true });
});
beforeEach(() => {
	agentDir = path.join(suiteDir, `agent-${++n}`);
	fs.mkdirSync(agentDir, { recursive: true });
	resetEmbeddingState();
});

const embeddingConfigPath = () => configPath(agentDir);
const loadEmbeddingConfig = () => loadConfig(agentDir);
const updateEmbeddingConfig = (mutate: Parameters<typeof updateConfig>[1]) => updateConfig(agentDir, mutate);
const client = createEmbeddingClient(() => agentDir);
const { checkHealth, currentServerInfo, embedDocuments, embedQueries, embeddingStatus, embeddingStatusLine, resetEmbeddingState } = client;
const { embeddingSettings, askEmbeddingChoice } = createEmbeddingScreens(() => agentDir, client);

const writeConfig = (c: unknown) => fs.writeFileSync(embeddingConfigPath(), typeof c === "string" ? c : JSON.stringify(c));
const readConfigFile = () => JSON.parse(fs.readFileSync(embeddingConfigPath(), "utf8"));

/** A queued fake UI: select/input take the next answer; a function answer sees the title. */
function queuedUI(answers: (string | undefined | ((title: string, options?: string[]) => string | undefined))[]) {
	const asked: { kind: string; title: string; options?: string[] }[] = [];
	const next = (kind: string, title: string, options?: string[]) => {
		asked.push({ kind, title, options });
		if (!answers.length) throw new Error(`unexpected ${kind}: ${title}`);
		const a = answers.shift();
		return typeof a === "function" ? a(title, options) : a;
	};
	const ui: EmbeddingUI = {
		select: async (title, options) => next("select", title, options),
		input: async (title) => next("input", title),
		notify: () => {},
	};
	return { ui, asked, left: () => answers.length };
}

// ---------------------------------------------------------------- settings file

test("config: a missing file gives the defaults; an invalid one is off with the reason and never throws", () => {
	expect(loadEmbeddingConfig()).toEqual({ config: { mode: "on", url: "", timeoutMs: 2000 } });
	expect(embeddingStatus().state).toBe("unset");
	for (const bad of ["{not json", "[1]", { mode: "maybe" }, { url: 5 }, { url: "ftp://x" }, { timeoutMs: "fast" }, { timeoutMs: 5 }, { snoozeUntil: "tomorrow" }]) {
		writeConfig(bad);
		const r = loadEmbeddingConfig();
		expect(r.config.mode).toBe("off");
		expect(typeof r.invalid).toBe("string");
		expect(embeddingStatus()).toMatchObject({ state: "invalid" });
		expect(embeddingStatus().error).toBe(r.invalid);
	}
	writeConfig({ mode: "on", url: "server.example:18765/", timeoutMs: 1500 });
	expect(loadEmbeddingConfig()).toEqual({ config: { mode: "on", url: "http://server.example:18765", timeoutMs: 1500 } });
	expect(normalizeServerUrl("https://server.example")).toBe("https://server.example");
	expect(normalizeServerUrl("  ")).toBeUndefined();
	expect(normalizeServerUrl("ftp://server.example")).toBeUndefined();
});

test("config: writes keep unknown keys, go through a temp file and lock, and refuse to overwrite an invalid file", () => {
	writeConfig({ mode: "on", url: "", extra: { keep: [1, 2] }, other: "x" });
	const after = updateEmbeddingConfig((c) => {
		c.url = "http://server.example:18765";
		c.snoozeUntil = 5;
	});
	expect(after).toEqual({ mode: "on", url: "http://server.example:18765", timeoutMs: 2000, snoozeUntil: 5 });
	expect(readConfigFile()).toEqual({ mode: "on", url: "http://server.example:18765", timeoutMs: 2000, snoozeUntil: 5, extra: { keep: [1, 2] }, other: "x" });
	updateEmbeddingConfig((c) => void delete c.snoozeUntil);
	expect(readConfigFile()).not.toHaveProperty("snoozeUntil");
	expect(fs.readdirSync(agentDir).sort()).toEqual(["embedding.json"]);
	// A first write creates the file with the defaults.
	fs.rmSync(embeddingConfigPath());
	updateEmbeddingConfig((c) => void (c.mode = "off"));
	expect(readConfigFile()).toEqual({ mode: "off", url: "", timeoutMs: 2000 });
	// An invalid file is left alone.
	writeConfig("{broken");
	expect(() => updateEmbeddingConfig((c) => void (c.mode = "on"))).toThrow();
	expect(fs.readFileSync(embeddingConfigPath(), "utf8")).toBe("{broken");
	// A lock left by a dead process is taken over once it is old; a fresh one makes the write wait and fail.
	writeConfig({});
	const lock = `${embeddingConfigPath()}.lock`;
	fs.writeFileSync(lock, "999999\n");
	const old = new Date(Date.now() - 60_000);
	fs.utimesSync(lock, old, old);
	updateEmbeddingConfig((c) => void (c.mode = "off"));
	expect(readConfigFile().mode).toBe("off");
	expect(fs.existsSync(lock)).toBe(false);
});

// ---------------------------------------------------------------- health check

test("health: a valid server passes with its model, format and latency; the test query is embedded", async () => {
	const s = fakeServer();
	try {
		const r = await checkHealth(s.url);
		expect(r).toMatchObject({ ok: true, state: "ok", info: { model: "test/embed-1", dim: 768, docFormat: "title: {title} | text: {text}", queryPrompt: "SearchQuery" } });
		expect(r.latencyMs).toBeGreaterThanOrEqual(0);
		expect(s.log.map((l) => `${l.path}`)).toEqual(["/health", "/embed"]);
		expect(s.log[1].body).toMatchObject({ kind: "query" });
	} finally {
		s.stop();
	}
});

test("health: wrong name, wrong dimension and a missing doc_format are invalid; loading and a dead port are reported", async () => {
	for (const [opts, why] of [
		[{ name: "other-server" }, "eg-embed"],
		[{ dim: 512 }, "768"],
		[{ docFormat: null }, "doc_format"],
	] as const) {
		const s = fakeServer(opts);
		try {
			const r = await checkHealth(s.url);
			expect(r.ok).toBe(false);
			expect(r.state).toBe("invalid");
			expect(r.error).toContain(why);
		} finally {
			s.stop();
		}
	}
	const loading = fakeServer({ loading: true });
	try {
		expect(await checkHealth(loading.url)).toMatchObject({ ok: false, state: "loading" });
	} finally {
		loading.stop();
	}
	const dead = fakeServer();
	const url = dead.url;
	dead.stop();
	expect(await checkHealth(url)).toMatchObject({ ok: false, state: "unreachable" });
});

test("health: a server that does not answer in time times out", async () => {
	const s = fakeServer({ delayMs: 400 });
	try {
		const t0 = Date.now();
		const r = await checkHealth(s.url, 100);
		expect(r).toMatchObject({ ok: false, state: "unreachable" });
		expect(r.error).toContain("안에 답하지 않음");
		expect(Date.now() - t0).toBeLessThan(350);
	} finally {
		s.stop();
	}
});

test("health: the connection test always uses the server and does not populate the query cache", async () => {
	const s = fakeServer();
	try {
		writeConfig({ mode: "on", url: s.url });
		expect(await checkHealth(s.url)).toMatchObject({ ok: true });
		expect(await embedQueries(["health check"])).toBeDefined();
		expect(await checkHealth(s.url)).toMatchObject({ ok: true });
		expect(s.log.map((r) => r.path)).toEqual(["/health", "/embed", "/embed", "/health", "/embed"]);
	} finally {
		s.stop();
	}
});

// ---------------------------------------------------------------- embedding calls

test("embed: queries and documents come back as float32 vectors; documents go in requests of at most 64", async () => {
	const s = fakeServer();
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 2000 });
		const q = await embedQueries(["automobile build"]);
		expect(q?.vectors).toHaveLength(1);
		expect(q!.vectors[0]).toBeInstanceOf(Float32Array);
		expect(q!.vectors[0]).toHaveLength(768);
		expect(Array.from(q!.vectors[0])).toEqual(Array.from(encode("automobile build")));
		expect(q!.info).toMatchObject({ model: "test/embed-1", docFormat: "title: {title} | text: {text}" });
		const docs = Array.from({ length: 130 }, (_, i) => ({ title: `t${i}`, text: `car ${i}` }));
		const d = await embedDocuments(docs);
		expect(d?.vectors).toHaveLength(130);
		expect(s.embedRequests().filter((r) => r.body.kind === "document").map((r) => r.body.docs.length)).toEqual([64, 64, 2]);
		expect(Array.from(d!.vectors[129])).toEqual(Array.from(encode("t129 car 129")));
		expect(embeddingStatus()).toMatchObject({ state: "ok" });
		expect(embeddingStatusLine()).toContain("test/embed-1");
	} finally {
		s.stop();
	}
});

test("embed: a repeated query returns its own vector without contacting the server or changing its status", async () => {
	const s = fakeServer({ queryDelayMs: 10 });
	try {
		writeConfig({ mode: "on", url: s.url });
		const first = (await embedQueries(["car"]))!.vectors[0];
		expect(first).toEqual(encode("car"));
		const status = embeddingStatus();
		s.log.length = 0;
		const again = (await embedQueries(["car"]))!;
		expect(again.ms).toBe(0);
		expect(again.vectors[0]).toEqual(first);
		expect(again.vectors[0]).not.toBe(first);
		first.fill(0);
		again.vectors[0].fill(0);
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("car"));
		expect(s.log).toEqual([]);
		expect(embeddingStatus()).toEqual(status);
	} finally {
		s.stop();
	}
});

test("embed: a partial query hit sends only distinct missing texts in batches and preserves input order", async () => {
	const s = fakeServer();
	try {
		writeConfig({ mode: "on", url: s.url });
		expect(await embedQueries(["car"])).toBeDefined();
		s.log.length = 0;
		const texts = ["build", "car", "build", "retry", "car"];
		const result = (await embedQueries(texts, { batch: 1 }))!;
		expect(result.vectors).toEqual(texts.map(encode));
		expect(result.vectors[0]).not.toBe(result.vectors[2]);
		expect(result.vectors[1]).not.toBe(result.vectors[4]);
		expect(s.log).toEqual([
			{ path: "/embed", body: { kind: "query", texts: ["build"] } },
			{ path: "/embed", body: { kind: "query", texts: ["retry"] } },
		]);
	} finally {
		s.stop();
	}
});

test("embed: a model switch on a partial hit re-embeds every text under the new model", async () => {
	const s = fakeServer();
	try {
		writeConfig({ mode: "on", url: s.url });
		expect(await embedQueries(["car"])).toBeDefined();
		s.opt.model = "test/embed-2";
		s.opt.vectorPrefix = "vault ";
		s.log.length = 0;
		const result = (await embedQueries(["car", "build"]))!;
		expect(result.info.model).toBe("test/embed-2");
		expect(result.vectors).toEqual([encode("vault car"), encode("vault build")]);
		expect(s.embedRequests().map((r) => r.body.texts)).toEqual([["build"], ["car", "build"]]);
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("vault car"));
		expect(s.log.map((r) => r.path)).toEqual(["/embed", "/embed", "/health"]);
	} finally {
		s.stop();
	}
});

test("embed: resetting a URL forgets only its queries and resetting all forgets the rest", async () => {
	const a = fakeServer();
	const b = fakeServer({ vectorPrefix: "vault " });
	try {
		writeConfig({ mode: "on", url: a.url });
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("car"));
		writeConfig({ mode: "on", url: b.url });
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("vault car"));
		resetEmbeddingState(a.url);
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("vault car"));
		expect(b.embedRequests()).toHaveLength(1);
		writeConfig({ mode: "on", url: a.url });
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("car"));
		expect(a.embedRequests()).toHaveLength(2);
		resetEmbeddingState();
		writeConfig({ mode: "on", url: b.url });
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("vault car"));
		expect(b.embedRequests()).toHaveLength(2);
	} finally {
		a.stop();
		b.stop();
	}
});

test("embed: off, unset and invalid settings return undefined without contacting anything", async () => {
	const s = fakeServer();
	try {
		for (const c of [{ mode: "off", url: s.url }, { mode: "on", url: "" }, "{bad"]) {
			writeConfig(c);
			expect(await embedQueries(["x"])).toBeUndefined();
			expect(await embedDocuments([{ title: "a", text: "b" }])).toBeUndefined();
		}
		expect(s.log).toHaveLength(0);
	} finally {
		s.stop();
	}
});

test("embed: a failure returns undefined, is remembered, and the server is left alone for five minutes", async () => {
	const s = fakeServer();
	const url = s.url;
	writeConfig({ mode: "on", url, timeoutMs: 500 });
	expect(await embedQueries(["a"])).toBeDefined();
	s.stop();
	const t0 = Date.now();
	expect(await embedQueries(["b"])).toBeUndefined();
	expect(Date.now() - t0).toBeLessThan(2000);
	const st = embeddingStatus();
	expect(st.state).toBe("unreachable");
	expect(st.retryAt! - Date.now()).toBeGreaterThan(4.9 * 60_000);
	expect(st.retryAt! - Date.now()).toBeLessThanOrEqual(5 * 60_000);
	expect(embeddingStatusLine(st)).toContain("분 뒤 다시 시도");
	// Even a server that is back is not asked until the time is up.
	const back = Bun.serve({ port: Number(new URL(url).port), hostname: "127.0.0.1", fetch: () => Response.json({}) });
	try {
		const t1 = Date.now();
		expect(await embedQueries(["c"])).toBeUndefined();
		expect(Date.now() - t1).toBeLessThan(50);
	} finally {
		back.stop(true);
	}
});

test("embed: a timeout before receiving metadata keeps the five-minute backoff", async () => {
	const s = fakeServer({ delayMs: 400 });
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 100 });
		expect(await embedQueries(["a"])).toBeUndefined();
		const st = embeddingStatus();
		expect(st.state).toBe("unreachable");
		expect(st.retryAt! - Date.now()).toBeGreaterThan(UNREACHABLE_BACKOFF_MS - 1000);
		const calls = s.log.length;
		expect(await embedQueries(["a"])).toBeUndefined();
		expect(s.log).toHaveLength(calls);
	} finally {
		s.stop();
	}
});

test("embed: a known server's timeout backoff grows to five minutes and resets on success", async () => {
	const s = fakeServer();
	let now = Date.now();
	const clock = spyOn(Date, "now").mockImplementation(() => now);
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 100 });
		expect(await currentServerInfo()).toBeDefined();
		s.opt.queryDelayMs = 400;
		for (const seconds of [5, 10, 20, 40, 80, 160, 300, 300]) {
			const before = s.embedRequests().length;
			expect(await embedQueries(["slow"])).toBeUndefined();
			const st = embeddingStatus();
			expect(st.state).toBe("unreachable");
			expect(st.retryAt).toBe(now + seconds * 1000);
			expect(embeddingStatusLine(st)).toContain("서버 응답 지연");
			expect(await embedQueries(["still paused"])).toBeUndefined();
			expect(s.embedRequests()).toHaveLength(before + 1);
			now = st.retryAt!;
			expect(embeddingStatus().retryAt).toBeUndefined();
			expect(embeddingStatusLine(st)).not.toContain("뒤 다시 시도");
		}
		s.opt.queryDelayMs = 0;
		expect(await embedQueries(["recovered"])).toBeDefined();
		expect(embeddingStatus()).toMatchObject({ state: "ok", retryAt: undefined });
		s.opt.queryDelayMs = 400;
		expect(await embedQueries(["new timeout"])).toBeUndefined();
		expect(embeddingStatus().retryAt).toBe(now + 5000);
	} finally {
		clock.mockRestore();
		s.stop();
	}
});

test("embed: 503 while loading is honoured with retry_after_sec, then the server is used", async () => {
	const s = fakeServer({ embedLoading: true, retryAfterSec: 1 });
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 1000 });
		expect(await embedQueries(["a"])).toBeUndefined();
		const st = embeddingStatus();
		expect(st.state).toBe("loading");
		expect(st.retryAt! - Date.now()).toBeLessThanOrEqual(1000);
		expect(embeddingStatusLine(st)).toContain("모델을 읽는 중");
		const calls = s.log.length;
		expect(await embedQueries(["a"])).toBeUndefined();
		expect(s.log).toHaveLength(calls); // not contacted during the wait
		s.opt.embedLoading = false;
		await Bun.sleep(1100);
		expect(await embedQueries(["a"])).toBeDefined();
		expect(embeddingStatus().state).toBe("ok");
	} finally {
		s.stop();
	}
});

test("embed: a server whose health says it is still loading is retried after the default wait", async () => {
	const s = fakeServer({ loading: true });
	try {
		writeConfig({ mode: "on", url: s.url });
		expect(await embedQueries(["a"])).toBeUndefined();
		expect(embeddingStatus()).toMatchObject({ state: "loading" });
		expect(s.log.map((l) => l.path)).toEqual(["/health"]);
	} finally {
		s.stop();
	}
});

test("embed: a server can serve cached queries and documents before it is ready", async () => {
	const s = fakeServer({ loading: true, servesCached: true, cachedTexts: ["car", "a car"], retryAfterSec: 1 });
	try {
		writeConfig({ mode: "on", url: s.url });
		expect((await embedQueries(["car"]))?.vectors[0]).toEqual(encode("car"));
		expect((await embedDocuments([{ title: "a", text: "car" }]))?.vectors[0]).toEqual(encode("a car"));
		expect(await embedQueries(["car", "build"])).toBeUndefined();
		const st = embeddingStatus();
		expect(st.state).toBe("loading");
		expect(st.retryAt! - Date.now()).toBeGreaterThan(0);
		expect(st.retryAt! - Date.now()).toBeLessThanOrEqual(1000);
		expect(s.log.map((r) => r.path)).toEqual(["/health", "/embed", "/health", "/embed", "/health", "/embed"]);
		expect(await embedQueries(["car"])).toBeUndefined();
		expect(s.log).toHaveLength(6);
		resetEmbeddingState(s.url);
		expect(await currentServerInfo()).toBeUndefined();
		expect(embeddingStatus().state).toBe("loading");
		expect(await checkHealth(s.url)).toMatchObject({ ok: false, state: "loading" });
		expect(s.log.slice(6).map((r) => r.path)).toEqual(["/health", "/health"]);
	} finally {
		s.stop();
	}
});

test("embed: a server with another name or dimension is invalid and left alone", async () => {
	const s = fakeServer({ dim: 512 });
	try {
		writeConfig({ mode: "on", url: s.url });
		expect(await embedQueries(["a"])).toBeUndefined();
		expect(embeddingStatus()).toMatchObject({ state: "invalid" });
		expect(embeddingStatus().retryAt).toBeDefined();
	} finally {
		s.stop();
	}
});

test("vectors: cosine and top-k", () => {
	expect(cosine([1, 0], [1, 0])).toBeCloseTo(1);
	expect(cosine([1, 0], [0, 1])).toBeCloseTo(0);
	expect(cosine([0, 0], [1, 1])).toBe(0);
	const top = topK([1, 0], [[0, 1], [1, 0], [1, 1], [1, 0]], 3);
	expect(top.map((t) => t.index)).toEqual([1, 3, 2]);
	expect(topK([1, 0], [], 3)).toEqual([]);
});

test("vectors: top-k matches a full sort on random vectors with duplicates and different lengths", () => {
	let seed = 17;
	const random = () => {
		seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
		return seed / 2 ** 31 - 1;
	};
	const vector = (n: number) => Float32Array.from({ length: n }, random);
	const query = vector(31);
	const vectors = Array.from({ length: 100 }, (_, i) => vector(i % 5 === 0 ? 17 : 31));
	vectors.push(query.slice(), new Float32Array(31), vectors[2].slice(), query.slice());
	const ranked = vectors
		.map((v, index) => ({ index, score: cosine(query, v) }))
		.sort((a, b) => b.score - a.score || a.index - b.index);
	for (const k of [-1, 0, 1, 2, 7, 37, 101, vectors.length, vectors.length + 1]) {
		expect(topK(query, vectors, k)).toEqual(ranked.slice(0, Math.max(0, k)));
	}
});

test("vectors: top-k ranks finite scores ahead of NaN without changing their order", () => {
	const query = [1, 0];
	const vectors = [[0, 1], [Infinity, 0], [1, 0], [Infinity, 0], [1, 1]];
	expect(topK(query, vectors, 2).map((m) => m.index)).toEqual([2, 4]);
	expect(topK(query, vectors, vectors.length).map((m) => m.index)).toEqual([2, 4, 0, 1, 3]);
});

// ---------------------------------------------------------------- the one-time question

test("prompt screen: a day of silence is saved in the file; skipping the session saves nothing", async () => {
	const day = queuedUI(["하루 동안 묻지 않기"]);
	const before = Date.now();
	await askEmbeddingChoice(day.ui);
	const until = readConfigFile().snoozeUntil as number;
	expect(until - before).toBeGreaterThanOrEqual(24 * 3600_000 - 5);
	expect(until - before).toBeLessThan(24 * 3600_000 + 5000);
	expect(readConfigFile().mode).toBe("on");
	// The screen respects the saved snooze.
	const quiet = queuedUI([]);
	await askEmbeddingChoice(quiet.ui);
	expect(quiet.asked).toHaveLength(0);
	writeConfig({ snoozeUntil: Date.now() - 1000 });
	const expired = queuedUI([undefined]);
	await askEmbeddingChoice(expired.ui);
	expect(expired.asked).toHaveLength(1);

	fs.rmSync(embeddingConfigPath());
	const skip = queuedUI(["이번 세션은 건너뛰기"]);
	await askEmbeddingChoice(skip.ui);
	expect(fs.existsSync(embeddingConfigPath())).toBe(false);
	// Dismissing the dialog also only skips.
	const dismiss = queuedUI([undefined]);
	await askEmbeddingChoice(dismiss.ui);
	expect(dismiss.asked).toHaveLength(1);
	expect(fs.existsSync(embeddingConfigPath())).toBe(false);
});

test("prompt: an address is tested and saved; a failing one can be saved anyway or turned off", async () => {
	const s = fakeServer();
	try {
		const ok = queuedUI(["서버 주소 입력", s.url]);
		await askEmbeddingChoice(ok.ui);
		expect(readConfigFile()).toMatchObject({ mode: "on", url: s.url });
		expect(embeddingStatus().state).toBe("ok");

		fs.rmSync(embeddingConfigPath());
		resetEmbeddingState();
		const dead = fakeServer();
		const deadUrl = dead.url;
		dead.stop();
		const anyway = queuedUI(["서버 주소 입력", "not a url", deadUrl, "그래도 저장"]);
		await askEmbeddingChoice(anyway.ui);
		expect(anyway.asked[2].title).toContain("http(s) 주소가 아닙니다");
		expect(anyway.asked[3].options).toContain("사용 안 함으로 저장");
		expect(readConfigFile()).toMatchObject({ mode: "on", url: deadUrl });

		fs.rmSync(embeddingConfigPath());
		resetEmbeddingState();
		const off = queuedUI(["서버 주소 입력", deadUrl, "사용 안 함으로 저장"]);
		await askEmbeddingChoice(off.ui);
		expect(readConfigFile()).toMatchObject({ mode: "off", url: deadUrl });
	} finally {
		s.stop();
	}
});

// ---------------------------------------------------------------- settings screen

test("settings screen: switch the mode, change the address with a test, test the connection, go back", async () => {
	const s = fakeServer();
	const dead = fakeServer();
	const deadUrl = dead.url;
	dead.stop();
	try {
		writeConfig({ mode: "on", url: s.url, keep: true });
		const q = queuedUI([
			(t) => (expect(t).toContain("모드: 켜짐"), "임베딩 검색 끄기"),
			(t) => (expect(t).toContain("모드: 꺼짐"), "연결 시험"),
			(t) => (expect(t).toContain("연결됨: test/embed-1 768차원"), "서버 주소 바꾸기 (연결 시험 포함)"),
			deadUrl,
			"저장하지 않음",
			(t) => (expect(t).toContain("바꾸지 않았습니다"), expect(readConfigFile().url).toBe(s.url), "서버 주소 바꾸기 (연결 시험 포함)"),
			deadUrl,
			"그래도 저장",
			(t) => (expect(t).toContain("주소를 저장했습니다"), "← 뒤로"),
		]);
		expect(await embeddingSettings(q.ui)).toBe("back");
		expect(q.left()).toBe(0);
		expect(readConfigFile()).toMatchObject({ mode: "on", url: deadUrl, keep: true });
		expect(await embeddingSettings(queuedUI([undefined]).ui)).toBe("cancel");
	} finally {
		s.stop();
	}
});

test("settings screen: an invalid file is reported and not overwritten", async () => {
	writeConfig("{broken");
	const q = queuedUI([
		(t) => (expect(t).toContain("설정 파일을 쓸 수 없어"), "임베딩 검색 켜기"),
		(t) => (expect(t).toContain("실패:"), "← 뒤로"),
	]);
	expect(await embeddingSettings(q.ui)).toBe("back");
	expect(fs.readFileSync(embeddingConfigPath(), "utf8")).toBe("{broken");
});

// ---------------------------------------------------------------- time budget

const DOCS = [{ title: "a", text: "car" }, { title: "b", text: "build" }];

test("deadline: /health and /embed of one query call share timeoutMs", async () => {
	const s = fakeServer({ healthDelayMs: 400, queryDelayMs: 400 });
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 600 });
		const t0 = Date.now();
		expect(await embedQueries(["car"])).toBeUndefined();
		// Each answer alone fits in 600 ms; together they do not, and the call ends at the deadline.
		expect(Date.now() - t0).toBeLessThan(900);
		const st = embeddingStatus();
		expect(st.state).toBe("unreachable");
		expect(embeddingStatusLine(st)).toContain("서버 응답 지연");
		expect(st.retryAt! - Date.now()).toBeGreaterThan(4000);
		expect(st.retryAt! - Date.now()).toBeLessThanOrEqual(5000);
	} finally {
		s.stop();
	}
});

test("deadline: deadlineMs bounds a document call without holding the server against the timeout", async () => {
	const s = fakeServer({ docDelayMs: 1500 });
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 600 });
		expect((await embedQueries(["car"]))?.vectors).toHaveLength(1);
		const t0 = Date.now();
		expect(await embedDocuments(DOCS, { deadlineMs: 300, timeoutMs: 30_000 })).toBeUndefined();
		expect(Date.now() - t0).toBeLessThan(700);
		// The caller's own deadline is not the server's fault: neither queries nor documents are paused.
		expect(embeddingStatus()).toMatchObject({ state: "ok", retryAt: undefined, docRetryAt: undefined });
		expect(await embedQueries(["build"])).toBeDefined();
		const before = s.embedRequests().length;
		expect(await embedDocuments(DOCS, { deadlineMs: 300 })).toBeUndefined();
		expect(s.embedRequests().length).toBe(before + 1);
	} finally {
		s.stop();
	}
});

test("deadline: a document timeout pauses documents for a short while, not queries", async () => {
	const s = fakeServer({ docDelayMs: 1200 });
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 600 });
		expect(await embedQueries(["car"])).toBeDefined();
		expect(await embedDocuments(DOCS, { timeoutMs: 300 })).toBeUndefined();
		const st = embeddingStatus();
		expect(st.state).toBe("ok");
		expect(st.retryAt).toBeUndefined();
		expect(st.docRetryAt! - Date.now()).toBeGreaterThan(DOC_RETRY_MS - 2000);
		expect(st.docRetryAt! - Date.now()).toBeLessThanOrEqual(DOC_RETRY_MS);
		expect(embeddingStatusLine(st)).toContain("문서 임베딩이 느려");
		// Queries keep working; documents are not even tried until the pause is over.
		expect((await embedQueries(["build"]))?.vectors).toHaveLength(1);
		const requests = s.embedRequests().length;
		expect(await embedDocuments(DOCS, { timeoutMs: 5000 })).toBeUndefined();
		expect(s.embedRequests().length).toBe(requests);
		// A document request that succeeds ends the pause.
		resetEmbeddingState(s.url);
		s.opt.docDelayMs = 0;
		expect((await embedDocuments(DOCS))?.vectors).toHaveLength(2);
		expect(embeddingStatus().docRetryAt).toBeUndefined();
	} finally {
		s.stop();
	}
});

test("deadline: a refused document connection still pauses everything for the long backoff", async () => {
	const s = fakeServer();
	const url = s.url;
	s.stop();
	writeConfig({ mode: "on", url, timeoutMs: 300 });
	expect(await embedDocuments(DOCS)).toBeUndefined();
	const st = embeddingStatus();
	expect(st.state).toBe("unreachable");
	expect(st.retryAt! - Date.now()).toBeGreaterThan(UNREACHABLE_BACKOFF_MS - 5000);
	expect(await embedQueries(["car"])).toBeUndefined();
});

test("deadline: a query cut short by the caller's deadline, or with no time left, is not held against the server", async () => {
	const s = fakeServer({ queryDelayMs: 400 });
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 2000 });
		expect(await embedQueries(["car"])).toBeDefined();
		const t0 = Date.now();
		expect(await embedQueries(["build"], { deadlineMs: 150 })).toBeUndefined();
		expect(Date.now() - t0).toBeLessThan(500);
		expect(embeddingStatus()).toMatchObject({ state: "ok", retryAt: undefined });
		const before = s.embedRequests().length;
		for (const deadlineMs of [0, -5]) expect(await embedQueries(["car"], { deadlineMs })).toBeUndefined();
		expect(await embedDocuments(DOCS, { deadlineMs: 0 })).toBeUndefined();
		// Nothing was sent and nothing was held against the server.
		expect(s.embedRequests().length).toBe(before);
		expect(embeddingStatus()).toMatchObject({ state: "ok", retryAt: undefined, docRetryAt: undefined });
		expect((await embedQueries(["vault"]))?.vectors).toHaveLength(1);
	} finally {
		s.stop();
	}
});

test("deadline: a caller deadline as long as timeoutMs still counts a hung server, even after a slow /health", async () => {
	for (const healthDelayMs of [0, 400]) {
		const s = fakeServer({ queryDelayMs: 3000, healthDelayMs });
		try {
			resetEmbeddingState();
			writeConfig({ mode: "on", url: s.url, timeoutMs: 1000 });
			// The settings' timeoutMs passed as the deadline is the caller's whole budget, not a cut: the timeout is the server's.
			expect(await embedQueries(["car"], { deadlineMs: 1000 })).toBeUndefined();
			const st = embeddingStatus();
			expect(st.state).toBe("unreachable");
			expect(st.retryAt! - Date.now()).toBeGreaterThan(4000);
			expect(st.retryAt! - Date.now()).toBeLessThanOrEqual(5000);
		} finally {
			s.stop();
		}
	}
});

test("options: a batch, timeout or deadline that is not a usable number counts as not given", async () => {
	const s = fakeServer();
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 2000 });
		const docs = [...DOCS, { title: "c", text: "tree" }];
		for (const batch of [Number.NaN, 0, -1, Number.POSITIVE_INFINITY, 1.7, "2" as unknown as number]) {
			const r = await embedDocuments(docs, { batch });
			expect(r?.vectors).toHaveLength(docs.length);
		}
		for (const [i, bad] of [Number.NaN, Number.POSITIVE_INFINITY, "1" as unknown as number].entries()) {
			expect((await embedQueries([`car ${i}`], { deadlineMs: bad }))?.vectors).toHaveLength(1);
			expect((await embedQueries([`build ${i}`], { timeoutMs: bad }))?.vectors).toHaveLength(1);
			expect((await embedDocuments(DOCS, { deadlineMs: bad, timeoutMs: bad }))?.vectors).toHaveLength(2);
		}
		expect(embeddingStatus()).toMatchObject({ state: "ok", retryAt: undefined, docRetryAt: undefined });
	} finally {
		s.stop();
	}
});

test("embed: a vector with a NaN or infinite component makes the answer invalid", async () => {
	const s = fakeServer({ nanVectors: true });
	try {
		writeConfig({ mode: "on", url: s.url, timeoutMs: 2000 });
		expect(await embedQueries(["car"])).toBeUndefined();
		const st = embeddingStatus();
		expect(st.state).toBe("invalid");
		expect(st.error).toContain("NaN");
		expect(st.retryAt! - Date.now()).toBeGreaterThan(UNREACHABLE_BACKOFF_MS - 1000);
	} finally {
		s.stop();
	}
});

test("server info: model and format without embedding anything, cached while recent, undefined when unusable", async () => {
	const s = fakeServer();
	try {
		expect(await currentServerInfo()).toBeUndefined();
		expect(s.log).toHaveLength(0);
		writeConfig({ mode: "on", url: s.url, timeoutMs: 2000 });
		const info = await currentServerInfo();
		expect(info).toMatchObject({ model: "test/embed-1", dim: 768, docFormat: "title: {title} | text: {text}" });
		expect(embeddingStatus().state).toBe("ok");
		// A second call uses the recent answer; neither call embeds anything.
		expect(await currentServerInfo()).toEqual(info!);
		expect(s.log.map((l) => l.path)).toEqual(["/health"]);
		// The caller's copy is its own.
		info!.model = "changed";
		expect((await currentServerInfo())?.model).toBe("test/embed-1");
		expect(await currentServerInfo({ deadlineMs: 0 })).toBeUndefined();
		writeConfig({ mode: "off", url: s.url });
		expect(await currentServerInfo()).toBeUndefined();
	} finally {
		s.stop();
	}
	const dead = fakeServer();
	const url = dead.url;
	dead.stop();
	writeConfig({ mode: "on", url, timeoutMs: 300 });
	expect(await currentServerInfo()).toBeUndefined();
	expect(embeddingStatus()).toMatchObject({ state: "unreachable" });
});

// ---------------------------------------------------------------- lock files

test("lock: a stale lock is taken over by renaming, and a holder releases only its own token", () => {
	const file = path.join(agentDir, "x.lock");
	const first = tryLockFile(file, () => false)!;
	expect(first).toBeDefined();
	const [pid, token] = fs.readFileSync(file, "utf8").trim().split("\n");
	expect(Number(pid)).toBe(process.pid);
	expect(token).toMatch(/^[0-9a-f]{24}$/);
	expect(tryLockFile(file, () => false)).toBeUndefined(); // busy
	// The lock goes stale and another holder takes it over.
	const second = tryLockFile(file, () => true)!;
	expect(second).toBeDefined();
	expect(fs.readdirSync(agentDir).filter((f) => f.includes(".stale."))).toEqual([]);
	// The first holder wakes up late: its release and touch must not hurt the new holder.
	first.touch();
	first.release();
	expect(fs.existsSync(file)).toBe(true);
	expect(tryLockFile(file, () => false)).toBeUndefined();
	second.release();
	expect(fs.existsSync(file)).toBe(false);
});

test("lock: taking over puts back a lock that was replaced after it was judged stale", () => {
	const file = path.join(agentDir, "y.lock");
	fs.writeFileSync(file, "999999\nold-token\n");
	// While the taker decides, another process already took over and wrote a live lock.
	const got = tryLockFile(file, () => {
		fs.writeFileSync(file, `${process.pid}\nlive-token\n`);
		return true;
	});
	expect(got).toBeUndefined();
	expect(fs.readFileSync(file, "utf8")).toBe(`${process.pid}\nlive-token\n`);
	expect(fs.readdirSync(agentDir).filter((f) => f.includes(".stale."))).toEqual([]);
});

test("lock: withFileLockSync waits, takes over an old lock and removes only its own", () => {
	const file = path.join(agentDir, "z.lock");
	fs.writeFileSync(file, "999999\nold\n");
	const old = new Date(Date.now() - 60_000);
	fs.utimesSync(file, old, old);
	expect(withFileLockSync(file, () => fs.existsSync(file), { staleMs: 1000 })).toBe(true);
	expect(fs.existsSync(file)).toBe(false);
	fs.writeFileSync(file, `${process.pid}\nbusy\n`);
	expect(() => withFileLockSync(file, () => 1, { waitMs: 100 })).toThrow("다른 프로세스");
	expect(fs.readFileSync(file, "utf8")).toBe(`${process.pid}\nbusy\n`);
});
