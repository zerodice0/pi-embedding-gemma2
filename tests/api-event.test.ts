import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import { EventEmitter } from "node:events";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { createEmbeddingApi } from "../api.ts";
import extension from "../index.ts";
import { connectEmbedding, EMBEDDING_CONNECT } from "../link/embedding-link.ts";
import type { EmbeddingUI } from "../screens.ts";
import { fakeServer } from "./fake-embed-server.ts";

const saved = { dir: process.env.PI_CODING_AGENT_DIR, child: process.env.PI_SUBAGENT_CHILD };
// Start each test with a fresh process latch, but retain it across extension loads within a test.
const prompted = Symbol.for("pi-embedding-gemma2.prompted");
const lifetime = process as typeof process & { [prompted]?: true };
let savedPrompted: true | undefined;
let dir: string;
let config: string;
beforeEach(() => {
	dir = mkdtempSync(join(tmpdir(), "embedding-api-"));
	config = join(dir, "embedding.json");
	process.env.PI_CODING_AGENT_DIR = dir;
	delete process.env.PI_SUBAGENT_CHILD;
	savedPrompted = lifetime[prompted];
	delete lifetime[prompted];
});
afterEach(() => {
	if (saved.dir === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = saved.dir;
	if (saved.child === undefined) delete process.env.PI_SUBAGENT_CHILD;
	else process.env.PI_SUBAGENT_CHILD = saved.child;
	if (savedPrompted === undefined) delete lifetime[prompted];
	else lifetime[prompted] = savedPrompted;
	rmSync(dir, { recursive: true, force: true });
});

function fakePi() {
	const bus = new EventEmitter();
	const events = {
		emit(channel: string, data: unknown) { bus.emit(channel, data); },
		on(channel: string, handler: (data: unknown) => unknown) {
			// Pi's loader invokes the handler inside this wrapper. It is not deferred to a microtask.
			const wrapped = async (data: unknown) => { await handler(data); };
			bus.on(channel, wrapped);
			return () => bus.off(channel, wrapped);
		},
	};
	const lifecycle = new Map<string, (event: unknown, ctx: { hasUI: boolean; ui: EmbeddingUI }) => unknown>();
	type Command = Parameters<ExtensionAPI["registerCommand"]>[1];
	const commands = new Map<string, Command>();
	extension({
		events,
		on: (name: string, handler: never) => lifecycle.set(name, handler),
		registerCommand: (name: string, command: Command) => commands.set(name, command),
	} as unknown as ExtensionAPI);
	return {
		events, commands,
		sessionStart(ui: EmbeddingUI, hasUI = true) { lifecycle.get("session_start")?.({}, { hasUI, ui }); },
		sessionShutdown(ui: EmbeddingUI) { lifecycle.get("session_shutdown")?.({}, { hasUI: true, ui }); },
	};
}

function recordUI() {
	const asked: { title: string; options: string[] }[] = [];
	const ui: EmbeddingUI = {
		select: async (title, options) => { asked.push({ title, options }); return undefined; },
		input: async () => undefined,
	};
	return { ui, asked };
}

test("connect: a pi-style async wrapper still delivers the API synchronously", () => {
	const pi = fakePi();
	const api = connectEmbedding(pi);
	expect(api).toMatchObject({ version: 1, provider: JSON.parse(readFileSync(join(import.meta.dir, "..", "package.json"), "utf8")).version, dim: 768, maxBatch: 64 });
	let called = false;
	pi.events.emit(EMBEDDING_CONNECT, { want: 2, reply: () => { called = true; } });
	expect(called).toBe(false);
});

test("connect: no provider or a throwing emit returns undefined", () => {
	expect(connectEmbedding({ events: new EventEmitter() })).toBeUndefined();
	expect(connectEmbedding({ events: { emit() { throw new Error("inactive"); } } })).toBeUndefined();
});

test("child: the API embeds but the extension does not ask or register a command", async () => {
	process.env.PI_SUBAGENT_CHILD = "1";
	const pi = fakePi();
	const { ui, asked } = recordUI();
	pi.sessionStart(ui);
	expect(pi.commands.has("embedding")).toBe(false);
	const api = connectEmbedding(pi)!;
	expect(api.version).toBe(1);
	expect(await api.embedQueries(["car"])).toBeUndefined();
	expect(asked).toHaveLength(0);
	const server = fakeServer();
	try {
		writeFileSync(config, JSON.stringify({ url: server.url }));
		expect((await api.embedQueries(["car"]))?.vectors[0]).toHaveLength(768);
	} finally {
		server.stop();
	}
});

test("first query does not prompt when there is no active UI or settings disallow it", async () => {
	const { ui, asked } = recordUI();
	const pi = fakePi();
	pi.sessionStart(ui, false);
	expect(await connectEmbedding(pi)!.embedQueries(["car"])).toBeUndefined();
	const shutDown = fakePi();
	shutDown.sessionStart(ui);
	shutDown.sessionShutdown(ui);
	expect(await connectEmbedding(shutDown)!.embedQueries(["car"])).toBeUndefined();
	const server = fakeServer();
	try {
		for (const raw of ["{broken", '{"mode":"off"}', `{"snoozeUntil":${Date.now() + 60_000}}`, JSON.stringify({ url: server.url })]) {
			const configured = fakePi();
			writeFileSync(config, raw);
			configured.sessionStart(ui);
			await connectEmbedding(configured)!.embedQueries(["car"]);
		}
	} finally {
		server.stop();
	}
	expect(asked).toHaveLength(0);
});

test("first query starts the question without waiting; a saved address works on the next search", async () => {
	const pi = fakePi();
	const server = fakeServer();
	let answer!: (value: string) => void;
	const selection = new Promise<string>((resolve) => { answer = resolve; });
	const asked: string[][] = [];
	const ui: EmbeddingUI = {
		select(_title, options) { asked.push(options); return selection; },
		input: async () => server.url,
	};
	try {
		pi.sessionStart(ui);
		const api = connectEmbedding(pi)!;
		await api.embedDocuments([{ title: "Car", text: "Vehicle" }]);
		await api.probe();
		// Looking up the server's model to key a cache is not a search: it never asks.
		expect(await api.serverInfo!()).toBeUndefined();
		expect(asked).toHaveLength(0);
		// This must finish without the selection promise being resolved.
		expect(await api.embedQueries(["car"])).toBeUndefined();
		expect(await api.embedQueries(["car"])).toBeUndefined();
		expect(asked).toEqual([["서버 주소 입력", "사용 안 함", "이번 세션은 건너뛰기", "하루 동안 묻지 않기"]]);
		answer("서버 주소 입력");
		for (let i = 0; i < 100 && !existsSync(config); i++) await Bun.sleep(10);
		expect(JSON.parse(readFileSync(config, "utf8"))).toMatchObject({ mode: "on", url: server.url });
		expect((await api.embedQueries(["car"]))?.info.model).toBe("test/embed-1");
		pi.sessionShutdown(ui);
		rmSync(config);
		const reloaded = fakePi();
		reloaded.sessionStart(ui);
		expect(await connectEmbedding(reloaded)!.embedQueries(["car"])).toBeUndefined();
		expect(asked).toHaveLength(1);
	} finally {
		answer("이번 세션은 건너뛰기");
		server.stop();
	}
});

test("standalone API takes its own agent directory, and embeds with independent info copies", async () => {
	const server = fakeServer();
	try {
		process.env.PI_CODING_AGENT_DIR = join(dir, "not-used");
		writeFileSync(config, JSON.stringify({ url: server.url }));
		const api = createEmbeddingApi({ agentDir: dir });
		expect(api.settings()).toEqual({ mode: "on", url: server.url, timeoutMs: 2000 });
		expect((await api.probe()).state).toBe("ok");
		const result = (await api.embedQueries(["car"]))!;
		expect(result.vectors[0]).toHaveLength(768);
		expect(result.info).toMatchObject({ model: "test/embed-1", dim: 768, docFormat: "title: {title} | text: {text}", queryPrompt: "SearchQuery" });
		result.info.docFormat = "wrong";
		const next = (await api.embedDocuments([{ title: "A", text: "car" }]))!;
		expect(next.info.docFormat).toBe("title: {title} | text: {text}");
		expect(api.status().info?.docFormat).toBe(next.info.docFormat);
		const separate = createEmbeddingApi({ agentDir: () => dir, provider: "test" });
		expect(separate.status().state).toBe("unchecked");
		expect(separate.provider).toBe("test");
	} finally {
		server.stop();
	}
});

test("standalone API treats an unavailable directory callback as invalid without throwing", async () => {
	const api = createEmbeddingApi({ agentDir() { throw new Error("directory unavailable"); } });
	expect(api.settings()).toEqual({ mode: "off", url: "", timeoutMs: 2000, invalid: "directory unavailable" });
	expect(api.status().state).toBe("invalid");
	expect(await api.probe()).toMatchObject({ state: "invalid" });
	expect(await api.embedQueries(["car"])).toBeUndefined();
	expect(await api.embedDocuments([{ title: "A", text: "car" }])).toBeUndefined();
});

test("headless command prints status and gives direct edit instructions for setup", async () => {
	const pi = fakePi();
	const { ui, asked } = recordUI();
	const handler = pi.commands.get("embedding")!.handler;
	const ctx = { hasUI: false, ui } as Parameters<typeof handler>[1];
	const log = spyOn(console, "log").mockImplementation(() => {});
	try {
		await handler("", ctx);
		await handler("status", ctx);
		await handler("setup", ctx);
		expect(log.mock.calls[0]).toEqual(log.mock.calls[1]);
		expect(log.mock.calls[0][0]).toContain("server/install.sh");
		expect(log.mock.calls[2][0]).toContain(`Edit ${config}`);
		expect(asked).toHaveLength(0);
	} finally {
		log.mockRestore();
	}
});
