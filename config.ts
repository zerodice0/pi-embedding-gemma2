import { randomBytes } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { withFileLockSync } from "./lockfile.ts";

export const DEFAULT_TIMEOUT_MS = 2000;

export interface EmbeddingConfig {
	mode: "on" | "off";
	/** Server address such as `http://server.example:18765`; empty = not chosen yet. */
	url: string;
	timeoutMs: number;
	/** Do not ask for a server address before this time (ms since the epoch). */
	snoozeUntil?: number;
}

export interface LoadedEmbeddingConfig {
	config: EmbeddingConfig;
	/** Why the file could not be used. The config is then `off` and nothing is asked or sent. */
	invalid?: string;
}

type Raw = Record<string, unknown>;
const isObj = (v: unknown): v is Raw => typeof v === "object" && v !== null && !Array.isArray(v);
const defaults = (): EmbeddingConfig => ({ mode: "on", url: "", timeoutMs: DEFAULT_TIMEOUT_MS });

export function embeddingConfigPath(agentDir: string): string {
	return path.join(agentDir, "embedding.json");
}

/** `http(s)://host[:port]` from what a user typed (a missing scheme means http), or undefined. */
export function normalizeServerUrl(input: string): string | undefined {
	const s = input.trim();
	if (!s) return undefined;
	try {
		const u = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(s) ? s : `http://${s}`);
		if ((u.protocol !== "http:" && u.protocol !== "https:") || !u.hostname) return undefined;
		return `${u.protocol}//${u.host}`;
	} catch {
		return undefined;
	}
}

function parseEmbeddingConfig(raw: Raw): LoadedEmbeddingConfig {
	const config = defaults();
	const bad = (reason: string): LoadedEmbeddingConfig => ({ config: { ...defaults(), mode: "off" }, invalid: reason });
	if (raw.mode !== undefined) {
		if (raw.mode !== "on" && raw.mode !== "off") return bad(`mode는 "on" 또는 "off"여야 합니다`);
		config.mode = raw.mode;
	}
	if (raw.url !== undefined) {
		if (typeof raw.url !== "string") return bad("url은 문자열이어야 합니다");
		if (raw.url.trim()) {
			const url = normalizeServerUrl(raw.url);
			if (!url) return bad(`url "${raw.url}"은(는) http(s) 주소가 아닙니다`);
			config.url = url;
		}
	}
	if (raw.timeoutMs !== undefined) {
		if (typeof raw.timeoutMs !== "number" || !Number.isFinite(raw.timeoutMs) || raw.timeoutMs < 100 || raw.timeoutMs > 120_000)
			return bad("timeoutMs는 100~120000 사이의 숫자여야 합니다");
		config.timeoutMs = Math.round(raw.timeoutMs);
	}
	if (raw.snoozeUntil !== undefined) {
		if (typeof raw.snoozeUntil !== "number" || !Number.isFinite(raw.snoozeUntil)) return bad("snoozeUntil은 숫자여야 합니다");
		config.snoozeUntil = raw.snoozeUntil;
	}
	return { config };
}

function readRaw(file: string): { raw: Raw; invalid?: string } {
	let text: string;
	try {
		text = fs.readFileSync(file, "utf8");
	} catch (e: any) {
		if (e?.code === "ENOENT") return { raw: {} };
		return { raw: {}, invalid: `${file}을(를) 읽을 수 없음: ${e?.message ?? e}` };
	}
	try {
		const raw = JSON.parse(text);
		if (!isObj(raw)) return { raw: {}, invalid: `${file}은(는) JSON 객체가 아닙니다` };
		return { raw };
	} catch (e: any) {
		return { raw: {}, invalid: `${file}이(가) 올바른 JSON이 아닙니다: ${e?.message ?? e}` };
	}
}

/** The settings. A missing file gives the defaults; an unusable one gives `off` and the reason. Never throws. */
export function loadEmbeddingConfig(agentDir: string | (() => string)): LoadedEmbeddingConfig {
	try {
		const { raw, invalid } = readRaw(embeddingConfigPath(typeof agentDir === "function" ? agentDir() : agentDir));
		if (invalid) return { config: { ...defaults(), mode: "off" }, invalid };
		return parseEmbeddingConfig(raw);
	} catch (e: any) {
		// The injected directory callback can throw an arbitrary value.
		let invalid: string;
		try { invalid = String(e?.message ?? e); } catch { invalid = "설정 파일 경로를 찾을 수 없음"; }
		return { config: { ...defaults(), mode: "off" }, invalid };
	}
}

/** Update settings under the same lock used by the previous clients. */
export function updateEmbeddingConfig(agentDir: string, mutate: (config: EmbeddingConfig) => void): EmbeddingConfig {
	const file = embeddingConfigPath(agentDir);
	return withFileLockSync(`${file}.lock`, () => {
		const { raw, invalid } = readRaw(file);
		if (invalid) throw new Error(`${invalid}. 파일을 고치거나 지운 뒤 다시 시도하세요.`);
		const loaded = parseEmbeddingConfig(raw);
		if (loaded.invalid) throw new Error(`${file}: ${loaded.invalid}. 파일을 고친 뒤 다시 시도하세요.`);
		const next = { ...loaded.config };
		mutate(next);
		const out: Raw = { ...raw, mode: next.mode, url: next.url, timeoutMs: next.timeoutMs };
		if (next.snoozeUntil === undefined) delete out.snoozeUntil;
		else out.snoozeUntil = next.snoozeUntil;
		fs.mkdirSync(path.dirname(file), { recursive: true });
		const tmp = `${file}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
		const fd = fs.openSync(tmp, "wx", 0o600);
		try {
			try {
				fs.writeFileSync(fd, `${JSON.stringify(out, null, 2)}\n`);
			} finally {
				fs.closeSync(fd);
			}
			fs.renameSync(tmp, file);
		} catch (e) {
			fs.rmSync(tmp, { force: true });
			throw e;
		}
		return next;
	});
}
