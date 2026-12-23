import { TEST_MIN_TIMEOUT_MS, type createEmbeddingClient } from "./client.ts";
import { loadEmbeddingConfig, normalizeServerUrl, updateEmbeddingConfig } from "./config.ts";

/** The part of the pi and omp UI the screens use. omp cuts the first line of a title to the dialog's width and wraps the rest. */
export interface EmbeddingUI {
	select(title: string, options: string[]): Promise<string | undefined>;
	input(title: string, placeholder?: string): Promise<string | undefined>;
	notify?(message: string, level?: "info" | "warning" | "error"): void;
}

const DAY_MS = 24 * 60 * 60 * 1000;
const BACK = "← 뒤로";
const EXAMPLE_URL = "http://server.example:18765";

export function createEmbeddingScreens(agentDir: () => string, client: ReturnType<typeof createEmbeddingClient>) {
	const { checkHealth, resetEmbeddingState, record, embeddingStatus, embeddingStatusLine } = client;
	const testTimeout = () => Math.max(loadEmbeddingConfig(agentDir).config.timeoutMs, TEST_MIN_TIMEOUT_MS);

	/**
	 * Ask for a server address, test it, and save it (mode on). When the test fails, offers to save it
	 * anyway or to leave the settings as they are (`onFail: "keep"`) or turn the feature off (`"off"`).
	 * Returns what happened; `"cancel"` leaves the settings untouched.
	 */
	async function askServerUrl(ui: EmbeddingUI, current: string, onFail: "keep" | "off"): Promise<"saved" | "off" | "cancel"> {
		let warn = "";
		for (;;) {
			const typed = await ui.input(`임베딩 서버 주소${warn} (예: ${EXAMPLE_URL})`, current || EXAMPLE_URL);
			if (typed === undefined) return "cancel";
			const url = normalizeServerUrl(typed);
			if (!url) {
				warn = ` — "${typed}"은(는) http(s) 주소가 아닙니다`;
				continue;
			}
			const r = await checkHealth(url, testTimeout());
			let result: "saved" | "off" = "saved";
			if (!r.ok) {
				const options = ["그래도 저장", onFail === "off" ? "사용 안 함으로 저장" : "저장하지 않음", "주소 다시 입력"];
				const pick = await ui.select(`${url}에 연결하지 못했습니다\n${r.error}`, options);
				if (pick === undefined) return "cancel";
				if (pick === options[2]) {
					warn = ` — ${r.error}`;
					current = typed;
					continue;
				}
				if (pick === options[1]) {
					if (onFail === "keep") return "cancel";
					result = "off";
				}
			}
			try {
				updateEmbeddingConfig(agentDir(), (c) => {
					c.url = url;
					c.mode = result === "off" ? "off" : "on";
					delete c.snoozeUntil;
				});
			} catch (e: any) {
				ui.notify?.(`임베딩 설정을 저장하지 못했습니다: ${e?.message ?? e}`, "error");
				return "cancel";
			}
			resetEmbeddingState(url);
			if (r.ok) record(url, "ok", { latencyMs: r.latencyMs });
			return result;
		}
	}

	/**
	 * Settings screen: mode, server address and live status, with actions to switch the mode, change the
	 * address (tested before it is saved) and test the connection. Returns `"back"` for the back item and
	 * `"cancel"` when the dialog is dismissed.
	 */
	async function embeddingSettings(ui: EmbeddingUI): Promise<"back" | "cancel"> {
		let note = "";
		for (;;) {
			const { config, invalid } = loadEmbeddingConfig(agentDir);
			const st = embeddingStatus();
			const toggle = config.mode === "on" ? "끄기" : "켜기";
			const options = [`임베딩 검색 ${toggle}`, "서버 주소 바꾸기 (연결 시험 포함)", "연결 시험", BACK];
			const head = invalid
				? `설정 파일을 쓸 수 없어 꺼진 것으로 다룹니다: ${invalid}`
				: `모드: ${config.mode === "on" ? "켜짐" : "꺼짐"} · 서버: ${config.url || "(없음)"} · 상태: ${embeddingStatusLine(st)}`;
			const pick = await ui.select(`임베딩 검색${note ? ` — ${note}` : ""}\n${head}`, options);
			note = "";
			if (pick === undefined) return "cancel";
			if (pick === BACK) return "back";
			try {
				if (pick === options[0]) {
					updateEmbeddingConfig(agentDir(), (c) => void (c.mode = c.mode === "on" ? "off" : "on"));
					note = `${config.mode === "on" ? "껐습니다" : "켰습니다"}`;
				} else if (pick === options[1]) {
					const r = await askServerUrl(ui, config.url, "keep");
					note = r === "saved" ? "주소를 저장했습니다" : r === "off" ? "사용 안 함으로 저장했습니다" : "바꾸지 않았습니다";
				} else if (pick === options[2]) {
					if (!config.url) note = "서버 주소가 없습니다";
					else {
						const r = await checkHealth(config.url, testTimeout());
						note = r.ok ? `연결됨: ${r.info?.model} ${r.info?.dim}차원 ${Math.round(r.latencyMs ?? 0)}ms` : `연결 실패: ${r.error}`;
					}
				}
			} catch (e: any) {
				note = `실패: ${e?.message ?? e}`;
			}
		}
	}

	/** Return the prompt task only if the settings allow it; callers need not wait for an answer. */
	function askEmbeddingChoice(ui: EmbeddingUI): Promise<void> | undefined {
		const { config, invalid } = loadEmbeddingConfig(agentDir);
		if (invalid || config.mode !== "on" || config.url || (config.snoozeUntil !== undefined && config.snoozeUntil > Date.now())) return;
		return (async () => {
			const options = ["서버 주소 입력", "사용 안 함", "이번 세션은 건너뛰기", "하루 동안 묻지 않기"];
			for (;;) {
				const pick = await ui.select(
					"의미 검색용 임베딩 서버를 쓰시겠습니까?\n서버가 있으면 검색이 단어 일치 대신 의미 유사도로 순위를 매깁니다. 서버가 없거나 답하지 않으면 단어 검색을 씁니다.",
					options,
				);
				// Dismissing or skipping the dialog does not write anything to disk.
				if (pick === undefined || pick === options[2]) return;
				if (pick === options[0]) {
					if ((await askServerUrl(ui, "", "off")) === "cancel") continue;
					return;
				}
				if (pick === options[1]) updateEmbeddingConfig(agentDir(), (c) => void (c.mode = "off"));
				else if (pick === options[3]) updateEmbeddingConfig(agentDir(), (c) => void (c.snoozeUntil = Date.now() + DAY_MS));
				return;
			}
		})().catch((e: any) => {
			try { ui.notify?.(`임베딩 설정을 저장하지 못했습니다: ${e?.message ?? e}`, "error"); } catch { /* The session may have ended. */ }
		});
	}

	return { embeddingSettings, askEmbeddingChoice };
}
