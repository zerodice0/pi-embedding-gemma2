/**
 * Cross-process lock files. This file is a verbatim copy in pi-embedding-gemma2, pi-autolearn and
 * pi-session-search: when you change it in one of them, copy it byte for byte to the others, so the
 * lock files they share keep one format (`<pid>\n<token>\n`). It imports only node builtins.
 */
import { randomBytes } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";

/** A held lock file. `release` removes it only while it still carries this holder's token. */
export interface LockFile {
	/** Mark progress, so the lock does not look stale. Does nothing once the lock was taken over. */
	touch(): void;
	release(): void;
}

/** What a lock file says about its holder. `pid` is undefined when the file is unreadable. */
export interface LockInfo {
	pid?: number;
	ageMs: number;
}

const sleepSync = (ms: number) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);

/**
 * Create `lockFile` exclusively and write the holder's pid and a random token into it. When it exists
 * and `isStale` judges it dead, it is taken over: renamed to a unique name (so only one taker wins),
 * checked to be the very file that was judged (otherwise it is put back), and removed. Returns
 * undefined while another holder keeps it. Only a holder whose token is still in the file can touch
 * or release it, so a holder whose lock was taken over never deletes the new holder's lock.
 */
export function tryLockFile(lockFile: string, isStale: (info: LockInfo) => boolean): LockFile | undefined {
	fs.mkdirSync(path.dirname(lockFile), { recursive: true });
	const content = `${process.pid}\n${randomBytes(12).toString("hex")}\n`;
	for (let attempt = 0; attempt < 3; attempt++) {
		try {
			const fd = fs.openSync(lockFile, "wx", 0o600);
			try {
				fs.writeSync(fd, content);
			} finally {
				fs.closeSync(fd);
			}
			const mine = () => {
				try {
					return fs.readFileSync(lockFile, "utf8") === content;
				} catch {
					return false;
				}
			};
			return {
				touch: () => {
					if (!mine()) return;
					try {
						const now = new Date();
						fs.utimesSync(lockFile, now, now);
					} catch {}
				},
				release: () => {
					if (mine()) fs.rmSync(lockFile, { force: true });
				},
			};
		} catch (e: any) {
			if (e?.code !== "EEXIST") throw e;
		}
		let seen: string;
		let ageMs: number;
		try {
			seen = fs.readFileSync(lockFile, "utf8");
			ageMs = Date.now() - fs.statSync(lockFile).mtimeMs;
		} catch {
			continue; // released meanwhile
		}
		const pid = Number.parseInt(seen, 10);
		if (!isStale({ pid: Number.isInteger(pid) ? pid : undefined, ageMs })) return undefined;
		const aside = `${lockFile}.stale.${process.pid}.${randomBytes(4).toString("hex")}`;
		try {
			fs.renameSync(lockFile, aside);
		} catch {
			continue; // someone else took it over first
		}
		let moved: string | undefined;
		try {
			moved = fs.readFileSync(aside, "utf8");
		} catch {}
		if (moved === seen) fs.rmSync(aside, { force: true });
		else {
			// A different (live) lock was in place by now: put it back unless yet another one exists.
			try {
				fs.linkSync(aside, lockFile);
			} catch {}
			fs.rmSync(aside, { force: true });
			return undefined;
		}
	}
	return undefined;
}

/**
 * Run `fn` while holding an exclusive lock file shared by every process. A lock older than `staleMs`
 * (its holder died) is taken over. Throws when the lock stays busy for `waitMs`.
 */
export function withFileLockSync<T>(lockFile: string, fn: () => T, opts: { waitMs?: number; staleMs?: number } = {}): T {
	const waitMs = opts.waitMs ?? 5000;
	const staleMs = opts.staleMs ?? 10_000;
	const deadline = Date.now() + waitMs;
	let lock: LockFile | undefined;
	for (;;) {
		lock = tryLockFile(lockFile, (i) => i.ageMs > staleMs);
		if (lock) break;
		if (Date.now() > deadline) throw new Error(`${lockFile}을(를) 다른 프로세스가 쓰고 있습니다`);
		sleepSync(25);
	}
	try {
		return fn();
	} finally {
		lock.release();
	}
}
