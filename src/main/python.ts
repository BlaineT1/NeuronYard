// Paths to the project's Python, and a helper that runs the harness and splits
// its output into events ("@@NY {json}") and plain log lines.
import { app } from "electron";
import { execFile, spawn, ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { StringDecoder } from "node:string_decoder";
import type { HarnessEvent } from "../shared/types";

export const projectRoot = (): string => app.getAppPath();
export const pythonDir = (): string => join(projectRoot(), "python");
export const venvDir = (): string => join(projectRoot(), ".venv");
export const venvPython = (): string =>
  process.platform === "win32" ? join(venvDir(), "Scripts", "python.exe") : join(venvDir(), "bin", "python");
export const hasVenv = (): boolean => existsSync(venvPython());

const EVENT = "@@NY ";
/** How often a progress bar that redraws in place (\r, no newline) is shown. */
const PROGRESS_EVERY_MS = 1500;

/**
 * The environment for every Python child process. The Claude API key (and any
 * other ANTHROPIC_* setting) is only for code generation in this process, so
 * it is never handed to Python, where generated code and packages could read it.
 */
export function childEnv(extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {};
  for (const [k, v] of Object.entries(process.env)) if (!/^(ANTHROPIC_|CLAUDE_)/i.test(k)) env[k] = v;
  return { ...env, ...extra };
}

/** Kill a process and everything it started (DataLoader workers, pip, ...). */
export function killTree(proc: { pid?: number; kill: (s?: NodeJS.Signals) => boolean; exitCode: number | null }) {
  if (proc.exitCode !== null || !proc.pid) return;
  if (process.platform === "win32") {
    execFile("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { windowsHide: true }, () => {});
  } else {
    proc.kill("SIGKILL");
  }
}

/**
 * Split a child's output stream into whole lines, decoding UTF-8 safely across
 * chunk boundaries. Text that redraws in place with \r (download bars) is passed
 * on every PROGRESS_EVERY_MS so it doesn't look frozen.
 */
export function lineSplitter(onLine: (line: string, partial: boolean) => void) {
  const decoder = new StringDecoder("utf8");
  let rest = "";
  let lastProgress = 0;
  return {
    write(chunk: Buffer) {
      rest += decoder.write(chunk);
      const lines = rest.split(/\r?\n/);
      rest = lines.pop() ?? "";
      for (const line of lines) onLine(line, false);
      // A lone trailing \r is usually the first half of a \r\n split across chunks, not a redraw.
      const body = rest.endsWith("\r") ? rest.slice(0, -1) : rest;
      if (body.includes("\r") && Date.now() - lastProgress > PROGRESS_EVERY_MS) {
        lastProgress = Date.now();
        onLine(body, true);
      }
    },
    end() {
      rest += decoder.end();
      if (rest) onLine(rest, false);
      rest = "";
    },
  };
}

export interface PyProcess {
  proc: ChildProcessWithoutNullStreams;
  done: Promise<number | null>;
}

/** Run `python -m <module> ...args` from the python folder. */
export function runPython(module: string, args: string[], onEvent: (e: HarnessEvent) => void): PyProcess {
  const proc = spawn(venvPython(), ["-u", "-m", module, ...args], {
    cwd: pythonDir(),
    env: childEnv({ PYTHONUNBUFFERED: "1", PYTHONIOENCODING: "utf-8", PYTHONUTF8: "1" }),
    windowsHide: true,
  });
  // Writing "stop" after Python has exited would otherwise throw EPIPE in this process.
  proc.stdin.on("error", () => {});

  const emitLine = (raw: string, partial = false) => {
    // An event can follow text that a print(..., end="") left on the same line. Events are only
    // read from whole lines; a progress snapshot of an unfinished line is shown as text.
    const at = partial ? -1 : raw.indexOf(EVENT);
    if (at >= 0) {
      try {
        const event = JSON.parse(raw.slice(at + EVENT.length)) as HarnessEvent;
        if (at > 0) emitLine(raw.slice(0, at));
        onEvent(event);
        return;
      } catch {
        /* fall through and show it as text */
      }
    }
    // tqdm-style progress bars redraw with \r; keep only the latest redraw.
    const shown = raw.includes("\r") ? raw.slice(raw.lastIndexOf("\r") + 1) || raw.split("\r").filter((s) => s.trim()).pop() || "" : raw;
    if (partial && shown.includes(EVENT)) return; // an event still arriving; it is read once the line is whole
    if (shown.trim()) onEvent({ type: "log", line: shown });
  };
  const out = lineSplitter((l, partial) => emitLine(l, partial));
  const err = lineSplitter((l, partial) => emitLine(l, partial));
  proc.stdout.on("data", (c: Buffer) => out.write(c));
  proc.stderr.on("data", (c: Buffer) => err.write(c));
  const done = new Promise<number | null>((resolve) => {
    proc.on("error", (e) => {
      onEvent({ type: "log", line: `Could not start Python: ${e.message}` });
      resolve(-1);
    });
    proc.on("close", (code) => {
      out.end();
      err.end();
      resolve(code);
    });
  });
  return { proc, done };
}
