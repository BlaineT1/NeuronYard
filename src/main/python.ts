// Paths to the project's Python, and a helper that runs the harness and splits
// its output into events ("@@NY {json}") and plain log lines.
import { app } from "electron";
import { spawn, ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import type { HarnessEvent } from "../shared/types";

export const projectRoot = (): string => app.getAppPath();
export const pythonDir = (): string => join(projectRoot(), "python");
export const venvDir = (): string => join(projectRoot(), ".venv");
export const venvPython = (): string =>
  process.platform === "win32" ? join(venvDir(), "Scripts", "python.exe") : join(venvDir(), "bin", "python");
export const hasVenv = (): boolean => existsSync(venvPython());

const EVENT = "@@NY ";

export interface PyProcess {
  proc: ChildProcessWithoutNullStreams;
  done: Promise<number | null>;
}

/** Run `python -m <module> ...args` from the python folder. */
export function runPython(module: string, args: string[], onEvent: (e: HarnessEvent) => void): PyProcess {
  const proc = spawn(venvPython(), ["-u", "-m", module, ...args], {
    cwd: pythonDir(),
    env: { ...process.env, PYTHONUNBUFFERED: "1", PYTHONIOENCODING: "utf-8" },
    windowsHide: true,
  });
  const handle = (buf: { rest: string }, chunk: Buffer) => {
    buf.rest += chunk.toString("utf8");
    const lines = buf.rest.split(/\r?\n/);
    buf.rest = lines.pop() ?? "";
    for (const line of lines) emitLine(line);
  };
  const emitLine = (line: string) => {
    if (line.startsWith(EVENT)) {
      try {
        onEvent(JSON.parse(line.slice(EVENT.length)) as HarnessEvent);
        return;
      } catch {
        /* fall through and show it as text */
      }
    }
    // tqdm-style progress bars redraw with \r; keep only the latest redraw.
    const shown = line.includes("\r") ? line.slice(line.lastIndexOf("\r") + 1) : line;
    if (shown.trim()) onEvent({ type: "log", line: shown });
  };
  const out = { rest: "" };
  const err = { rest: "" };
  proc.stdout.on("data", (c: Buffer) => handle(out, c));
  proc.stderr.on("data", (c: Buffer) => handle(err, c));
  const done = new Promise<number | null>((resolve) => {
    proc.on("error", (e) => {
      onEvent({ type: "log", line: `Could not start Python: ${e.message}` });
      resolve(-1);
    });
    proc.on("close", (code) => {
      for (const b of [out, err]) if (b.rest) emitLine(b.rest);
      resolve(code);
    });
  });
  return { proc, done };
}
