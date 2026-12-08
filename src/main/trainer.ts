// Runs training jobs (one at a time: they share the GPU) and keeps every
// event of the current run so the dashboard can rebuild itself if reopened.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import type { HarnessEvent, RunState, VersionMetrics } from "../shared/types";
import { runPython, PyProcess } from "./python";
import { writeJson } from "./registry";

type Listener = (runId: string, e: HarnessEvent) => void;

interface Run extends RunState {
  py: PyProcess;
  dir: string;
}

let current: Run | null = null;
const listeners = new Set<Listener>();
const MAX_EVENTS = 20000;

export function onRunEvent(l: Listener) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function currentRun(): RunState | null {
  if (!current) return null;
  const { py: _py, dir: _dir, ...state } = current;
  return state;
}

export function isBusy() {
  return !!current?.running;
}

function push(run: Run, e: HarnessEvent) {
  // Step events arrive several times a second; old ones only matter for the chart,
  // which the dashboard rebuilds from the kept ones.
  run.events.push(e);
  if (run.events.length > MAX_EVENTS) {
    const keep = run.events.filter((x, i) => x.type !== "step" || i % 2 === 0);
    run.events.splice(0, run.events.length, ...keep);
  }
  for (const l of listeners) l(run.runId, e);
}

export interface StartOptions {
  aiId: string;
  dir: string;
  version: number;
  smoke?: boolean;
  resume?: boolean;
}

/** Start a run. Resolves with the exit code when it finishes. */
export function startRun(opts: StartOptions): { runId: string; finished: Promise<{ code: number | null; events: HarnessEvent[] }> } {
  if (isBusy()) throw new Error("Another training job is already running. Stop it first.");
  const args = ["--ai", opts.dir];
  if (opts.smoke) args.push("--smoke");
  else args.push("--version", String(opts.version));
  if (opts.resume) args.push("--resume");

  const runId = randomUUID();
  const run = {
    runId,
    aiId: opts.aiId,
    version: opts.version,
    smoke: !!opts.smoke,
    running: true,
    events: [],
    dir: opts.dir,
  } as unknown as Run;
  current = run;
  run.py = runPython("neuronyard.runner", args, (e) => push(run, e));
  const finished = run.py.done.then((code) => {
    run.running = false;
    push(run, { type: "exit", code });
    if (code !== 0 && !opts.smoke) markFailed(opts.dir, opts.version, run.events);
    return { code, events: run.events };
  });
  return { runId, finished };
}

export function stopRun() {
  if (current?.running) current.py.proc.stdin.write("stop\n");
}

/** If the harness crashed mid-run, record that in the version's metrics.json. */
function markFailed(dir: string, version: number, events: HarnessEvent[]) {
  const path = join(dir, "versions", `v${version}`, "metrics.json");
  if (!existsSync(path)) return;
  try {
    const m = JSON.parse(readFileSync(path, "utf8")) as VersionMetrics;
    if (m.status !== "training") return;
    const err = [...events].reverse().find((e) => e.type === "error");
    m.status = "failed";
    m.error = err && err.type === "error" ? err.message : "Training stopped unexpectedly.";
    writeJson(path, m);
  } catch {
    /* leave it */
  }
}

/** Text of the last error and the log lines before it, for Claude to fix. */
export function failureReport(events: HarnessEvent[]): string {
  const err = [...events].reverse().find((e) => e.type === "error");
  const logs = events.filter((e) => e.type === "log").slice(-40).map((e) => (e as { line: string }).line);
  if (err && err.type === "error") return `${err.message}\n\n${err.traceback}`;
  return logs.join("\n") || "The smoke test exited without reporting success.";
}
