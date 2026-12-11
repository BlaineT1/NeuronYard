// Runs training jobs (one at a time: they share the GPU) and keeps every
// event of the current run so the dashboard can rebuild itself if reopened.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import type { HarnessEvent, RunState, VersionMetrics } from "../shared/types";
import { killTree, runPython, PyProcess } from "./python";
import { writeJson } from "./registry";

type Listener = (runId: string, e: HarnessEvent) => void;

interface Run extends RunState {
  py: PyProcess;
  dir: string;
  killTimer?: NodeJS.Timeout;
}

let current: Run | null = null;
const listeners = new Set<Listener>();
const MAX_EVENTS = 20000;
const MAX_LOGS = 4000;
/** After Stop, how long the harness gets to save before it is killed. */
const STOP_GRACE_MS = 3 * 60_000;
/** A smoke test that runs longer than this is killed (it includes model downloads). */
const SMOKE_TIMEOUT_MS = 30 * 60_000;

export function onRunEvent(l: Listener) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function currentRun(): RunState | null {
  if (!current) return null;
  const { py: _py, dir: _dir, killTimer: _t, ...state } = current;
  return state;
}

export function isBusy() {
  return !!current?.running;
}

/** The AI folder and version being trained right now, if any. */
export function activeRun(): { dir: string; version: number; smoke: boolean } | null {
  return current?.running ? { dir: current.dir, version: current.version, smoke: current.smoke } : null;
}

function push(run: Run, e: HarnessEvent) {
  run.events.push(e);
  if (run.events.length > MAX_EVENTS) {
    // Step events arrive several times a second; old ones only matter for the chart,
    // which the dashboard rebuilds from the kept ones. Old log lines are dropped too.
    let logs = run.events.reduce((n, x) => n + (x.type === "log" ? 1 : 0), 0);
    let stepIndex = 0;
    const keep = run.events.filter((x) => {
      if (x.type === "step") return stepIndex++ % 2 === 0;
      if (x.type === "log" && logs > MAX_LOGS) {
        logs--;
        return false;
      }
      return true;
    });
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
    stopping: false,
    events: [],
    dir: opts.dir,
  } as unknown as Run;
  current = run;
  run.py = runPython("neuronyard.runner", args, (e) => push(run, e));
  if (opts.smoke) {
    run.killTimer = setTimeout(() => {
      push(run, { type: "log", line: `The smoke test ran for over ${SMOKE_TIMEOUT_MS / 60_000} minutes, so it was stopped.` });
      killTree(run.py.proc);
    }, SMOKE_TIMEOUT_MS);
  }
  const finished = run.py.done.then((code) => {
    if (run.killTimer) clearTimeout(run.killTimer);
    run.running = false;
    push(run, { type: "exit", code, stopped: !!run.stopping });
    if (!opts.smoke) markUnfinished(opts.dir, opts.version, run.events, run.stopping ? "Stopped before it could save." : undefined);
    return { code, events: run.events };
  });
  return { runId, finished };
}

/**
 * Ask the run to stop and save. Calling it again while it is still stopping
 * (or waiting STOP_GRACE_MS) kills it outright.
 */
export function stopRun(): { stopping: boolean; forced: boolean } {
  const run = current;
  if (!run?.running) return { stopping: false, forced: false };
  if (run.stopping) {
    push(run, { type: "log", line: "Force-stopping the training process." });
    killTree(run.py.proc);
    return { stopping: true, forced: true };
  }
  run.stopping = true;
  run.stoppingSince = Date.now();
  run.py.proc.stdin.write("stop\n");
  push(run, { type: "phase", phase: "stopping" });
  if (run.killTimer) clearTimeout(run.killTimer);
  run.killTimer = setTimeout(() => {
    if (!run.running) return;
    push(run, { type: "log", line: "The harness didn't stop in time, so it was killed." });
    killTree(run.py.proc);
  }, STOP_GRACE_MS);
  return { stopping: true, forced: false };
}

/** Stop the current run and wait (up to `ms`) for it to save and exit; then kill it. */
export async function stopAndWait(ms: number): Promise<void> {
  const run = current;
  if (!run?.running) return;
  if (!run.stopping) stopRun();
  const timeout = new Promise<"timeout">((r) => setTimeout(() => r("timeout"), ms));
  if ((await Promise.race([run.py.done, timeout])) === "timeout") {
    killTree(run.py.proc);
    await Promise.race([run.py.done, new Promise((r) => setTimeout(r, 3000))]);
  }
}

/**
 * If the harness exited without finishing the version, record that in its
 * metrics.json: "stopped" when a checkpoint lets it resume, otherwise "failed".
 */
export function markUnfinished(dir: string, version: number, events: HarnessEvent[], fallback?: string) {
  const vdir = join(dir, "versions", `v${version}`);
  const path = join(vdir, "metrics.json");
  if (!existsSync(path)) return;
  try {
    const m = JSON.parse(readFileSync(path, "utf8")) as VersionMetrics;
    if (m.status !== "training") return;
    const err = [...events].reverse().find((e) => e.type === "error");
    m.status = existsSync(join(vdir, "trainer_state.pt")) ? "stopped" : "failed";
    m.error = err && err.type === "error" ? err.message : fallback ?? "Training stopped unexpectedly.";
    m.finished_at ??= new Date().toISOString();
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
