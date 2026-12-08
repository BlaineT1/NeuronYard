// One place that listens to the main process, so training and code-generation
// state survives moving between screens.
import { useSyncExternalStore } from "react";
import type { CodegenEvent, Device, Direction, GpuStats, HarnessEvent, RunState, Sample } from "../../shared/types";

const C = { dim: "\x1b[90m", cyan: "\x1b[36m", green: "\x1b[32m", red: "\x1b[31m", yellow: "\x1b[33m", bold: "\x1b[1m", reset: "\x1b[0m" };
const crlf = (s: string) => s.replace(/\r?\n/g, "\r\n");

// ---------------------------------------------------------------- run view

export interface RunView {
  runId: string;
  aiId: string;
  version: number;
  smoke: boolean;
  running: boolean;
  phase: string;
  devices: Device[];
  device: string | null;
  torch: string | null;
  cuda: string | null;
  params: number | null;
  trainable: number | null;
  data: Record<string, unknown>;
  totalSteps: number | null;
  startStep: number;
  step: Extract<HarnessEvent, { type: "step" }> | null;
  loss: [number, number][];
  evals: [number, Record<string, number>][];
  directions: Record<string, Direction>;
  headline: string | null;
  samples: Sample[];
  done: Extract<HarnessEvent, { type: "done" }> | null;
  error: string | null;
  exitCode: number | null | undefined;
  chunks: string[]; // terminal output
}

function emptyRun(r: Pick<RunState, "runId" | "aiId" | "version" | "smoke" | "running">): RunView {
  return {
    ...r, phase: "starting", devices: [], device: null, torch: null, cuda: null, params: null, trainable: null, data: {},
    totalSteps: null, startStep: 0, step: null, loss: [], evals: [], directions: {}, headline: null, samples: [],
    done: null, error: null, exitCode: undefined, chunks: [],
  };
}

/** Fold one harness event into the view. Arrays are appended in place; the caller replaces the outer object. */
export function applyEvent(v: RunView, e: HarnessEvent): RunView {
  const out = { ...v };
  switch (e.type) {
    case "hello":
      Object.assign(out, { devices: e.devices, device: e.device, torch: e.torch, cuda: e.cuda });
      break;
    case "phase":
      out.phase = e.phase;
      // Training and evaluation alternate all run long; their own log lines already say so.
      if (e.phase !== "evaluating" && !(e.phase === "training" && out.evals.length)) out.chunks.push(`${C.cyan}── ${e.phase} ──${C.reset}\r\n`);
      break;
    case "info":
      Object.assign(out, { params: e.params, trainable: e.trainable_params, data: e.data });
      break;
    case "plan":
      out.totalSteps = e.total_steps;
      out.startStep = e.start_step;
      break;
    case "step":
      out.step = e;
      out.totalSteps = e.total;
      out.loss.push([e.step, e.loss]);
      break;
    case "eval":
      out.evals.push([e.step, e.metrics]);
      out.directions = e.directions;
      out.headline = e.headline;
      break;
    case "samples":
      out.samples = e.samples;
      break;
    case "done":
      out.done = e;
      out.phase = e.status === "stopped" ? "stopped" : "done";
      out.chunks.push(`${C.green}${C.bold}✔ ${e.status}${C.reset}\r\n`);
      break;
    case "error":
      out.error = e.message;
      out.phase = "failed";
      out.chunks.push(`${C.red}${C.bold}✖ ${e.message}${C.reset}\r\n`);
      break;
    case "log":
      out.chunks.push(colorLog(e.line) + "\r\n");
      break;
    case "exit":
      out.running = false;
      out.exitCode = e.code;
      if (e.code !== 0 && !out.error) {
        out.error = `Python exited with code ${e.code}.`;
        out.phase = "failed";
      }
      break;
  }
  return out;
}

function colorLog(line: string): string {
  if (/^eval @/.test(line)) return C.yellow + line + C.reset;
  if (/^step \d+/.test(line)) return C.dim + line + C.reset;
  if (/Traceback|Error|error:/.test(line)) return C.red + line + C.reset;
  return line;
}

// ---------------------------------------------------------------- codegen view

export interface CodegenView {
  aiId: string;
  running: boolean;
  status: string;
  chunks: string[];
  result: { code: string; notes: string; attempts: number } | null;
  error: string | null;
}

function applyCodegen(v: CodegenView | undefined, aiId: string, e: CodegenEvent): CodegenView {
  const out: CodegenView = v ? { ...v } : { aiId, running: true, status: "", chunks: [], result: null, error: null };
  switch (e.type) {
    case "status":
      if (!out.running) Object.assign(out, { running: true, result: null, error: null });
      out.status = e.text;
      out.chunks.push(`\r\n${C.cyan}${C.bold}▸ ${e.text}${C.reset}\r\n`);
      break;
    case "text":
      out.chunks.push(crlf(e.delta));
      break;
    case "thinking":
      out.chunks.push(C.dim + crlf(e.delta) + C.reset);
      break;
    case "smoke": {
      const ev = e.event;
      if (ev.type === "log") out.chunks.push(`${C.dim}  ${ev.line}${C.reset}\r\n`);
      else if (ev.type === "phase") out.chunks.push(`${C.dim}  · ${ev.phase}${C.reset}\r\n`);
      else if (ev.type === "error") out.chunks.push(`${C.red}  ✖ ${ev.message}${C.reset}\r\n`);
      break;
    }
    case "done":
      Object.assign(out, { running: false, result: e, status: "Code ready" });
      out.chunks.push(`\r\n${C.green}${C.bold}✔ ai.py passed its smoke test (attempt ${e.attempts}).${C.reset}\r\n`);
      break;
    case "failed":
      Object.assign(out, { running: false, error: e.error, status: "Failed" });
      out.chunks.push(`\r\n${C.red}${C.bold}✖ ${crlf(e.error)}${C.reset}\r\n`);
      break;
  }
  return out;
}

// ---------------------------------------------------------------- store

interface State {
  run: RunView | null;
  codegen: Record<string, CodegenView>;
  gpu: GpuStats | null;
  gpuHist: number[]; // recent use % of the first GPU, oldest first
  aisVersion: number; // bumped when the AI list may have changed
}

const early = new Map<string, HarnessEvent[]>();
let state: State = { run: null, codegen: {}, gpu: null, gpuHist: [], aisVersion: 0 };
const subs = new Set<() => void>();
const set = (patch: Partial<State>) => {
  state = { ...state, ...patch };
  subs.forEach((f) => f());
};

export const store = {
  subscribe(f: () => void) {
    subs.add(f);
    return () => subs.delete(f);
  },
  get: () => state,
  refreshAIs: () => set({ aisVersion: state.aisVersion + 1 }),
  /** Start showing a new run before its first event arrives. */
  beginRun(r: { runId: string; aiId: string; version: number }) {
    let v = emptyRun({ ...r, smoke: false, running: true });
    for (const e of early.get(r.runId) ?? []) v = applyEvent(v, e);
    early.clear();
    set({ run: v });
  },
  resetCodegen(aiId: string) {
    set({ codegen: { ...state.codegen, [aiId]: { aiId, running: true, status: "Starting…", chunks: [], result: null, error: null } } });
  },
};

export function useStore<T>(pick: (s: State) => T): T {
  return useSyncExternalStore(store.subscribe, () => pick(state));
}

let started = false;
export async function startStore() {
  if (started) return;
  started = true;
  window.ny.onGpuStats((gpu) => set({ gpu, gpuHist: gpu.gpus.length ? [...state.gpuHist, gpu.gpus[0].util].slice(-90) : state.gpuHist }));
  window.ny.onCodegen(({ aiId, event }) => {
    set({ codegen: { ...state.codegen, [aiId]: applyCodegen(state.codegen[aiId], aiId, event) } });
    if (event.type === "done" || event.type === "failed") store.refreshAIs();
  });
  window.ny.onTrainEvent(({ runId, event }) => {
    let run = state.run;
    if (!run || run.runId !== runId) {
      // Either a smoke test (shown in the code-generation log instead) or a training run whose
      // beginRun() hasn't happened yet; keep a few events in case it's the latter.
      const list = early.get(runId) ?? [];
      if (list.length < 500) list.push(event);
      early.set(runId, list);
      return;
    }
    run = applyEvent(run, event);
    set({ run });
    if (event.type === "exit" || event.type === "done") store.refreshAIs();
  });
  const cur = await window.ny.currentRun();
  if (cur && !cur.smoke) {
    let v = emptyRun(cur);
    for (const e of cur.events) v = applyEvent(v, e);
    v.running = cur.running;
    set({ run: v });
  }
}
