// A fake `window.ny` for designing the UI in a normal browser (npm run preview:ui).
// Only loaded in development when the Electron preload bridge is missing.
import type { NeuronYardApi } from "../../../preload/index";
import type {
  AIEntry,
  AISettings,
  CodegenEvent,
  GpuStats,
  HarnessEvent,
  RunState,
  Sample,
  VersionInfo,
  VersionMetrics,
  WizardInput,
} from "../../../shared/types";

type Listener<T> = (p: T) => void;
const listeners = { gpu: new Set<Listener<GpuStats>>(), train: new Set<Listener<{ runId: string; event: HarnessEvent }>>(), codegen: new Set<Listener<{ aiId: string; event: CodegenEvent }>>(), setup: new Set<Listener<string>>() };
const on = <T,>(set: Set<Listener<T>>, cb: Listener<T>) => {
  set.add(cb);
  return () => void set.delete(cb);
};

const params = new URLSearchParams(location.search);
// ?vram=24 pretends the GPU has that much memory (to preview hardware-scaled sizes); ?gpu=none hides it.
const VRAM = Number(params.get("vram") ?? 12);
const NO_GPU = params.get("gpu") === "none";
const GPU_NAME = ({ 4: "NVIDIA GeForce RTX 3050", 8: "NVIDIA GeForce RTX 4060", 16: "NVIDIA GeForce RTX 4080", 24: "NVIDIA GeForce RTX 4090" } as Record<number, string>)[VRAM] ?? "NVIDIA GeForce RTX 4070";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let seed = 7;
const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

function lossCurve(steps: number, start: number, end: number, noise = 0.08, every = 10): [number, number][] {
  const out: [number, number][] = [];
  for (let s = every; s <= steps; s += every) {
    const t = s / steps;
    const base = end + (start - end) * Math.exp(-5 * t);
    out.push([s, base * (1 + (rand() - 0.5) * noise * 2)]);
  }
  return out;
}

function evalCurve(steps: number, every: number, start: number, end: number, key: string): [number, Record<string, number>][] {
  const out: [number, Record<string, number>][] = [];
  for (let s = every; s <= steps; s += every) {
    const t = s / steps;
    const v = end + (start - end) * Math.exp(-4 * t) + (rand() - 0.5) * 0.02 * start;
    out.push([s, key === "accuracy" ? { accuracy: v, loss: 1 - v } : { loss: v, perplexity: Math.exp(v) }]);
  }
  return out;
}

const CHAT_SAMPLES = (v: number): Sample[] =>
  [
    ["Hi! Who are you?", ["hhhh i am am a a", "Hi! I'm Kevin, I'm your own AI.", "Hey! I'm Kevin, your own little AI. Nice to meet you!"]],
    ["How was your day?", ["day day was the", "Pretty good, I learned a lot today.", "Pretty good! I spent it learning from your chats."]],
    ["Tell me a joke.", ["a joke joke is", "Why did the chicken cross the road?", "Why did the scarecrow win an award? He was outstanding in his field."]],
    ["What is 2 + 2?", ["2 2 2 +", "2 + 2 is 5.", "2 + 2 is 4."]],
  ].map(([prompt, outs]) => ({ prompt: prompt as string, output: (outs as string[])[Math.min(v - 1, 2)] }));

function version(ai: AISettings, v: number, opts: { steps: number; start: number; end: number; elapsed: number; finished: string; headline: "loss" | "accuracy"; status?: VersionMetrics["status"]; params: number; trainable?: number }): VersionInfo {
  const evalEvery = Math.round(opts.steps / 10);
  const hist = {
    loss: lossCurve(opts.steps, opts.headline === "accuracy" ? 1.6 : opts.start * 1.3, opts.headline === "accuracy" ? 0.12 : opts.end * 0.9),
    eval: evalCurve(opts.steps, evalEvery, opts.start, opts.end, opts.headline),
  };
  const last = hist.eval[hist.eval.length - 1][1];
  const metrics: VersionMetrics = {
    name: ai.name,
    version: v,
    kind: ai.kind,
    device: "cuda:0",
    gpu: "NVIDIA GeForce RTX 4070",
    params: opts.params,
    trainable_params: opts.trainable ?? opts.params,
    data: ai.kind === "chatbot" ? { examples: 600 * v, tokens: 37469 * v, unit: "bytes", description: `${600 * v} conversations from chat.jsonl` } : { examples: 25000, description: "25,000 reviews from stanfordnlp/imdb" },
    cfg: { ...ai.cfg, train: { ...ai.cfg.train, steps: opts.steps, init_from: v > 1 ? v - 1 : null } },
    started_at: opts.finished,
    total_steps: opts.steps,
    status: opts.status ?? "done",
    steps_done: opts.status === "stopped" ? Math.round(opts.steps * 0.4) : opts.steps,
    elapsed: opts.elapsed,
    finished_at: opts.finished,
    final_metrics: last,
    directions: opts.headline === "accuracy" ? { accuracy: "higher", loss: "lower" } : { loss: "lower", perplexity: "lower" },
    headline: opts.headline,
    history: hist,
    items_per_sec: 278000,
  };
  return { version: v, metrics, samples: ai.kind === "chatbot" ? CHAT_SAMPLES(v) : [{ prompt: "I loved every minute of it!", output: "positive (97%)" }, { prompt: "This was a total waste of money.", output: "negative (94%)" }] };
}

const kevin: AISettings = {
  name: "Kevin",
  kind: "chatbot",
  approach: "scratch",
  description: "A friendly helper that answers short questions.",
  created_at: "2026-12-06T10:00:00Z",
  cfg: { data: { source: "local", path: "C:\\Users\\me\\Documents\\chats\\chat.jsonl" }, model: { size: "small", layers: 6, width: 384, heads: 6, context: 256 }, train: { steps: 3000, lr: 1e-3, batch_size: 32, eval_every: 300, device: "auto", test_prompts: ["Hi! Who are you?", "How was your day?", "Tell me a joke.", "What is 2 + 2?"] } },
  codegen: { model: "claude-opus-5-5", generated_at: "2026-12-06T10:02:00Z", notes: "Byte-level GPT with tied embeddings; held-out conversations for eval.", attempts: 1, template: "chatbot_scratch" },
};
const fine: AISettings = {
  name: "FineBot",
  kind: "chatbot",
  approach: "finetune",
  created_at: "2026-12-07T10:00:00Z",
  cfg: { data: { source: "hf", id: "databricks/databricks-dolly-15k", split: "train" }, model: { base_model: "Qwen/Qwen2.5-0.5B-Instruct", lora_rank: 16, max_len: 512 }, train: { steps: 600, lr: 2e-4, batch_size: 8, eval_every: 60, device: "auto", test_prompts: ["Hi! Who are you?", "How was your day?", "Tell me a joke.", "What is 2 + 2?"] } },
  codegen: { model: "claude-opus-5-5", generated_at: "2026-12-07T10:02:00Z", notes: "LoRA on all linear layers; loss only on assistant turns.", attempts: 1, template: "chatbot_finetune" },
};
const senti: AISettings = {
  name: "Moodmeter",
  kind: "text-classifier",
  created_at: "2026-12-05T10:00:00Z",
  cfg: { data: { source: "hf", id: "stanfordnlp/imdb", split: "train" }, model: { width: 256, layers: 3, heads: 4, max_len: 256 }, train: { steps: 1500, lr: 5e-4, batch_size: 32, eval_every: 150, device: "auto" } },
  codegen: { model: "claude-opus-5-5", generated_at: "2026-12-05T10:02:00Z", notes: "", attempts: 2, template: "text_classifier" },
};
const weather: AISettings = {
  name: "Forecaster",
  kind: "custom",
  description: "Predict tomorrow's temperature from a CSV of daily weather.",
  created_at: "2026-12-08T09:00:00Z",
  cfg: { data: { source: "local", path: "C:\\data\\weather.csv" }, model: { size: "small" }, train: { steps: 2000, lr: 3e-4, batch_size: 32, eval_every: 200, device: "auto" } },
};

const ais: AIEntry[] = params.has("empty")
  ? []
  : [
      {
        id: "kevin",
        dir: "C:\\Users\\me\\Documents\\NeuronYard\\Kevin",
        settings: kevin,
        hasCode: true,
        versions: [
          version(kevin, 1, { steps: 1500, start: 1.9, end: 0.82, elapsed: 61, finished: "2026-12-06T10:20:00Z", headline: "loss", params: 10.8e6 }),
          version(kevin, 2, { steps: 3000, start: 0.9, end: 0.41, elapsed: 118, finished: "2026-12-07T14:05:00Z", headline: "loss", params: 10.8e6 }),
          version(kevin, 3, { steps: 3000, start: 0.45, end: 0.29, elapsed: 121, finished: "2026-12-08T15:12:00Z", headline: "loss", params: 10.8e6 }),
        ],
      },
      {
        id: "finebot",
        dir: "C:\\Users\\me\\Documents\\NeuronYard\\FineBot",
        settings: fine,
        hasCode: true,
        versions: [
          version(fine, 1, { steps: 600, start: 2.1, end: 1.32, elapsed: 214, finished: "2026-12-07T11:00:00Z", headline: "loss", params: 494e6, trainable: 8.8e6 }),
          version(fine, 2, { steps: 600, start: 1.35, end: 1.18, elapsed: 209, finished: "2026-12-07T16:40:00Z", headline: "loss", params: 494e6, trainable: 8.8e6 }),
        ],
      },
      {
        id: "senti",
        dir: "C:\\Users\\me\\Documents\\NeuronYard\\Moodmeter",
        settings: senti,
        hasCode: true,
        versions: [version(senti, 1, { steps: 1500, start: 0.55, end: 0.89, elapsed: 95, finished: "2026-12-05T12:00:00Z", headline: "accuracy", params: 2.6e6 })],
      },
      { id: "weather", dir: "C:\\data\\Forecaster", settings: weather, hasCode: false, versions: [] },
    ];

const getAI = (id: string) => {
  const ai = ais.find((a) => a.id === id);
  if (!ai) throw new Error("no such AI");
  return structuredClone(ai);
};

// ---------------------------------------------------------------- GPU
let training = false;
let util = 4;
function gpuTick() {
  const target = training ? 94 : 3;
  util += (target - util) * 0.35 + (rand() - 0.5) * (training ? 8 : 2);
  util = Math.max(0, Math.min(100, util));
  const s: GpuStats = {
    gpus: [{ index: 0, name: "NVIDIA GeForce RTX 4070", util: Math.round(util), memUsedMb: training ? 4300 + rand() * 200 : 1100, memTotalMb: VRAM * 1024, tempC: training ? 64 + rand() * 3 : 41, powerW: training ? 180 + rand() * 15 : 18 }],
    cpuPercent: Math.round(training ? 14 + rand() * 6 : 4 + rand() * 3),
    ramUsedGb: 11.8 + rand() * 0.4,
    ramTotalGb: 16,
  };
  listeners.gpu.forEach((f) => f(s));
}
setInterval(gpuTick, 1000);

// ---------------------------------------------------------------- training simulation
let current: RunState | null = null;
let stopFlag = false;
const emit = (runId: string, event: HarnessEvent) => {
  current?.events.push(event);
  listeners.train.forEach((f) => f({ runId, event }));
};

async function simulate(aiId: string, v: number, opts: { fast?: boolean; startAt?: number } = {}) {
  const ai = ais.find((a) => a.id === aiId)!;
  const runId = `run-${Date.now()}`;
  current = { runId, aiId, version: v, smoke: false, running: true, events: [] };
  training = true;
  stopFlag = false;
  const total = 3000;
  const go = async () => {
    const e = (ev: HarnessEvent) => emit(runId, ev);
    e({ type: "hello", name: ai.settings!.name, version: v, kind: ai.settings!.kind, smoke: false, devices: [{ id: "cuda:0", kind: "gpu", name: "NVIDIA GeForce RTX 4070", memory_gb: 12 }, { id: "cpu", kind: "cpu", name: "CPU", memory_gb: null }], device: "cuda:0", torch: "2.11.0+cu128", cuda: "12.8", python: "3.14.0" });
    e({ type: "log", line: `NeuronYard runner · ${ai.settings!.name} V${v} on cuda:0 (NVIDIA GeForce RTX 4070)` });
    for (const ph of ["loading code", "loading data", "building model"]) {
      e({ type: "phase", phase: ph });
      await sleep(opts.fast ? 30 : 400);
    }
    e({ type: "info", params: 10.8e6, trainable_params: 10.8e6, data: { examples: 2400, tokens: 149876, unit: "bytes", description: "2,400 conversations (0.15 MB) from chat.jsonl" } });
    e({ type: "log", line: "model: 10.8M parameters (10.8M trainable)" });
    e({ type: "log", line: "data: 2,400 conversations (0.15 MB) from chat.jsonl" });
    e({ type: "plan", total_steps: total, start_step: 0, eval_every: 300 });
    e({ type: "phase", phase: "training" });
    const t0 = performance.now();
    let elapsedBase = 0;
    for (let s = 10; s <= total; s += 10) {
      if (stopFlag) {
        e({ type: "phase", phase: "saving" });
        await sleep(300);
        e({ type: "done", status: "stopped", metrics: {}, elapsed: elapsedBase, steps_done: s });
        break;
      }
      const ff = opts.startAt && s < opts.startAt;
      elapsedBase = ff ? s / 25 : opts.startAt ? opts.startAt / 25 + (performance.now() - t0) / 1000 : (performance.now() - t0) / 1000 + s / 25;
      const t = s / total;
      const loss = 0.27 + 0.25 * Math.exp(-5 * t) + (rand() - 0.5) * 0.05;
      const sps = 24.6 + (rand() - 0.5) * 1.5;
      e({ type: "step", step: s, total, loss, lr: 1e-3 * (s < 100 ? s / 100 : 0.5 * (1 + Math.cos(Math.PI * t))), epoch: Math.floor(s / 75) + 1, elapsed: elapsedBase, eta: (total - s) / sps, steps_per_sec: sps, items_per_sec: sps * 32 * 256 });
      if (s % 50 === 0) e({ type: "log", line: `step ${String(s).padStart(4)}/${total}  loss ${loss.toFixed(4)}  lr ${(1e-3).toExponential(2)}  ${sps.toFixed(1)} it/s` });
      if (s % 300 === 0) {
        const el = 0.31 + 0.2 * Math.exp(-4 * t) + (rand() - 0.5) * 0.01;
        e({ type: "phase", phase: "evaluating" });
        e({ type: "eval", step: s, metrics: { loss: el, perplexity: Math.exp(el) }, directions: { loss: "lower", perplexity: "lower" }, headline: "loss" });
        e({ type: "log", line: `eval @ ${s}: loss ${el.toFixed(4)}  perplexity ${Math.exp(el).toFixed(3)}` });
        e({ type: "phase", phase: "training" });
      }
      if (!ff) await sleep(opts.fast ? 5 : 120);
    }
    if (!stopFlag) {
      e({ type: "phase", phase: "saving" });
      await sleep(400);
      e({ type: "phase", phase: "testing prompts" });
      await sleep(400);
      e({ type: "samples", step: total, samples: CHAT_SAMPLES(3).map((x) => ({ ...x, output: x.output.replace("little ", "") })) });
      e({ type: "done", status: "done", metrics: { loss: 0.274, perplexity: 1.315 }, elapsed: elapsedBase, steps_done: total });
      const vi = version(ai.settings!, v, { steps: total, start: 0.48, end: 0.274, elapsed: elapsedBase, finished: new Date().toISOString(), headline: "loss", params: 10.8e6 });
      ai.versions = [...ai.versions.filter((x) => x.version !== v), vi];
    }
    e({ type: "exit", code: 0 });
    current!.running = false;
    training = false;
  };
  void go();
  return { runId, version: v };
}

if (params.has("live")) void simulate("kevin", 4, { startAt: Number(params.get("live")) || 1280 });

// ---------------------------------------------------------------- code generation simulation
const CODE = `"""Kevin: a tiny byte-level GPT trained from scratch."""
import torch
import torch.nn as nn
import torch.nn.functional as F

METRICS = {"loss": "lower", "perplexity": "lower"}


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
`;

async function codegen(aiId: string) {
  const e = (event: CodegenEvent) => listeners.codegen.forEach((f) => f({ aiId, event }));
  await sleep(200);
  e({ type: "status", text: "Claude is planning the code…" });
  for (const w of "The data is chat JSONL with a messages list, so I'll flatten each conversation into bytes and hold out whole conversations for evaluation. ".split(" ")) {
    e({ type: "thinking", delta: w + " " });
    await sleep(40);
  }
  e({ type: "status", text: "Claude is writing ai.py…" });
  for (const line of CODE.split("\n")) {
    e({ type: "text", delta: line + "\n" });
    await sleep(70);
  }
  e({ type: "status", text: "Smoke test 1: running 2 training steps, an evaluation and a save/load check on your GPU…" });
  for (const l of ["loading data", "building model", "step 1/2 loss 5.5412", "step 2/2 loss 5.4977", "eval: loss 5.4410", "save/load round trip ok"]) {
    e({ type: "smoke", event: { type: "log", line: l } });
    await sleep(300);
  }
  e({ type: "done", code: CODE, notes: "Byte-level GPT with tied embeddings; held-out conversations for eval.", attempts: 1 });
  const ai = ais.find((a) => a.id === aiId);
  if (ai) ai.hasCode = true;
}

// ---------------------------------------------------------------- the API
export function installMock() {
  const api: NeuronYardApi = {
    checkSetup: async () => (params.has("setup") ? { ok: false, python: null, devices: [], error: "The Python environment isn't set up yet (.venv is missing)." } : { ok: true, python: "C:\\dev\\NeuronYard\\.venv\\Scripts\\python.exe (3.14.0)", torch: "2.11.0+cu128", cuda: "12.8", devices: [...(NO_GPU ? [] : [{ id: "cuda:0", kind: "gpu" as const, name: GPU_NAME, memory_gb: VRAM }]), { id: "cpu", kind: "cpu" as const, name: "CPU", memory_gb: 32 }] }),
    installSetup: async () => {
      for (const l of ["Creating .venv…", "Installing torch (CUDA 12.8)…", "Successfully installed torch-2.11.0"]) {
        listeners.setup.forEach((f) => f(l));
        await sleep(500);
      }
      return true;
    },
    onSetupLine: (cb: Listener<string>) => on(listeners.setup, cb),
    isInstalling: async () => false,
    onSetupDone: () => () => {},
    listAIs: async () => structuredClone(ais),
    getAI: async (id: string) => getAI(id),
    removeAI: async (id: string) => {
      const i = ais.findIndex((a) => a.id === id);
      if (i >= 0) ais.splice(i, 1);
    },
    renameAI: async (id: string, name: string) => {
      const ai = ais.find((a) => a.id === id);
      if (ai?.settings) ai.settings.name = name.trim();
    },
    checkFolder: async (dir: string) => (/kevin$/i.test(dir) ? "That folder already holds an AI. Pick another folder." : null),
    openFolder: async () => "",
    readCode: async () => CODE,
    defaultFolder: async (name: string) => `C:\\Users\\me\\Documents\\NeuronYard\\${name || "My AI"}`,
    addExisting: async () => null,
    pick: async () => "C:\\Users\\me\\Documents\\chats\\chat.jsonl",
    createAI: async (input: WizardInput) => {
      const id = input.name.toLowerCase().replace(/\W+/g, "-") || "new-ai";
      ais.push({ id, dir: input.folder, hasCode: false, versions: [], settings: { name: input.name, kind: input.kind, approach: input.approach, created_at: new Date().toISOString(), cfg: { data: input.data, model: input.model, train: input.train } } });
      void codegen(id);
      return id;
    },
    regenerate: async (aiId: string) => void codegen(aiId),
    cancelCodegen: async () => {},
    currentCodegen: async () => null,
    onCodegen: (cb: Listener<{ aiId: string; event: CodegenEvent }>) => on(listeners.codegen, cb),
    startTraining: async (aiId: string) => {
      const ai = ais.find((a) => a.id === aiId)!;
      return simulate(aiId, ai.versions.length + 1);
    },
    stopTraining: async () => {
      stopFlag = true;
      return { stopping: true, forced: false };
    },
    currentRun: async () => (current ? structuredClone(current) : null),
    onTrainEvent: (cb: Listener<{ runId: string; event: HarnessEvent }>) => on(listeners.train, cb),
    onGpuStats: (cb: Listener<GpuStats>) => on(listeners.gpu, cb),
    onQuitting: () => () => {},
    ask: async (_id: string, _v: number, prompt: string) => {
      await sleep(900);
      return /who/i.test(prompt) ? "Hey! I'm Kevin, your own AI. I learned everything I know from your chats." : "Pretty good! I spent it learning from your data.";
    },
    closeAsk: async () => {},
    keyStatus: async () => ({ source: (params.has("nokey") ? "none" : "saved") as "none" | "saved" }),
    saveKey: async () => {},
    clearKey: async () => {},
  };
  (window as unknown as { ny: typeof api }).ny = api;
}
