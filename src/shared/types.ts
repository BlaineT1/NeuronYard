// Types shared by the main process, the preload bridge and the UI.

export type AIKind = "chatbot" | "text-classifier" | "image-classifier" | "custom";
export type Approach = "scratch" | "finetune";

export type DataSource =
  | { source: "local"; path: string }
  | {
      source: "hf";
      id: string;
      config?: string | null;
      split?: string;
      text_field?: string | null;
      label_field?: string | null;
    };

export interface TrainCfg {
  steps: number;
  lr: number;
  batch_size: number;
  eval_every?: number;
  device: string;
  init_from?: number | null;
  test_prompts?: string[];
}

export interface AISettings {
  name: string;
  kind: AIKind;
  approach?: Approach;
  description?: string; // what the AI should do, in the user's words
  instructions?: string; // extra notes for Claude
  created_at: string;
  cfg: { data: DataSource; model: Record<string, unknown>; train: TrainCfg };
  hardware?: Hardware; // the device it was sized for, so Claude can make the code fit
  codegen?: { model: string; generated_at: string; notes: string; attempts: number; template: string };
}

export type Direction = "higher" | "lower";

export interface VersionMetrics {
  name: string;
  version: number;
  kind: string;
  device: string;
  gpu: string | null;
  params: number;
  trainable_params: number;
  data: Record<string, unknown>;
  cfg: AISettings["cfg"];
  started_at: string;
  total_steps: number;
  status: "training" | "done" | "stopped" | "failed";
  steps_done?: number;
  elapsed?: number;
  finished_at?: string;
  final_metrics?: Record<string, number>;
  directions?: Record<string, Direction>;
  headline?: string;
  history?: { loss: [number, number][]; eval: [number, Record<string, number>][] };
  items_per_sec?: number | null;
  error?: string;
  skipped_steps?: number; // steps skipped because the loss or gradients were NaN/inf
  resumable?: boolean;
}

export interface Sample {
  prompt: string;
  output: string;
}

export interface VersionInfo {
  version: number;
  metrics: VersionMetrics | null;
  samples: Sample[];
  resumable?: boolean; // a checkpoint (trainer_state.pt) lets this version continue
}

export interface AIEntry {
  id: string;
  dir: string;
  settings: AISettings | null;
  versions: VersionInfo[];
  hasCode: boolean;
  error?: string;
}

export interface Device {
  id: string;
  kind: "gpu" | "cpu";
  name: string;
  memory_gb: number | null; // VRAM for a GPU, system RAM for the CPU
}

/** The device an AI is sized for, and how much of its memory training may use. */
export interface Hardware {
  device: string; // "cuda:0" or "cpu"
  name: string;
  kind: "gpu" | "cpu";
  memory_gb: number; // total VRAM (GPU) or RAM (CPU)
  budget_gb: number; // what the model, its training state and activations should stay under
}

/** Events the Python harness prints (after "@@NY "), plus log/exit lines added by the main process. */
export type HarnessEvent =
  | { type: "hello"; name: string; version: number; kind: string; smoke: boolean; devices: Device[]; device: string; torch: string; cuda: string | null; python: string }
  | { type: "phase"; phase: string }
  | { type: "info"; params: number; trainable_params: number; data: Record<string, unknown> }
  | { type: "plan"; total_steps: number; start_step: number; eval_every: number }
  | { type: "step"; step: number; total: number; loss: number; lr: number; epoch: number; elapsed: number; eta: number; steps_per_sec: number; items_per_sec: number | null; eta_rough?: boolean; skipped_steps?: number }
  | { type: "eval"; step: number; metrics: Record<string, number>; directions: Record<string, Direction>; headline: string | null }
  | { type: "samples"; step: number; samples: Sample[] }
  | { type: "done"; status: "done" | "stopped" | "smoke-ok"; metrics: Record<string, number>; elapsed: number; steps_done?: number; skipped_steps?: number }
  | { type: "error"; message: string; traceback: string; oom?: boolean; stopped?: boolean }
  | { type: "log"; line: string }
  | { type: "warning"; message: string; step?: number } // something went wrong but training continues (e.g. a checkpoint couldn't be saved)
  | { type: "exit"; code: number | null; stopped?: boolean }; // stopped: Stop was pressed before it exited

export interface RunState {
  runId: string;
  aiId: string;
  version: number;
  smoke: boolean;
  running: boolean;
  stopping?: boolean; // Stop was pressed; the harness is saving
  stoppingSince?: number; // when Stop was pressed (ms since epoch)
  events: HarnessEvent[];
}

export interface GpuStats {
  gpus: { index: number; name: string; util: number; memUsedMb: number; memTotalMb: number; tempC: number; powerW: number | null }[];
  cpuPercent: number;
  ramUsedGb: number;
  ramTotalGb: number;
}

export interface SetupStatus {
  ok: boolean;
  python: string | null;
  torch?: string;
  cuda?: string | null;
  devices: Device[];
  error?: string;
}

export interface WizardInput {
  name: string;
  kind: AIKind;
  approach: Approach;
  description: string;
  instructions: string;
  folder: string;
  data: DataSource;
  model: Record<string, unknown>;
  train: TrainCfg;
  hardware?: Hardware;
}

export type CodegenEvent =
  | { type: "status"; text: string }
  | { type: "text"; delta: string } // Claude's output as it streams
  | { type: "thinking"; delta: string } // a summary of Claude's reasoning, before the code
  | { type: "smoke"; event: HarnessEvent }
  | { type: "done"; code: string; notes: string; attempts: number }
  | { type: "failed"; error: string; cancelled?: boolean; needsKey?: boolean; restored?: boolean };

export interface ApiKeyStatus {
  source: "env" | "saved" | "none";
}
