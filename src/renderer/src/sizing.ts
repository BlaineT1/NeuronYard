// Picks model sizes from how much memory the training device has, so the same
// "Large" means a bigger model on a 24 GB GPU than on a 6 GB one.
import type { Device, Hardware } from "../../shared/types";

const GB = 2 ** 30;

/** How much memory training may use on the chosen device (the rest is left for Windows and other apps). */
export function hardwareFor(deviceId: string, devices: Device[]): Hardware | null {
  const d =
    deviceId === "auto" || !deviceId
      ? devices.find((x) => x.kind === "gpu") ?? devices.find((x) => x.kind === "cpu")
      : devices.find((x) => x.id === deviceId);
  if (!d?.memory_gb) return null;
  const mem = d.memory_gb;
  // GPU: keep ~15% (at least 1.2 GB) free for the desktop. CPU: half the RAM, and at most 4 GB,
  // because a CPU trains so slowly that bigger models stop being practical before memory runs out.
  const budget = d.kind === "gpu" ? Math.max(0.5, Math.min(mem * 0.85, mem - 1.2)) : Math.min(mem * 0.5, 4);
  return { device: d.id, name: d.name, kind: d.kind, memory_gb: mem, budget_gb: Math.round(budget * 10) / 10 };
}

/** Rough size and memory of a byte-level transformer (weights + grads + Adam, plus activations). */
export function estimateTransformer(m: { layers: number; width: number; context: number }, batch: number, onGpu = true) {
  const params = 12 * m.layers * m.width ** 2 + 256 * m.width + m.context * m.width;
  const bytes = params * 16 + batch * m.context * m.width * m.layers * 40 + (onGpu ? 0.6 * GB : 0.3 * GB);
  return { params, vramGb: bytes / GB };
}

export type SizeKey = "tiny" | "small" | "medium" | "large";
export interface Arch { layers: number; width: number; heads: number }
export interface SizePreset { key: SizeKey; label: string; arch: Arch; params: number; vramGb: number }

// From-scratch chatbots: each step is roughly 2-3x the parameters of the one before.
const CHAT_LADDER: Arch[] = [
  { layers: 4, width: 256, heads: 4 },
  { layers: 6, width: 384, heads: 6 },
  { layers: 8, width: 512, heads: 8 },
  { layers: 10, width: 640, heads: 10 },
  { layers: 12, width: 768, heads: 12 },
  { layers: 16, width: 1024, heads: 16 },
  { layers: 20, width: 1280, heads: 20 },
  { layers: 24, width: 1536, heads: 24 },
  { layers: 28, width: 2048, heads: 32 },
];

// Text classifiers need far less than chatbots, so their ladder tops out lower.
const CLS_LADDER: Arch[] = [
  { layers: 2, width: 128, heads: 4 },
  { layers: 3, width: 256, heads: 4 },
  { layers: 4, width: 384, heads: 6 },
  { layers: 6, width: 512, heads: 8 },
  { layers: 8, width: 768, heads: 12 },
  { layers: 12, width: 1024, heads: 16 },
];

// Share of the memory budget each preset may fill. Tiny is always the smallest model (a quick test).
// Classifiers get smaller shares: sorting text rarely needs a big model, and big ones overfit small datasets.
const SHARE: Record<"chat" | "cls", Record<Exclude<SizeKey, "tiny">, number>> = {
  chat: { small: 0.25, medium: 0.5, large: 0.9 },
  cls: { small: 0.1, medium: 0.3, large: 0.7 },
};

/**
 * Size presets that fit the device. Without a known budget it falls back to fixed sizes
 * (the old behaviour). Presets that end up identical (small memory) are dropped.
 */
export function sizePresets(kind: "chat" | "cls", context: number, batch: number, hw: Hardware | null): SizePreset[] {
  const ladder = kind === "chat" ? CHAT_LADDER : CLS_LADDER;
  const onGpu = hw?.kind !== "cpu";
  const est = (a: Arch) => estimateTransformer({ ...a, context }, batch, onGpu);
  const fixed = kind === "chat" ? { small: 1, medium: 2, large: 4 } : { small: 1, medium: 2, large: 3 };
  const pick = (share: number, fallback: number, min: number) => {
    if (!hw) return Math.max(min, fallback);
    let best = 0;
    ladder.forEach((a, i) => {
      if (est(a).vramGb <= hw.budget_gb * share) best = i;
    });
    return Math.max(min, best);
  };
  const idx: [SizeKey, number][] = [["tiny", 0]];
  let prev = 0;
  for (const k of ["small", "medium", "large"] as const) {
    prev = pick(SHARE[kind][k], fixed[k], prev);
    idx.push([k, prev]);
  }
  const seen = new Set<number>();
  const out: SizePreset[] = [];
  for (const [key, i] of idx) {
    if (seen.has(i)) continue;
    seen.add(i);
    const e = est(ladder[i]);
    out.push({ key, label: key[0].toUpperCase() + key.slice(1), arch: ladder[i], params: e.params, vramGb: e.vramGb });
  }
  return out;
}

/**
 * The preset to start on: Medium for chatbots and Small for classifiers (they overfit when big),
 * or the nearest smaller one that exists on this device.
 */
export function recommendedSize(presets: SizePreset[], kind: "chat" | "cls"): SizeKey {
  const order: SizeKey[] = ["tiny", "small", "medium", "large"];
  const want = order.indexOf(kind === "chat" ? "medium" : "small");
  const ok = presets.filter((p) => order.indexOf(p.key) <= want);
  return (ok[ok.length - 1] ?? presets[0]).key;
}

// Open models for LoRA fine-tuning, with measured-ish memory at batch 8 and 512 tokens.
export const BASE_MODELS = [
  { id: "HuggingFaceTB/SmolLM2-360M-Instruct", params: 0.36e9, vramGb: 2.5 },
  { id: "Qwen/Qwen2.5-0.5B-Instruct", params: 0.5e9, vramGb: 3.5 },
  { id: "Qwen/Qwen2.5-1.5B-Instruct", params: 1.5e9, vramGb: 7 },
  { id: "HuggingFaceTB/SmolLM2-1.7B-Instruct", params: 1.7e9, vramGb: 8 },
  { id: "Qwen/Qwen2.5-3B-Instruct", params: 3.1e9, vramGb: 13 },
  { id: "Qwen/Qwen2.5-7B-Instruct", params: 7.6e9, vramGb: 24 },
];

export function baseModelVram(baseVramGb: number, batch: number, maxLen: number): number {
  return baseVramGb * Math.max(1, (batch * maxLen) / (8 * 512)) ** 0.5;
}

/** The biggest base model that leaves comfortable headroom (70% of the budget), else the smallest. */
export function recommendedBase(hw: Hardware | null, batch: number, maxLen: number): string {
  if (!hw) return BASE_MODELS[1].id;
  const fits = BASE_MODELS.filter((m) => baseModelVram(m.vramGb, batch, maxLen) <= hw.budget_gb * 0.7);
  return (fits[fits.length - 1] ?? BASE_MODELS[0]).id;
}
