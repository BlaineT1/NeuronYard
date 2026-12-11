// Claude writes ai.py; the harness smoke-tests it; failures go back to Claude.
// This is the only place the Claude API is used.
import Anthropic from "@anthropic-ai/sdk";
import { copyFileSync, existsSync, readdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync, openSync, readSync, closeSync } from "node:fs";
import { join, relative } from "node:path";
import type { AISettings, CodegenEvent, HarnessEvent } from "../shared/types";
import { pythonDir } from "./python";
import { readSettings, saveSettings } from "./registry";
import { savedKey } from "./secrets";
import { failureReport, onRunEvent, startRun, stopAndWait } from "./trainer";

const MODEL = "claude-opus-5-5";
const MAX_RETRIES = 3;

function client() {
  const apiKey = savedKey() ?? process.env.ANTHROPIC_API_KEY;
  if (!apiKey) throw new MissingKeyError();
  // The address is fixed so a stray ANTHROPIC_BASE_URL can never send the key anywhere else.
  return new Anthropic({ apiKey, baseURL: "https://api.anthropic.com" });
}

class MissingKeyError extends Error {
  constructor() {
    super("No Claude API key found. Add one in Settings, or set ANTHROPIC_API_KEY.");
  }
}

const read = (p: string) => readFileSync(p, "utf8");
const templatePath = (name: string) => join(pythonDir(), "neuronyard", "templates", `${name}.py`);

function templatesFor(s: AISettings): string[] {
  if (s.kind === "chatbot") return [s.approach === "finetune" ? "chatbot_finetune" : "chatbot_scratch"];
  if (s.kind === "text-classifier" || s.kind === "image-classifier") return ["text_classifier"];
  return ["chatbot_scratch", "text_classifier"];
}

function head(path: string, bytes: number): string {
  const fd = openSync(path, "r");
  try {
    const buf = Buffer.alloc(bytes);
    const n = readSync(fd, buf, 0, bytes, 0);
    return buf.subarray(0, n).toString("utf8");
  } finally {
    closeSync(fd);
  }
}

/** A short look at the user's data so the code can parse its format. */
export function dataPreview(s: AISettings): string {
  const d = s.cfg.data;
  if (d.source === "hf") return `Public Hugging Face dataset "${d.id}"${d.config ? ` (config ${d.config})` : ""}, split ${d.split ?? "train"}. No preview; use your knowledge of its columns, and inspect the features at runtime if unsure.`;
  if (!existsSync(d.path)) return `The path ${d.path} does not exist.`;
  const st = statSync(d.path);
  if (st.isFile()) return `File ${d.path} (${(st.size / 1e6).toFixed(2)} MB). First 1500 characters:\n${head(d.path, 1500)}`;
  // Count files per sub-folder (one level down is usually one class), then list a few files from each.
  const files: string[] = [];
  const perFolder = new Map<string, number>();
  const walk = (dir: string, depth: number) => {
    let entries: string[] = [];
    try {
      entries = readdirSync(dir);
    } catch {
      return;
    }
    let shown = 0;
    for (const n of entries) {
      const p = join(dir, n);
      let isDir = false;
      try {
        isDir = statSync(p).isDirectory();
      } catch {
        continue;
      }
      if (isDir) {
        if (depth < 3) walk(p, depth + 1);
      } else {
        const top = relative(d.path, dir) || ".";
        perFolder.set(top, (perFolder.get(top) ?? 0) + 1);
        if (shown < 4 && files.length < 60) {
          files.push(p);
          shown++;
        }
      }
    }
  };
  walk(d.path, 0);
  const firstText = files.find((f) => /\.(txt|md|csv|jsonl?|log)$/i.test(f));
  const folders = [...perFolder.entries()].slice(0, 80);
  return [
    `Folder ${d.path}. Files per sub-folder (${perFolder.size} folders):`,
    ...folders.map(([f, n]) => `  ${f}: ${n} files`),
    perFolder.size > folders.length ? `  ... and ${perFolder.size - folders.length} more folders` : "",
    `Some of the files:`,
    ...files.map((f) => "  " + relative(d.path, f)),
    firstText ? `\nStart of ${relative(d.path, firstText)}:\n${head(firstText, 800)}` : "",
  ].join("\n");
}

function hardwareText(s: AISettings): string {
  const h = s.hardware;
  if (!h) return "Not recorded. Assume one NVIDIA GPU with 12 GB of VRAM and keep training under about 10 GB.";
  const mem = h.kind === "gpu" ? "VRAM" : "system RAM (training runs on the CPU, so keep the model small enough to train at a usable speed)";
  return `Trains on ${h.device} (${h.name}) with ${h.memory_gb} GB of ${mem}. Keep the model, gradients, optimizer state and activations under about ${h.budget_gb} GB.`;
}

function systemPrompt(): string {
  return `You write the training code for one AI in NeuronYard, a desktop app where people build and train their own models on their own computer (Windows, usually an NVIDIA GPU, Python 3.14, PyTorch 2.11 with CUDA, transformers 5, peft, datasets, torchvision, numpy).

You write exactly one file, ai.py, that follows the contract below. A hand-written harness imports it and owns the training loop, optimizer, learning-rate schedule, mixed precision, progress reporting, checkpoints and versions. So ai.py has no training loop, no optimizer, no progress bars and no __main__ block.

<contract>
${read(join(pythonDir(), "neuronyard", "CONTRACT.md"))}
</contract>

Make the code fit in the memory budget given in <hardware> at the batch size the user chose (the user already sized the model for it, so keep their sizes; if they left the architecture to you, pick one that uses the budget well without going over it), read every setting from cfg instead of hard-coding it, and give clear error messages (raise ValueError with a plain sentence) when the data doesn't look as expected.

Reply in exactly this format and nothing else:
1. The complete ai.py in a single \`\`\`python code block.
2. After the block, one line that starts with "NOTES:" and gives the user 1-3 short plain sentences: what the model is, and anything they should know about their data or settings.`;
}

function requestPrompt(s: AISettings): string {
  const refs = templatesFor(s)
    .map((t) => `<reference_example file="${t}.py">\n${read(templatePath(t))}\n</reference_example>`)
    .join("\n\n");
  const request = {
    name: s.name,
    kind: s.kind,
    approach: s.approach,
    what_it_should_do: s.description || undefined,
    extra_instructions: s.instructions || undefined,
    cfg: s.cfg,
  };
  return `Write ai.py for this AI.

<request>
${JSON.stringify(request, null, 2)}
</request>

<hardware>
${hardwareText(s)}
</hardware>

<data_preview>
${dataPreview(s)}
</data_preview>

Working reference files that already pass the harness are below. Start from the closest one and change what this AI needs; if none fits, write your own in the same style.${s.kind === "image-classifier" ? " This is an image classifier: use torchvision (for example ImageFolder-style class sub-folders, or a Hugging Face image dataset), and a small CNN or a pretrained torchvision backbone if the user asked for one." : ""}

${refs}`;
}

function parseReply(text: string): { code: string; notes: string } | null {
  const m = /```(?:python|py)?\s*\n([\s\S]*?)```/.exec(text);
  if (!m) return null;
  const notes = /NOTES:\s*([\s\S]*)$/.exec(text.slice(m.index + m[0].length));
  return { code: m[1].trimEnd() + "\n", notes: notes ? notes[1].trim() : "" };
}

async function callClaude(
  messages: Anthropic.Beta.BetaMessageParam[],
  emit: (e: CodegenEvent) => void,
  signal: AbortSignal,
): Promise<{ text: string; content: Anthropic.Beta.BetaContentBlock[] }> {
  const stream = client().beta.messages.stream({
    model: MODEL,
    max_tokens: 64000,
    betas: ["server-side-fallback-2026-07-01"],
    fallbacks: "default",
    output_config: { effort: "high" },
    // Summarized thinking streams into the app's terminal, so the wait before code shows what Claude is weighing.
    thinking: { type: "adaptive", display: "summarized" },
    system: systemPrompt(),
    messages,
  }, { signal });
  let started = false;
  stream.on("thinking", (delta) => emit({ type: "thinking", delta }));
  stream.on("text", (delta) => {
    if (!started) {
      started = true;
      emit({ type: "status", text: "Claude is writing ai.py…" });
    }
    emit({ type: "text", delta });
  });
  const msg = await stream.finalMessage();
  if (msg.stop_reason === "refusal") throw new Error("Claude declined to write this code. Try describing the AI differently.");
  if (msg.stop_reason === "max_tokens") throw new Error("Claude's reply was cut off (too long).");
  return { text: msg.content.map((b) => (b.type === "text" ? b.text : "")).join(""), content: msg.content };
}

/** Run the smoke test, forwarding its events to the code-generation log as they happen. */
async function smokeTest(aiId: string, dir: string, emit: (e: CodegenEvent) => void) {
  let runId: string | null = null;
  const early: { id: string; e: HarnessEvent }[] = [];
  const off = onRunEvent((id, e) => {
    if (runId === null) early.push({ id, e });
    else if (id === runId) emit({ type: "smoke", event: e });
  });
  try {
    const { runId: id, finished } = startRun({ aiId, dir, version: 0, smoke: true });
    runId = id;
    for (const p of early) if (p.id === id) emit({ type: "smoke", event: p.e });
    const { code, events } = await finished;
    const ok = code === 0 && events.some((e) => e.type === "done" && e.status === "smoke-ok");
    // A smoke test that was stopped (cancel, quitting) says nothing about the code, so it isn't sent to Claude.
    const stopped = !ok && events.some((e) => e.type === "error" && e.stopped);
    return { ok, stopped, report: ok ? "" : failureReport(events) };
  } finally {
    off();
  }
}

function apiErrorText(e: unknown): string {
  if (e instanceof MissingKeyError) return e.message;
  if (e instanceof Anthropic.AuthenticationError) return "The Claude API key was rejected. Check it in Settings.";
  if (e instanceof Anthropic.PermissionDeniedError) return "This API key isn't allowed to use Claude Opus 5.5.";
  if (e instanceof Anthropic.RateLimitError) return "The Claude API is rate-limiting this key. Wait a minute and try again.";
  if (e instanceof Anthropic.APIConnectionError) return "Couldn't reach the Claude API. Check your internet connection.";
  if (e instanceof Anthropic.APIError) return `Claude API error ${e.status ?? ""}: ${e.message}`;
  if (e instanceof Error && /api key|apiKey|authentication/i.test(e.message)) return "No Claude API key found. Add one in Settings, or set ANTHROPIC_API_KEY.";
  return e instanceof Error ? e.message : String(e);
}

let busy: { aiId: string; abort: AbortController; change?: string } | null = null;

/** The AI whose code is being generated right now, if any. */
export function generatingFor(): string | null {
  return busy?.aiId ?? null;
}

/** The generation in progress and its "Change with Claude" text (so a reloaded window can retry the same change). */
export function currentGeneration(): { aiId: string; change?: string } | null {
  return busy ? { aiId: busy.aiId, change: busy.change } : null;
}

// Files NeuronYard keeps next to ai.py while Claude rewrites it. The names are its own, so a user's
// ai.py.bak is never touched.
const BACKUP = ".ai.py.neuronyard-bak";
const MARKER = ".codegen-in-progress";

/**
 * If code generation was cut off (the app was killed mid-way), put the last working ai.py back.
 * The untested attempt is kept as ai.failed.py.
 */
export function recoverInterruptedCodegen(dir: string) {
  const marker = join(dir, MARKER);
  if (!existsSync(marker)) return;
  let hadCode = true;
  try {
    hadCode = JSON.parse(readFileSync(marker, "utf8")).hadCode !== false;
  } catch {
    /* assume it had code */
  }
  const existing = join(dir, "ai.py");
  const backup = join(dir, BACKUP);
  if (existsSync(backup)) {
    if (existsSync(existing)) copyFileSync(existing, join(dir, "ai.failed.py"));
    renameSync(backup, existing); // replaces the untested attempt
  } else if (!hadCode && existsSync(existing)) {
    renameSync(existing, join(dir, "ai.failed.py"));
  }
  unlinkSync(marker);
}

/** Cancel the code generation in progress (the Claude call and any smoke test). */
export async function cancelGenerate() {
  if (!busy) return;
  busy.abort.abort();
  await stopAndWait(15_000);
}

const isAbort = (e: unknown) => e instanceof Anthropic.APIUserAbortError || (e instanceof Error && e.name === "AbortError");

/**
 * Generate (or change) ai.py for the AI in `dir`, smoke-testing each attempt.
 * `change` is an instruction for changing existing code ("Change with Claude").
 * Until an attempt passes, the AI's working ai.py is kept safe and put back if
 * every attempt fails or the user cancels.
 */
export async function generate(aiId: string, dir: string, settings: AISettings, emit: (e: CodegenEvent) => void, change?: string) {
  if (busy) throw new Error("Code is already being generated for another AI. Wait for it or cancel it.");
  const abort = new AbortController();
  busy = { aiId, abort, change };
  const existing = join(dir, "ai.py");
  const backup = join(dir, BACKUP);
  const marker = join(dir, MARKER);
  let hadCode = false;
  let backedUp = false;
  let started = false; // the marker is written; from here on ai.py may be replaced
  let passed = false;

  /** Put the last working ai.py back (or keep the failed attempt aside as ai.failed.py). */
  const restore = (): boolean => {
    if (!started) return hadCode;
    try {
      if (hadCode) {
        // renameSync replaces the failed attempt in one step; ai.py is never missing.
        if (backedUp && existsSync(backup)) {
          renameSync(backup, existing);
          return true;
        }
        return false; // no backup was made, so ai.py was never changed
      }
      if (existsSync(existing)) renameSync(existing, join(dir, "ai.failed.py"));
      return false;
    } catch {
      return false;
    } finally {
      try {
        if (existsSync(marker)) unlinkSync(marker);
      } catch {
        /* ignore */
      }
    }
  };
  const fail = (error: string, extra: Partial<Extract<CodegenEvent, { type: "failed" }>> = {}) =>
    emit({ type: "failed", error, restored: restore(), ...extra });

  try {
    recoverInterruptedCodegen(dir);
    hadCode = existsSync(existing);
    if (hadCode) {
      copyFileSync(existing, backup);
      backedUp = true;
    }
    writeFileSync(marker, JSON.stringify({ hadCode, started_at: new Date().toISOString() }));
    started = true;
    const messages: Anthropic.Beta.BetaMessageParam[] = [];
    if (change && hadCode) {
      messages.push({
        role: "user",
        content: `${requestPrompt(settings)}\n\nThis AI already has the ai.py below. Change it as follows, keeping everything else working:\n<change>${change}</change>\n\n<current_ai_py>\n${read(backup)}\n</current_ai_py>`,
      });
    } else {
      messages.push({ role: "user", content: requestPrompt(settings) });
    }

    let lastError = "";
    for (let attempt = 1; attempt <= MAX_RETRIES + 1; attempt++) {
      if (abort.signal.aborted) return fail("Cancelled.", { cancelled: true });
      emit({ type: "status", text: attempt === 1 ? "Claude is planning the code…" : `Attempt ${attempt}: Claude is fixing the code…` });
      let reply: Awaited<ReturnType<typeof callClaude>>;
      try {
        reply = await callClaude(messages, emit, abort.signal);
      } catch (e) {
        if (isAbort(e) || abort.signal.aborted) return fail("Cancelled.", { cancelled: true });
        return fail(apiErrorText(e), { needsKey: e instanceof MissingKeyError || e instanceof Anthropic.AuthenticationError });
      }
      // Pass the whole reply back (thinking blocks included) so later turns build on it unedited.
      messages.push({ role: "assistant", content: reply.content as Anthropic.Beta.BetaContentBlockParam[] });
      const parsed = parseReply(reply.text);
      if (!parsed) {
        lastError = "The reply had no ```python code block.";
        messages.push({ role: "user", content: `${lastError} Reply again in the required format: the complete ai.py in one \`\`\`python block, then a NOTES: line.` });
        continue;
      }
      writeFileSync(existing, parsed.code);
      emit({ type: "status", text: `Smoke test ${attempt}: running 2 training steps, an evaluation and a save/load check on your GPU…` });
      const result = await smokeTest(aiId, dir, emit);
      if (abort.signal.aborted || result.stopped) return fail(abort.signal.aborted ? "Cancelled." : "The smoke test was stopped before it finished.", { cancelled: true });
      if (result.ok) {
        passed = true;
        // Settings may have changed while Claude worked (for example a training run saved new ones).
        const latest = readSettings(dir) ?? settings;
        saveSettings(dir, {
          ...latest,
          codegen: { model: MODEL, generated_at: new Date().toISOString(), notes: parsed.notes, attempts: attempt, template: templatesFor(settings).join(", ") },
        });
        emit({ type: "done", code: parsed.code, notes: parsed.notes, attempts: attempt });
        return;
      }
      lastError = result.report;
      emit({ type: "status", text: `Smoke test ${attempt} failed.` });
      messages.push({
        role: "user",
        content: `The smoke test (python -m neuronyard.runner --smoke) failed with this output:\n<error>\n${result.report.slice(-6000)}\n</error>\nFix ai.py. Reply with the complete corrected file in the same format.`,
      });
    }
    fail(`The code still failed after ${MAX_RETRIES + 1} attempts. Last error:\n${lastError}`);
  } catch (e) {
    fail(e instanceof Error ? e.message : String(e));
  } finally {
    if (passed) {
      for (const f of [backup, marker]) {
        try {
          if (existsSync(f)) unlinkSync(f);
        } catch {
          /* ignore */
        }
      }
    }
    busy = null;
  }
}
