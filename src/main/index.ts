import { app, BrowserWindow, dialog, ipcMain, Notification, shell } from "electron";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import type { AISettings, CodegenEvent, DataSource, TrainCfg, WizardInput } from "../shared/types";
import * as ask from "./ask";
import { cancelGenerate, currentGeneration, generate, generatingFor, recoverInterruptedCodegen } from "./codegen";
import { startPolling, stopPolling } from "./gpu";
import { addAI, getAI, listAIs, nextVersion, readVersions, removeAI, renameAI, saveSettings } from "./registry";
import { clearKey, keyStatus, saveKey } from "./secrets";
import { checkSetup, installEnvironment, isInstalling } from "./setup";
import { activeRun, currentRun, isBusy, markUnfinished, onRunEvent, startRun, stopAndWait, stopRun } from "./trainer";

// Lets automated UI tests use their own settings folder instead of the real one.
if (process.env.NY_USER_DATA) app.setPath("userData", process.env.NY_USER_DATA);
// Windows shows notifications under this name.
if (process.platform === "win32") app.setAppUserModelId("NeuronYard");

// One copy of the app at a time: two would each think they own the GPU, the job lock and every run's metrics.
const primary = app.requestSingleInstanceLock();
if (!primary) app.quit();
app.on("second-instance", () => {
  if (win?.isMinimized()) win.restore();
  win?.focus();
});

let win: BrowserWindow | null = null;
/** idle → waiting (stopping and saving before quitting) → final (really quitting). */
let quitPhase: "idle" | "waiting" | "final" = "idle";
const send = (channel: string, payload: unknown) => {
  if (win && !win.isDestroyed() && !win.webContents.isDestroyed()) win.webContents.send(channel, payload);
};

function createWindow() {
  win = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1100,
    minHeight: 720,
    backgroundColor: "#08090c",
    title: "NeuronYard",
    icon: join(app.getAppPath(), "build", "icon.png"),
    autoHideMenuBar: true,
    // The app draws its own title bar (it matches the page); Windows keeps its own min/max/close buttons.
    titleBarStyle: "hidden",
    titleBarOverlay: { color: "#08090c", symbolColor: "#a5abb8", height: 44 },
    webPreferences: { preload: join(__dirname, "../preload/index.js"), sandbox: false, contextIsolation: true },
  });
  if (process.env.ELECTRON_RENDERER_URL) win.loadURL(process.env.ELECTRON_RENDERER_URL);
  else win.loadFile(join(__dirname, "../renderer/index.html"));
  win.on("close", (e) => {
    if (quitPhase === "final") return;
    if (quitPhase === "waiting") {
      // Already saving before quitting: closing again must not cut that short.
      e.preventDefault();
      win?.focus();
      return;
    }
    const training = activeRun();
    const generating = generatingFor();
    if (!training && !generating && !isInstalling()) return;
    e.preventDefault();
    void confirmQuit(!!training && !training.smoke, !!generating);
  });
  win.on("closed", () => {
    win = null;
    stopPolling();
  });
  startPolling((s) => send("gpu:stats", s));
}

/** Closing while something runs: ask, then stop it properly (so training saves) before quitting. */
async function confirmQuit(training: boolean, generating: boolean) {
  const what = training ? "A training run is in progress." : generating ? "Claude is writing code." : "The Python setup is installing.";
  const detail = training
    ? "NeuronYard will stop it and save a checkpoint first, so you can resume it later. This can take a few seconds."
    : "Quitting now cancels it.";
  const r = await dialog.showMessageBox(win!, {
    type: "question",
    buttons: [training ? "Stop, save and quit" : "Quit", "Keep running"],
    defaultId: 1,
    cancelId: 1,
    title: "Quit NeuronYard?",
    message: what,
    detail,
  });
  if (r.response !== 0 || quitPhase !== "idle") return;
  quitPhase = "waiting";
  win?.setTitle("NeuronYard: saving and quitting…");
  send("app:quitting", null);
  try {
    if (generating) await cancelGenerate();
    await stopAndWait(90_000);
  } finally {
    ask.close();
    quitPhase = "final";
    app.quit();
  }
}

/** Notifications are kept referenced so their click handlers keep working. */
const shown: Notification[] = [];
function notify(title: string, body: string) {
  if (!Notification.isSupported() || (win?.isFocused() ?? false)) return;
  const n = new Notification({ title, body, icon: join(app.getAppPath(), "build", "icon.png") });
  n.on("click", () => {
    win?.show();
    win?.focus();
  });
  shown.push(n);
  if (shown.length > 5) shown.shift();
  n.show();
}

/** A run that ends while the window is in the background gets a notification. */
const reported = new Set<string>(); // runs whose end was already announced
onRunEvent((runId, event) => {
  send("train:event", { runId, event });
  const run = currentRun();
  if (!run || run.smoke || run.runId !== runId || quitPhase !== "idle") return;
  const name = () => {
    try {
      return getAI(run.aiId).settings?.name ?? "Your AI";
    } catch {
      return "Your AI";
    }
  };
  if (event.type === "done" || event.type === "error") {
    reported.add(runId);
    if (event.type === "error") notify(`${name()} V${run.version} failed`, event.message.slice(0, 180));
    else notify(`${name()} V${run.version} ${event.status === "stopped" ? "stopped" : "finished training"}`, "Open NeuronYard to see how it compares with the last version.");
  } else if (event.type === "exit" && !reported.has(runId)) {
    // The harness died without saying why (killed, crashed hard).
    if (event.code !== 0 && !run.stopping) notify(`${name()} V${run.version} stopped unexpectedly`, "Open NeuronYard to see the log.");
  }
});

/** One job at a time: training, code generation (which runs smoke tests) and setup all use the GPU or the venv. */
function assertIdle(doing: string) {
  if (isInstalling()) throw new Error(`The Python setup is still installing. Wait for it to finish before ${doing}.`);
  const gen = generatingFor();
  if (gen) throw new Error(`Claude is writing code for ${nameOf(gen)}. Wait for it (or cancel it) before ${doing}.`);
  const run = activeRun();
  if (run) throw new Error(`${run.smoke ? "A smoke test" : "A training run"} is in progress. Stop it before ${doing}.`);
}

function nameOf(aiId: string) {
  try {
    return getAI(aiId).settings?.name ?? "another AI";
  } catch {
    return "another AI";
  }
}

/**
 * On start, versions still marked "training" were cut off when the app closed: mark them stopped or failed.
 * Code generation cut off the same way gets its last working ai.py back.
 */
function markInterruptedRuns() {
  for (const ai of listAIs()) {
    try {
      recoverInterruptedCodegen(ai.dir);
    } catch {
      /* leave it */
    }
    for (const v of ai.settings ? readVersions(ai.dir) : []) {
      if (v.metrics?.status === "training") markUnfinished(ai.dir, v.version, [], "The app closed while this version was training.");
    }
  }
}

// ---------------------------------------------------------------- setup
ipcMain.handle("setup:check", () => checkSetup());
ipcMain.handle("setup:install", async () => {
  if (activeRun() || generatingFor()) throw new Error("Stop the training run or code generation before reinstalling Python packages.");
  let ok = false;
  try {
    ok = await installEnvironment((line) => send("setup:line", line));
    return ok;
  } finally {
    // Also reaches a window that was reloaded mid-install and lost the call's promise.
    send("setup:done", ok);
  }
});
ipcMain.handle("setup:installing", () => isInstalling());

// ---------------------------------------------------------------- AIs
ipcMain.handle("ais:list", () => listAIs());
ipcMain.handle("ais:get", (_e, id: string) => getAI(id));
ipcMain.handle("ais:remove", (_e, id: string) => {
  const run = activeRun();
  if ((run && getAI(id).dir === run.dir) || generatingFor() === id) throw new Error("This AI is busy. Stop its training or code generation first.");
  removeAI(id);
});
ipcMain.handle("ais:rename", (_e, id: string, name: string) => renameAI(id, name));
ipcMain.handle("ais:openFolder", (_e, id: string) => shell.openPath(getAI(id).dir));
ipcMain.handle("ais:readCode", (_e, id: string) => {
  const p = join(getAI(id).dir, "ai.py");
  return existsSync(p) ? readFileSync(p, "utf8") : "";
});

/** Windows refuses these as file or folder names. */
const RESERVED = /^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$/i;

/** A folder name made from the AI's name. */
function folderName(name: string): string {
  let n = (name || "My AI").replace(/[<>:"/\\|?*\u0000-\u001f]+/g, "_").trim().replace(/[. ]+$/, "");
  if (!n || /^\.+$/.test(n)) n = "My AI";
  if (RESERVED.test(n)) n = `${n}_`;
  return n.slice(0, 80);
}

/** Documents is often synced by OneDrive, which fights with multi-GB checkpoints; prefer the home folder then. */
function aisRoot(): string {
  const docs = app.getPath("documents");
  return /onedrive/i.test(docs) ? join(homedir(), "NeuronYard") : join(docs, "NeuronYard");
}

ipcMain.handle("ais:defaultFolder", (_e, name: string) => join(aisRoot(), folderName(name)));

/** Why a folder can't hold a new AI, or null if it can. */
function folderProblem(dir: string): string | null {
  if (!dir?.trim()) return "Pick a folder for the AI.";
  // A relative path would mean different places to Node and to Python (which runs from the app's python folder).
  if (!isAbsolute(dir) || /^[a-z]:(?![\\/])/i.test(dir)) return "Use a full folder path, like C:\\Users\\you\\NeuronYard\\My AI.";
  if (existsSync(join(dir, "neuronyard.json"))) return "That folder already holds an AI. Pick another folder.";
  try {
    if (existsSync(dir) && readdirSync(dir).length > 0) return "That folder isn't empty. Pick an empty or new folder.";
  } catch {
    return "That path isn't a folder NeuronYard can use.";
  }
  if (listAIs().some((a) => resolve(a.dir).toLowerCase() === resolve(dir).toLowerCase())) return "Another AI already uses that folder.";
  return null;
}
ipcMain.handle("ais:checkFolder", (_e, dir: string) => folderProblem(dir));

ipcMain.handle("ais:addExisting", async () => {
  const r = await dialog.showOpenDialog(win!, { title: "Open an AI folder", properties: ["openDirectory"] });
  if (r.canceled || !r.filePaths[0]) return null;
  if (!existsSync(join(r.filePaths[0], "neuronyard.json"))) throw new Error("That folder has no neuronyard.json, so it isn't a NeuronYard AI.");
  return addAI(r.filePaths[0]);
});

ipcMain.handle("dialog:pick", async (_e, opts: { folder: boolean; defaultPath?: string; title?: string }) => {
  const r = await dialog.showOpenDialog(win!, {
    title: opts.title,
    defaultPath: opts.defaultPath,
    properties: opts.folder ? ["openDirectory", "createDirectory"] : ["openFile"],
    filters: opts.folder ? undefined : [{ name: "Data", extensions: ["txt", "md", "jsonl", "json", "csv", "tsv", "log"] }, { name: "All files", extensions: ["*"] }],
  });
  return r.canceled ? null : r.filePaths[0] ?? null;
});

// ---------------------------------------------------------------- code generation
const codegenEmitter = (aiId: string) => (event: CodegenEvent) => send("codegen:event", { aiId, event });

function runCodegen(aiId: string, change?: string) {
  assertIdle("generating code");
  const ai = getAI(aiId);
  if (!ai.settings) throw new Error(ai.error ?? "This AI has no settings.");
  ask.close(); // its model would compete with the smoke test for GPU memory
  const emit = codegenEmitter(aiId);
  generate(aiId, ai.dir, ai.settings, emit, change).catch((e: unknown) =>
    emit({ type: "failed", error: e instanceof Error ? e.message : String(e) }),
  );
}

ipcMain.handle("create:start", (_e, input: WizardInput) => {
  // Check everything before writing anything, so a refusal leaves no half-made AI behind.
  assertIdle("creating an AI");
  if (!input.name?.trim()) throw new Error("Give the AI a name.");
  const problem = folderProblem(input.folder);
  const dir = resolve(input.folder.trim());
  if (problem) throw new Error(problem);
  const settings: AISettings = {
    name: input.name.trim(),
    kind: input.kind,
    approach: input.kind === "chatbot" ? input.approach : undefined,
    description: input.description.trim() || undefined,
    instructions: input.instructions.trim() || undefined,
    created_at: new Date().toISOString(),
    hardware: input.hardware,
    cfg: { data: input.data, model: input.model, train: { ...input.train, init_from: null } },
  };
  saveSettings(dir, settings);
  const aiId = addAI(dir);
  runCodegen(aiId);
  return aiId;
});
ipcMain.handle("codegen:regenerate", (_e, aiId: string, change?: string) => runCodegen(aiId, change || undefined));
ipcMain.handle("codegen:cancel", () => cancelGenerate());
ipcMain.handle("codegen:current", () => currentGeneration());

// ---------------------------------------------------------------- training
interface TrainRequest {
  resume?: boolean;
  train?: Partial<TrainCfg>;
  data?: DataSource;
  model?: Record<string, unknown>;
}

ipcMain.handle("train:start", (_e, aiId: string, req: TrainRequest = {}) => {
  assertIdle("starting another run");
  const ai = getAI(aiId);
  if (!ai.settings) throw new Error(ai.error ?? "This AI has no settings.");
  if (!ai.hasCode) throw new Error("This AI has no ai.py yet. Generate its code first.");
  const last = ai.versions[ai.versions.length - 1];
  if (req.resume && !last?.resumable) throw new Error("There's no saved checkpoint to resume from. Train a new version instead.");
  const version = req.resume && last ? last.version : nextVersion(ai.dir);
  if (!req.resume) {
    const s = ai.settings;
    const next: AISettings = {
      ...s,
      cfg: {
        data: req.data ?? s.cfg.data,
        model: { ...s.cfg.model, ...(req.model ?? {}) },
        train: { ...s.cfg.train, ...(req.train ?? {}) },
      },
    };
    saveSettings(ai.dir, next);
  }
  ask.close(); // free the chat model's GPU memory for training
  const { runId } = startRun({ aiId, dir: ai.dir, version, resume: req.resume });
  return { runId, version };
});
ipcMain.handle("train:stop", () => stopRun());
ipcMain.handle("train:current", () => currentRun());

// ---------------------------------------------------------------- ask
ipcMain.handle("ask", (_e, aiId: string, version: number, prompt: string) => {
  if (activeRun() || generatingFor()) throw new Error("Chat is paused while training or a smoke test uses the GPU. Try again when it finishes.");
  return ask.ask(getAI(aiId).dir, version, prompt);
});
ipcMain.handle("ask:close", () => ask.close());

// ---------------------------------------------------------------- API key
ipcMain.handle("key:status", () => keyStatus());
ipcMain.handle("key:save", (_e, key: string) => saveKey(String(key ?? "").trim()));
ipcMain.handle("key:clear", () => clearKey());

app.whenReady().then(() => {
  if (!primary) return;
  try {
    markInterruptedRuns();
  } catch {
    /* never block start-up */
  }
  createWindow();
});
app.on("window-all-closed", () => {
  // confirmQuit is still stopping and saving; it quits when that's done.
  if (quitPhase === "waiting") return;
  // Nothing was running when the window closed (the close handler asks otherwise); ask once, never force.
  if (activeRun() && !currentRun()?.stopping) stopRun();
  ask.close();
  app.quit();
});
