import { app, BrowserWindow, dialog, ipcMain, shell } from "electron";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { AISettings, CodegenEvent, DataSource, TrainCfg, WizardInput } from "../shared/types";
import * as ask from "./ask";
import { generate } from "./codegen";
import { startPolling, stopPolling } from "./gpu";
import { addAI, getAI, listAIs, nextVersion, removeAI, saveSettings } from "./registry";
import { clearKey, keyStatus, saveKey } from "./secrets";
import { checkSetup, installEnvironment } from "./setup";
import { currentRun, isBusy, onRunEvent, startRun, stopRun } from "./trainer";

// Lets automated UI tests use their own settings folder instead of the real one.
if (process.env.NY_USER_DATA) app.setPath("userData", process.env.NY_USER_DATA);

let win: BrowserWindow | null = null;
const send = (channel: string, payload: unknown) => win?.webContents.send(channel, payload);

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
  win.on("closed", () => {
    win = null;
    stopPolling();
  });
  startPolling((s) => send("gpu:stats", s));
}

onRunEvent((runId, event) => send("train:event", { runId, event }));

// ---------------------------------------------------------------- setup
ipcMain.handle("setup:check", () => checkSetup());
ipcMain.handle("setup:install", () => installEnvironment((line) => send("setup:line", line)));

// ---------------------------------------------------------------- AIs
ipcMain.handle("ais:list", () => listAIs());
ipcMain.handle("ais:get", (_e, id: string) => getAI(id));
ipcMain.handle("ais:remove", (_e, id: string) => removeAI(id));
ipcMain.handle("ais:openFolder", (_e, id: string) => shell.openPath(getAI(id).dir));
ipcMain.handle("ais:readCode", (_e, id: string) => {
  const p = join(getAI(id).dir, "ai.py");
  return existsSync(p) ? readFileSync(p, "utf8") : "";
});
ipcMain.handle("ais:defaultFolder", (_e, name: string) =>
  join(app.getPath("documents"), "NeuronYard", (name || "My AI").replace(/[<>:"/\\|?*]+/g, "_").trim()),
);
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
    filters: opts.folder ? undefined : [{ name: "Data", extensions: ["txt", "md", "jsonl", "json", "csv", "log"] }, { name: "All files", extensions: ["*"] }],
  });
  return r.canceled ? null : r.filePaths[0] ?? null;
});

// ---------------------------------------------------------------- code generation
const codegenEmitter = (aiId: string) => (event: CodegenEvent) => send("codegen:event", { aiId, event });

function runCodegen(aiId: string, change?: string) {
  if (isBusy()) throw new Error("A training job is running. Stop it before generating code.");
  const ai = getAI(aiId);
  if (!ai.settings) throw new Error(ai.error ?? "This AI has no settings.");
  const emit = codegenEmitter(aiId);
  generate(aiId, ai.dir, ai.settings, emit, change).catch((e: unknown) =>
    emit({ type: "failed", error: e instanceof Error ? e.message : String(e) }),
  );
}

ipcMain.handle("create:start", (_e, input: WizardInput) => {
  const dir = input.folder;
  if (existsSync(join(dir, "neuronyard.json"))) throw new Error("That folder already holds an AI. Pick another folder.");
  if (existsSync(dir) && readdirSync(dir).length > 0) throw new Error("That folder isn't empty. Pick an empty or new folder.");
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

// ---------------------------------------------------------------- training
interface TrainRequest {
  resume?: boolean;
  train?: Partial<TrainCfg>;
  data?: DataSource;
  model?: Record<string, unknown>;
}

ipcMain.handle("train:start", (_e, aiId: string, req: TrainRequest = {}) => {
  const ai = getAI(aiId);
  if (!ai.settings) throw new Error(ai.error ?? "This AI has no settings.");
  if (!ai.hasCode) throw new Error("This AI has no ai.py yet. Generate its code first.");
  const last = ai.versions[ai.versions.length - 1];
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
  const { runId } = startRun({ aiId, dir: ai.dir, version, resume: req.resume });
  return { runId, version };
});
ipcMain.handle("train:stop", () => stopRun());
ipcMain.handle("train:current", () => currentRun());

// ---------------------------------------------------------------- ask
ipcMain.handle("ask", (_e, aiId: string, version: number, prompt: string) => ask.ask(getAI(aiId).dir, version, prompt));
ipcMain.handle("ask:close", () => ask.close());

// ---------------------------------------------------------------- API key
ipcMain.handle("key:status", () => keyStatus());
ipcMain.handle("key:save", (_e, key: string) => saveKey(key));
ipcMain.handle("key:clear", () => clearKey());

app.whenReady().then(createWindow);
app.on("window-all-closed", () => {
  stopRun();
  ask.close();
  app.quit();
});
