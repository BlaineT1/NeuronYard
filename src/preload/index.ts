import { contextBridge, ipcRenderer, IpcRendererEvent } from "electron";
import type {
  AIEntry,
  ApiKeyStatus,
  CodegenEvent,
  DataSource,
  GpuStats,
  HarnessEvent,
  RunState,
  SetupStatus,
  TrainCfg,
  WizardInput,
} from "../shared/types";

function listen<T>(channel: string, cb: (payload: T) => void) {
  const h = (_e: IpcRendererEvent, payload: T) => cb(payload);
  ipcRenderer.on(channel, h);
  return () => {
    ipcRenderer.removeListener(channel, h);
  };
}

const api = {
  checkSetup: (): Promise<SetupStatus> => ipcRenderer.invoke("setup:check"),
  installSetup: (): Promise<boolean> => ipcRenderer.invoke("setup:install"),
  onSetupLine: (cb: (line: string) => void) => listen("setup:line", cb),
  isInstalling: (): Promise<boolean> => ipcRenderer.invoke("setup:installing"),
  onSetupDone: (cb: (ok: boolean) => void) => listen("setup:done", cb),

  listAIs: (): Promise<AIEntry[]> => ipcRenderer.invoke("ais:list"),
  getAI: (id: string): Promise<AIEntry> => ipcRenderer.invoke("ais:get", id),
  removeAI: (id: string): Promise<void> => ipcRenderer.invoke("ais:remove", id),
  renameAI: (id: string, name: string): Promise<void> => ipcRenderer.invoke("ais:rename", id, name),
  checkFolder: (dir: string): Promise<string | null> => ipcRenderer.invoke("ais:checkFolder", dir),
  openFolder: (id: string): Promise<string> => ipcRenderer.invoke("ais:openFolder", id),
  readCode: (id: string): Promise<string> => ipcRenderer.invoke("ais:readCode", id),
  defaultFolder: (name: string): Promise<string> => ipcRenderer.invoke("ais:defaultFolder", name),
  addExisting: (): Promise<string | null> => ipcRenderer.invoke("ais:addExisting"),
  pick: (opts: { folder: boolean; defaultPath?: string; title?: string }): Promise<string | null> => ipcRenderer.invoke("dialog:pick", opts),

  createAI: (input: WizardInput): Promise<string> => ipcRenderer.invoke("create:start", input),
  regenerate: (aiId: string, change?: string): Promise<void> => ipcRenderer.invoke("codegen:regenerate", aiId, change),
  cancelCodegen: (): Promise<void> => ipcRenderer.invoke("codegen:cancel"),
  currentCodegen: (): Promise<{ aiId: string; change?: string } | null> => ipcRenderer.invoke("codegen:current"),
  onCodegen: (cb: (p: { aiId: string; event: CodegenEvent }) => void) => listen("codegen:event", cb),

  startTraining: (
    aiId: string,
    req?: { resume?: boolean; train?: Partial<TrainCfg>; data?: DataSource; model?: Record<string, unknown> },
  ): Promise<{ runId: string; version: number }> => ipcRenderer.invoke("train:start", aiId, req),
  stopTraining: (): Promise<{ stopping: boolean; forced: boolean }> => ipcRenderer.invoke("train:stop"),
  currentRun: (): Promise<RunState | null> => ipcRenderer.invoke("train:current"),
  onTrainEvent: (cb: (p: { runId: string; event: HarnessEvent }) => void) => listen("train:event", cb),
  onGpuStats: (cb: (s: GpuStats) => void) => listen("gpu:stats", cb),
  onQuitting: (cb: () => void) => listen("app:quitting", cb),

  ask: (aiId: string, version: number, prompt: string): Promise<string> => ipcRenderer.invoke("ask", aiId, version, prompt),
  closeAsk: (): Promise<void> => ipcRenderer.invoke("ask:close"),

  keyStatus: (): Promise<ApiKeyStatus> => ipcRenderer.invoke("key:status"),
  saveKey: (key: string): Promise<void> => ipcRenderer.invoke("key:save", key),
  clearKey: (): Promise<void> => ipcRenderer.invoke("key:clear"),
};

export type NeuronYardApi = typeof api;
contextBridge.exposeInMainWorld("ny", api);
