// First-run check of the Python environment, and the one-click installer.
import { spawn } from "node:child_process";
import { totalmem } from "node:os";
import { join } from "node:path";
import type { SetupStatus } from "../shared/types";
import { childEnv, hasVenv, killTree, lineSplitter, pythonDir, runPython, venvDir, venvPython } from "./python";

/** Importing torch and starting CUDA the first time can be slow, but not this slow. */
const CHECK_TIMEOUT_MS = 90_000;

export async function checkSetup(): Promise<SetupStatus> {
  if (!hasVenv()) return { ok: false, python: null, devices: [], error: "The Python environment (.venv) hasn't been created yet." };
  let json = "";
  const logs: string[] = [];
  const py = runPython("neuronyard.devices", [], (e) => {
    if (e.type === "log") {
      if (e.line.trim().startsWith("{")) json = e.line;
      else logs.push(e.line);
    }
  });
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    killTree(py.proc);
  }, CHECK_TIMEOUT_MS);
  const code = await py.done;
  clearTimeout(timer);
  if (timedOut) return { ok: false, python: venvPython(), devices: [], error: "Checking PyTorch and the GPU took too long. Restart the app, or reinstall the Python setup." };
  try {
    const info = JSON.parse(json) as { torch: string; cuda: string | null; devices: SetupStatus["devices"] };
    // Python can't easily read system RAM without extra packages, so the CPU's memory comes from Node.
    const ramGb = Math.round((totalmem() / 2 ** 30) * 10) / 10;
    const devices = info.devices.map((d) => (d.kind === "cpu" ? { ...d, memory_gb: d.memory_gb ?? ramGb } : d));
    return { ok: code === 0, python: venvPython(), torch: info.torch, cuda: info.cuda, devices };
  } catch {
    return { ok: false, python: venvPython(), devices: [], error: logs.slice(-6).join("\n") || "PyTorch isn't installed yet." };
  }
}

function run(cmd: string, args: string[], onLine: (l: string) => void): Promise<number | null> {
  onLine(`> ${cmd} ${args.join(" ")}`);
  return new Promise((resolve) => {
    const p = spawn(cmd, args, { cwd: pythonDir(), windowsHide: true, env: childEnv({ PYTHONIOENCODING: "utf-8" }) });
    const show = (l: string) => {
      const shown = l.includes("\r") ? l.split("\r").filter((s) => s.trim()).pop() ?? "" : l;
      if (shown.trim()) onLine(shown);
    };
    const out = lineSplitter(show);
    const err = lineSplitter(show);
    p.stdout.on("data", (c: Buffer) => out.write(c));
    p.stderr.on("data", (c: Buffer) => err.write(c));
    p.on("error", (e) => {
      onLine(`Could not run ${cmd}: ${e.message}`);
      resolve(-1);
    });
    p.on("close", (code) => {
      out.end();
      err.end();
      resolve(code);
    });
  });
}

let installing = false;

/** True while the installer is running (so nothing else uses the venv). */
export const isInstalling = () => installing;

/** Create .venv and install PyTorch (CUDA build) plus the other libraries. */
export async function installEnvironment(onLine: (l: string) => void): Promise<boolean> {
  if (installing) throw new Error("The installer is already running.");
  installing = true;
  try {
    if (!hasVenv()) {
      const base = process.platform === "win32" ? "python" : "python3";
      if ((await run(base, ["-m", "venv", venvDir()], onLine)) !== 0) {
        onLine("Couldn't create the virtual environment. Is Python 3.10+ installed and on PATH?");
        return false;
      }
    }
    const py = venvPython();
    const steps: string[][] = [
      ["-m", "pip", "install", "--upgrade", "pip"],
      ["-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"],
      ["-m", "pip", "install", "-r", join(pythonDir(), "requirements.txt")],
    ];
    for (const s of steps) {
      if ((await run(py, s, onLine)) !== 0) {
        onLine("Install step failed; see the lines above.");
        return false;
      }
    }
    onLine("Python environment ready.");
    return true;
  } finally {
    installing = false;
  }
}
