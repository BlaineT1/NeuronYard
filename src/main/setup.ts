// First-run check of the Python environment, and the one-click installer.
import { spawn } from "node:child_process";
import { totalmem } from "node:os";
import { join } from "node:path";
import type { SetupStatus } from "../shared/types";
import { hasVenv, pythonDir, runPython, venvDir, venvPython } from "./python";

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
  const code = await py.done;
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
    const p = spawn(cmd, args, { cwd: pythonDir(), windowsHide: true, env: { ...process.env, PYTHONIOENCODING: "utf-8" } });
    const split = (c: Buffer) => c.toString("utf8").split(/\r?\n/).filter((l) => l.trim()).forEach(onLine);
    p.stdout.on("data", split);
    p.stderr.on("data", split);
    p.on("error", (e) => {
      onLine(`Could not run ${cmd}: ${e.message}`);
      resolve(-1);
    });
    p.on("close", resolve);
  });
}

/** Create .venv and install PyTorch (CUDA build) plus the other libraries. */
export async function installEnvironment(onLine: (l: string) => void): Promise<boolean> {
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
}
