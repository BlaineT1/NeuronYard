// Live device stats for the dashboard: nvidia-smi for GPUs, Node's os module for CPU/RAM.
import { execFile } from "node:child_process";
import os from "node:os";
import type { GpuStats } from "../shared/types";

let timer: NodeJS.Timeout | null = null;
let lastCpu = os.cpus();

function cpuPercent(): number {
  const now = os.cpus();
  let idle = 0;
  let total = 0;
  now.forEach((c, i) => {
    const p = lastCpu[i]?.times ?? c.times;
    const d = (k: keyof typeof c.times) => c.times[k] - p[k];
    const t = d("user") + d("nice") + d("sys") + d("idle") + d("irq");
    idle += d("idle");
    total += t;
  });
  lastCpu = now;
  return total > 0 ? Math.round(100 * (1 - idle / total)) : 0;
}

function queryGpus(): Promise<GpuStats["gpus"]> {
  return new Promise((resolve) => {
    execFile(
      "nvidia-smi",
      ["--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
      { windowsHide: true, timeout: 4000 },
      (err, stdout) => {
        if (err) return resolve([]);
        resolve(
          stdout
            .trim()
            .split(/\r?\n/)
            .filter(Boolean)
            .map((line) => {
              const [index, name, util, used, total, temp, power] = line.split(",").map((s) => s.trim());
              return {
                index: Number(index),
                name: name.replace(/^NVIDIA GeForce /, ""),
                util: Number(util),
                memUsedMb: Number(used),
                memTotalMb: Number(total),
                tempC: Number(temp),
                powerW: Number.isFinite(Number(power)) ? Number(power) : null,
              };
            }),
        );
      },
    );
  });
}

export async function readStats(): Promise<GpuStats> {
  return {
    gpus: await queryGpus(),
    cpuPercent: cpuPercent(),
    ramUsedGb: (os.totalmem() - os.freemem()) / 2 ** 30,
    ramTotalGb: os.totalmem() / 2 ** 30,
  };
}

export function startPolling(send: (s: GpuStats) => void, everyMs = 2000) {
  stopPolling();
  const tick = async () => send(await readStats());
  void tick();
  timer = setInterval(tick, everyMs);
}

export function stopPolling() {
  if (timer) clearInterval(timer);
  timer = null;
}
