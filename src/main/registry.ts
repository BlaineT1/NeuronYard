// The list of AIs the user has made. Only folder paths are stored here; each
// AI's settings and versions live in its own folder, so a folder can be moved
// to another machine and re-added.
import { app } from "electron";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import type { AIEntry, AISettings, Sample, VersionInfo, VersionMetrics } from "../shared/types";

interface Stored {
  ais: { id: string; dir: string }[];
}

const file = () => join(app.getPath("userData"), "registry.json");

const backup = () => file() + ".bak";

function parseStore(path: string): Stored | null {
  try {
    const s = JSON.parse(readFileSync(path, "utf8")) as Stored;
    return Array.isArray(s?.ais) ? s : null;
  } catch {
    return null;
  }
}

function readStore(): Stored {
  if (!existsSync(file())) return parseStore(backup()) ?? { ais: [] };
  const s = parseStore(file());
  if (s) return s;
  // Unreadable (for example cut short by a crash): keep it for inspection and fall back to the last good copy.
  try {
    copyFileSync(file(), file().replace(/\.json$/, `.corrupt-${Date.now()}.json`));
  } catch {
    /* ignore */
  }
  const restored = parseStore(backup()) ?? { ais: [] };
  writeJson(file(), restored);
  return restored;
}

function writeStore(s: Stored) {
  mkdirSync(app.getPath("userData"), { recursive: true });
  if (parseStore(file())) {
    try {
      copyFileSync(file(), backup());
    } catch {
      /* ignore */
    }
  }
  writeJson(file(), s);
}

/** Write JSON atomically (temp file + rename), retrying when a sync client such as OneDrive holds the file. */
export function writeJson(path: string, value: unknown) {
  const tmp = `${path}.${process.pid}.tmp`;
  writeFileSync(tmp, JSON.stringify(value, sanitize, 2));
  for (let i = 0; ; i++) {
    try {
      renameSync(tmp, path);
      return;
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code;
      if (i < 5 && (code === "EPERM" || code === "EBUSY" || code === "EACCES")) {
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50 * (i + 1));
        continue;
      }
      // Last resort: write in place rather than lose the data.
      writeFileSync(path, JSON.stringify(value, sanitize, 2));
      try {
        unlinkSync(tmp);
      } catch {
        /* ignore */
      }
      return;
    }
  }
}

/** JSON can't hold NaN or Infinity; store them as null. */
const sanitize = (_k: string, v: unknown) => (typeof v === "number" && !Number.isFinite(v) ? null : v);

function readJson<T>(path: string): T | null {
  try {
    // Strip a byte-order mark (Notepad and Excel add one); Python reads those files fine too.
    return JSON.parse(readFileSync(path, "utf8").replace(/^\uFEFF/, "")) as T;
  } catch {
    return null;
  }
}

export function readVersions(dir: string): VersionInfo[] {
  const vdir = join(dir, "versions");
  if (!existsSync(vdir)) return [];
  return readdirSync(vdir)
    .map((n) => /^v(\d+)$/.exec(n))
    .filter((m): m is RegExpExecArray => !!m)
    .map((m) => {
      const v = Number(m[1]);
      const metrics = readJson<VersionMetrics>(join(vdir, m[0], "metrics.json"));
      return {
        version: v,
        metrics,
        samples: readJson<Sample[]>(join(vdir, m[0], "samples.json")) ?? [],
        // A checkpoint on disk, unless the harness said it can't be used (for example ai.py changed since).
        resumable: existsSync(join(vdir, m[0], "trainer_state.pt")) && metrics?.resumable !== false,
      };
    })
    .sort((a, b) => a.version - b.version);
}

export function loadEntry(id: string, dir: string): AIEntry {
  const settings = readJson<AISettings>(join(dir, "neuronyard.json"));
  return {
    id,
    dir,
    settings,
    versions: settings ? readVersions(dir) : [],
    hasCode: existsSync(join(dir, "ai.py")),
    error: settings ? undefined : existsSync(dir) ? "neuronyard.json is missing or unreadable" : "Folder not found",
  };
}

export function listAIs(): AIEntry[] {
  return readStore().ais.map((a) => loadEntry(a.id, a.dir));
}

export function getAI(id: string): AIEntry {
  const a = readStore().ais.find((x) => x.id === id);
  if (!a) throw new Error(`Unknown AI ${id}`);
  return loadEntry(a.id, a.dir);
}

export function addAI(dir: string): string {
  const s = readStore();
  const existing = s.ais.find((a) => a.dir.toLowerCase() === dir.toLowerCase());
  if (existing) return existing.id;
  const id = randomUUID();
  s.ais.unshift({ id, dir });
  writeStore(s);
  return id;
}

/** Forget an AI. Its folder and files stay on disk. */
export function removeAI(id: string) {
  const s = readStore();
  s.ais = s.ais.filter((a) => a.id !== id);
  writeStore(s);
}

/** Change an AI's display name. Its folder keeps its name. */
export function renameAI(id: string, name: string) {
  const ai = getAI(id);
  if (!ai.settings) throw new Error(ai.error ?? "This AI has no settings.");
  const clean = name.trim();
  if (!clean) throw new Error("Give the AI a name.");
  if (clean.length > 60) throw new Error("Keep the name under 60 characters.");
  saveSettings(ai.dir, { ...ai.settings, name: clean });
}

/** Re-read an AI's settings from disk (they may have changed since a job started). */
export function readSettings(dir: string): AISettings | null {
  return readJson<AISettings>(join(dir, "neuronyard.json"));
}

export function saveSettings(dir: string, settings: AISettings) {
  mkdirSync(dir, { recursive: true });
  writeJson(join(dir, "neuronyard.json"), settings);
}

export function nextVersion(dir: string): number {
  const vs = readVersions(dir);
  return vs.length ? vs[vs.length - 1].version + 1 : 1;
}
