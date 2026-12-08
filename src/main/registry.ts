// The list of AIs the user has made. Only folder paths are stored here; each
// AI's settings and versions live in its own folder, so a folder can be moved
// to another machine and re-added.
import { app } from "electron";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync, renameSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import type { AIEntry, AISettings, Sample, VersionInfo, VersionMetrics } from "../shared/types";

interface Stored {
  ais: { id: string; dir: string }[];
}

const file = () => join(app.getPath("userData"), "registry.json");

function readStore(): Stored {
  try {
    return JSON.parse(readFileSync(file(), "utf8")) as Stored;
  } catch {
    return { ais: [] };
  }
}

function writeStore(s: Stored) {
  mkdirSync(app.getPath("userData"), { recursive: true });
  writeFileSync(file(), JSON.stringify(s, null, 2));
}

export function writeJson(path: string, value: unknown) {
  writeFileSync(path + ".tmp", JSON.stringify(value, null, 2));
  renameSync(path + ".tmp", path);
}

function readJson<T>(path: string): T | null {
  try {
    return JSON.parse(readFileSync(path, "utf8")) as T;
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
      return {
        version: v,
        metrics: readJson<VersionMetrics>(join(vdir, m[0], "metrics.json")),
        samples: readJson<Sample[]>(join(vdir, m[0], "samples.json")) ?? [],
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

export function saveSettings(dir: string, settings: AISettings) {
  mkdirSync(dir, { recursive: true });
  writeJson(join(dir, "neuronyard.json"), settings);
}

export function nextVersion(dir: string): number {
  const vs = readVersions(dir);
  return vs.length ? vs[vs.length - 1].version + 1 : 1;
}
