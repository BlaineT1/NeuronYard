// The Claude API key. It is only ever read here, in the main process, and only
// used for code generation. Order: a key saved in Settings (encrypted with the
// OS keychain via safeStorage), then the ANTHROPIC_API_KEY environment variable.
import { app, safeStorage } from "electron";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ApiKeyStatus } from "../shared/types";

const file = () => join(app.getPath("userData"), "api-key.bin");

export function savedKey(): string | null {
  if (!existsSync(file()) || !safeStorage.isEncryptionAvailable()) return null;
  try {
    return safeStorage.decryptString(readFileSync(file()));
  } catch {
    return null;
  }
}

export function saveKey(key: string) {
  if (!safeStorage.isEncryptionAvailable()) throw new Error("This system can't encrypt the key, so it can't be saved. Set ANTHROPIC_API_KEY instead.");
  writeFileSync(file(), safeStorage.encryptString(key.trim()));
}

export function clearKey() {
  rmSync(file(), { force: true });
}

export function keyStatus(): ApiKeyStatus {
  if (savedKey()) return { source: "saved" };
  if (process.env.ANTHROPIC_API_KEY) return { source: "env" };
  return { source: "none" };
}
