// Keeps one trained version loaded in a Python process for the Ask box.
import { runPython, PyProcess } from "./python";
import type { HarnessEvent } from "../shared/types";

interface Session {
  key: string;
  py: PyProcess;
  ready: Promise<void>;
  pending: Map<number, (out: string) => void>;
  nextId: number;
}

let session: Session | null = null;

function open(dir: string, version: number): Session {
  const key = `${dir}#${version}`;
  if (session?.key === key) return session;
  close();
  let markReady!: () => void;
  let fail!: (e: Error) => void;
  const ready = new Promise<void>((res, rej) => {
    markReady = res;
    fail = rej;
  });
  const pending = new Map<number, (out: string) => void>();
  const logs: string[] = [];
  const py = runPython("neuronyard.ask", ["--ai", dir, "--version", String(version)], (e: HarnessEvent | { type: "ready" } | { type: "answer"; id: number; output: string }) => {
    if (e.type === "ready") markReady();
    else if (e.type === "answer") {
      pending.get(e.id)?.(e.output);
      pending.delete(e.id);
    } else if (e.type === "error") fail(new Error(e.message));
    else if (e.type === "log") logs.push(e.line);
  });
  py.done.then((code) => {
    fail(new Error(`The model process exited (code ${code}). ${logs.slice(-5).join(" ")}`));
    for (const [, resolve] of pending) resolve("[the model process stopped]");
    if (session?.key === key) session = null;
  });
  ready.catch(() => {}); // the error reaches whoever awaits it in ask()
  session = { key, py, ready, pending, nextId: 1 };
  return session;
}

export async function ask(dir: string, version: number, prompt: string): Promise<string> {
  const s = open(dir, version);
  await s.ready;
  const id = s.nextId++;
  return new Promise((resolve) => {
    s.pending.set(id, resolve);
    s.py.proc.stdin.write(JSON.stringify({ id, prompt }) + "\n");
  });
}

export function close() {
  if (session) {
    session.py.proc.stdin.end();
    session.py.proc.kill();
    session = null;
  }
}
