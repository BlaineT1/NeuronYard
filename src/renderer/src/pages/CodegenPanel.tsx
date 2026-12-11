import { ArrowLeft, Check, CheckCircle2, CircleStop, KeyRound, Play, RotateCcw, SquareTerminal, Wand2, X, XCircle } from "lucide-react";
import { Terminal } from "../components/Terminal";
import { ErrorBox } from "../components/ui";
import type { CodegenView } from "../store";

const STAGES = ["Plan", "Write ai.py", "Smoke test on your GPU", "Ready"];

function stageOf(view: CodegenView) {
  if (view.result) return 3;
  const s = view.status;
  if (/smoke test/i.test(s)) return 2;
  if (/writing|fixing/i.test(s)) return 1;
  return 0;
}

/** Live view of Claude writing ai.py and the smoke tests that check it. */
export function CodegenPanel({ view, name, hasCode, onTrain, onRetry, onCancel, onDismiss, onOpenSettings }: {
  view: CodegenView;
  name: string;
  hasCode: boolean; // the AI still has working code (a change failed or was cancelled)
  onTrain: () => void;
  onRetry: () => void;
  onCancel: () => void;
  onDismiss: () => void;
  onOpenSettings: () => void;
}) {
  const stage = stageOf(view);
  const cancelled = !!view.cancelled;
  // Only the retry loop's final failure means the code itself kept failing; other errors (API, refusals, busy) happen before that.
  const smokeFailed = !!view.error && /still failed after \d+ attempts/.test(view.error);
  const heading = cancelled
    ? "Code generation was cancelled"
    : view.error
      ? hasCode
        ? `The change to ${name}'s code didn't work`
        : `${name}'s code isn't working yet`
      : view.result
        ? `${name} is ready to train`
        : `Claude is writing ${name}'s code`;
  const sub = view.running
    ? view.status
    : cancelled
      ? hasCode
        ? "The previous ai.py is unchanged."
        : "Nothing was kept. Generate again when you're ready."
      : view.needsKey
        ? "Claude needs an API key to write the code."
        : view.error
          ? hasCode
            ? view.restored
              ? "Your previous working ai.py was put back, so existing versions are safe. The details are below."
              : smokeFailed
                ? "Check the AI's folder: the previous ai.py couldn't be put back automatically. The details are below."
                : "Your ai.py wasn't changed. The details are below."
            : smokeFailed
              ? "The smoke test kept failing. The details are below."
              : "It didn't start. The details are below."
          : "ai.py passed a smoke test on your GPU.";
  const attempt = /Attempt (\d+)|Smoke test (\d+)/.exec(view.status);
  return (
    <div className="codegen">
      <section className={`hero codegen-hero ${view.running ? "is-live" : ""} ${view.error && !cancelled ? "is-failed" : ""}`}>
        <span className={`codegen-orb ${view.running ? "spin" : ""}`}>
          {view.error ? <XCircle size={26} /> : view.result ? <CheckCircle2 size={26} /> : <Wand2 size={24} />}
        </span>
        <div className="hero-main">
          <div className="eyebrow">Code generation</div>
          <h2>{heading}</h2>
          <p className="muted">{sub}</p>
          <ol className="stepper">
            {STAGES.map((st, i) => {
              const state = view.error ? (i < stage ? "done" : i === stage ? "fail" : "") : i < stage || view.result ? "done" : i === stage ? "now" : "";
              return (
                <li key={st} className={state}>
                  <span className="stepper-dot">{state === "done" ? <Check size={10} strokeWidth={3} /> : state === "fail" ? <X size={10} strokeWidth={3} /> : null}</span>
                  {st}
                  {i === stage && attempt && view.running && Number(attempt[1] ?? attempt[2]) > 1 ? ` (try ${attempt[1] ?? attempt[2]})` : ""}
                </li>
              );
            })}
          </ol>
        </div>
        <div className="hero-actions">
          {view.result && <button className="btn primary lg" onClick={onTrain}><Play size={14} fill="currentColor" /> Train V1</button>}
          {view.running && <button className="btn" onClick={onCancel} title="Stop Claude and the smoke test; your current code is kept"><CircleStop size={14} /> Cancel</button>}
          {view.error && view.needsKey && <button className="btn primary" onClick={onOpenSettings}><KeyRound size={14} /> Add an API key</button>}
          {view.error && <button className={view.needsKey ? "btn" : "btn primary"} onClick={onRetry} title={view.change ? "Try the same change again" : undefined}><RotateCcw size={14} /> Try again</button>}
          {view.error && hasCode && <button className="btn ghost" onClick={onDismiss}><ArrowLeft size={14} /> Back to versions</button>}
        </div>
      </section>

      {view.result?.notes && (
        <div className="alert good">
          <CheckCircle2 size={16} className="alert-icon" />
          <div className="grow">
            <b>Notes from Claude{view.result.attempts > 1 ? ` (passed on attempt ${view.result.attempts})` : ""}</b>
            <div className="notes">{view.result.notes}</div>
          </div>
        </div>
      )}
      {view.error && !cancelled && <ErrorBox title={view.change ? `Change: “${view.change.slice(0, 80)}”. Last error:` : "Last error:"} text={view.error} />}

      <section className="term-card">
        <header className="term-head">
          <SquareTerminal size={14} />
          <span>Claude</span>
          <span className="term-path mono">thinking, ai.py and smoke test output</span>
          <span className="grow" />
          {view.running ? <span className="term-live"><i className="pulse" /> streaming</span> : <span className="muted-2 small">finished</span>}
        </header>
        <Terminal chunks={view.chunks} className="tall" />
      </section>
    </div>
  );
}
