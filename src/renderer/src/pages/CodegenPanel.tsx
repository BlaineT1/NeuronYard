import { Check, CheckCircle2, Play, RotateCcw, SquareTerminal, Wand2, X, XCircle } from "lucide-react";
import { Terminal } from "../components/Terminal";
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
export function CodegenPanel({ view, name, onTrain, onRetry }: {
  view: CodegenView;
  name: string;
  onTrain: () => void;
  onRetry: () => void;
}) {
  const stage = stageOf(view);
  const attempt = /Attempt (\d+)|Smoke test (\d+)/.exec(view.status);
  return (
    <div className="codegen">
      <section className={`hero codegen-hero ${view.running ? "is-live" : ""} ${view.error ? "is-failed" : ""}`}>
        <span className={`codegen-orb ${view.running ? "spin" : ""}`}>
          {view.error ? <XCircle size={26} /> : view.result ? <CheckCircle2 size={26} /> : <Wand2 size={24} />}
        </span>
        <div className="hero-main">
          <div className="eyebrow">Code generation</div>
          <h2>{view.error ? `${name}'s code isn't working yet` : view.result ? `${name} is ready to train` : `Claude is writing ${name}'s code`}</h2>
          <p className="muted">{view.running ? view.status : view.error ? "The smoke test kept failing. The details are below." : "ai.py passed a smoke test on your GPU."}</p>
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
          {view.error && <button className="btn" onClick={onRetry}><RotateCcw size={14} /> Try again</button>}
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
      {view.error && (
        <div className="alert bad">
          <XCircle size={16} className="alert-icon" />
          <div className="grow">
            <b>Last error</b>
            <pre className="err">{view.error.slice(0, 1500)}</pre>
          </div>
        </div>
      )}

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
