import { useRef, useState } from "react";
import { Play, RotateCcw, X } from "lucide-react";
import type { AIEntry, DataSource, TrainCfg } from "../../../shared/types";
import { DataPicker } from "../components/DataPicker";
import { KindIcon, Switch, useDialog } from "../components/ui";

const posInt = (v: number) => Number.isInteger(v) && v >= 1;
/** Number inputs: empty while typing becomes 0, which the checks below reject. */
const num = (v: string) => (v === "" ? 0 : Number(v));

export interface TrainRequest {
  resume?: boolean;
  train?: Partial<TrainCfg>;
  data?: DataSource;
}

export function TrainNextDialog({ ai, onClose, onStart }: { ai: AIEntry; onClose: () => void; onStart: (r: TrainRequest) => void }) {
  const s = ai.settings!;
  const last = ai.versions[ai.versions.length - 1];
  const lastDone = [...ai.versions].reverse().find((v) => v.metrics?.status === "done");
  const next = (last?.version ?? 0) + 1;
  const [steps, setSteps] = useState(s.cfg.train.steps);
  const [lr, setLr] = useState(String(s.cfg.train.lr));
  const [bs, setBs] = useState(s.cfg.train.batch_size);
  const [evalEvery, setEvalEvery] = useState(s.cfg.train.eval_every ?? Math.max(50, Math.round(s.cfg.train.steps / 10)));
  const [data, setData] = useState<DataSource>(s.cfg.data);
  const [continueFrom, setContinueFrom] = useState<boolean>(!!lastDone);
  const canResume = !!last?.resumable;
  const box = useRef<HTMLDivElement>(null);
  useDialog(box, onClose);

  const lrNum = Number(lr);
  const problems = [
    !posInt(steps) && "Steps must be a whole number of at least 1.",
    !(Number.isFinite(lrNum) && lrNum > 0 && lrNum < 1) && "Learning rate must be a number between 0 and 1, like 0.001 or 3e-4.",
    !posInt(bs) && "Batch size must be a whole number of at least 1.",
    !posInt(evalEvery) && "Evaluate every must be a whole number of at least 1.",
    (data.source === "local" ? !data.path.trim() : !data.id.trim()) && "Pick the data to train on.",
  ].filter((p): p is string => !!p);

  const start = () =>
    onStart({
      train: {
        steps,
        lr: Number(lr),
        batch_size: bs,
        eval_every: evalEvery,
        init_from: continueFrom && lastDone ? lastDone.version : null,
      },
      data,
    });

  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true" aria-label={`Train ${s.name} V${next}`} ref={box} tabIndex={-1}>
        <header className="modal-head">
          <KindIcon kind={s.kind} size={40} />
          <div className="grow min0">
            <h2>Train {s.name} <span className="grad-text">V{next}</span></h2>
            <p className="muted small">Same ai.py, new run. Change the settings or data if you like.</p>
          </div>
          <button className="btn ghost icon" onClick={onClose} title="Close (Esc)" aria-label="Close"><X size={17} /></button>
        </header>
        <div className="modal-body">
          {canResume && (
            <div className="alert warn">
              <RotateCcw size={16} className="alert-icon" />
              <div className="grow">V{last.version} stopped at step {last.metrics?.steps_done ?? "?"} of {last.metrics?.total_steps ?? "?"}, and a checkpoint was saved.</div>
              <button className="btn sm" onClick={() => onStart({ resume: true })}>Resume V{last.version}</button>
            </div>
          )}
          <div className="field">
            <span className="label">Training</span>
            <div className="form-grid">
              <label>
                Steps
                <input className="mono" type="number" min={1} step={1} value={steps || ""} aria-invalid={!posInt(steps)} onChange={(e) => setSteps(num(e.target.value))} />
              </label>
              <label>
                Learning rate
                <input className="mono" value={lr} aria-invalid={!(lrNum > 0 && lrNum < 1)} onChange={(e) => setLr(e.target.value)} />
              </label>
              <label>
                Batch size
                <input className="mono" type="number" min={1} step={1} value={bs || ""} aria-invalid={!posInt(bs)} onChange={(e) => setBs(num(e.target.value))} />
              </label>
              <label>
                Evaluate every
                <input className="mono" type="number" min={1} step={1} value={evalEvery || ""} aria-invalid={!posInt(evalEvery)} onChange={(e) => setEvalEvery(num(e.target.value))} />
              </label>
            </div>
          </div>
          {problems.length > 0 && (
            <div className="alert warn" role="alert">
              <div className="grow">{problems.map((p) => <div key={p}>{p}</div>)}</div>
            </div>
          )}
          <div className="field">
            <span className="label">Data</span>
            <DataPicker kind={s.kind} value={data} onChange={setData} />
          </div>
          <div className="switch-box">
            <Switch
              checked={continueFrom}
              disabled={!lastDone}
              onChange={setContinueFrom}
              label={lastDone ? <>Start from <b>V{lastDone.version}</b>'s weights, keeping what it learned</> : "Start from an earlier version's weights (none finished yet)"}
            />
            <p className="hint">Off, V{next} starts from fresh weights. To change the model itself, use “Change with Claude” on the Code tab.</p>
          </div>
        </div>
        <footer className="modal-foot">
          <button className="btn ghost" onClick={onClose}>Cancel</button>
          <div className="grow" />
          <button className="btn primary" disabled={problems.length > 0} onClick={start}>
            <Play size={13} fill="currentColor" /> Start V{next}
          </button>
        </footer>
      </div>
    </div>
  );
}
