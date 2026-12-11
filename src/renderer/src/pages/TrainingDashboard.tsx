import { useEffect, useState } from "react";
import { Check, CircleStop, Cpu, Gauge, LineChart as LineIcon, MessageCircle, Play, Power, Scale, SquareTerminal, TrendingDown, X } from "lucide-react";
import type { AIEntry } from "../../../shared/types";
import { CompareTable, SampleCompare, Side, sideFromVersion } from "../components/Compare";
import { ema, Legend, LineChart } from "../components/Chart";
import { Devices } from "../components/Devices";
import { Terminal } from "../components/Terminal";
import { Card, Delta, ErrorBox, errText, ProgressRing, Sparkline, Stat, StatusBadge } from "../components/ui";
import { fmtCount, fmtDuration, fmtMetric } from "../format";
import type { RunView } from "../store";

const PHASE_LABEL: Record<string, string> = {
  starting: "Starting",
  "loading code": "Loading code",
  "loading data": "Loading data",
  "building model": "Building model",
  training: "Training",
  evaluating: "Evaluating",
  saving: "Saving",
  "testing prompts": "Testing prompts",
  done: "Done",
  stopped: "Stopped",
  failed: "Failed",
};

/** "3:40 PM", or "Tue 3:40 PM" when it isn't today. */
function finishTime(d: Date): string {
  const time = d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  const now = new Date();
  if (d.toDateString() === now.toDateString()) return time;
  const days = (d.getTime() - now.getTime()) / 86_400_000;
  return days < 6 ? `${d.toLocaleDateString(undefined, { weekday: "short" })} ${time}` : `${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })} ${time}`;
}

/** The run's stages, as shown in the stepper. Each lists the harness phases it covers. */
const STAGES: { label: string; phases: string[] }[] = [
  { label: "Prepare", phases: ["starting", "loading code", "loading data", "building model"] },
  { label: "Train", phases: ["training", "evaluating"] },
  { label: "Save", phases: ["saving"] },
  { label: "Test prompts", phases: ["testing prompts"] },
  { label: "Done", phases: ["done"] },
];

export function TrainingDashboard({ run, ai, onAsk, onTrainNext }: {
  run: RunView;
  ai: AIEntry;
  onAsk: () => void;
  onTrainNext: () => void;
}) {
  const [stopRequested, setStopRequested] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick((x) => x + 1), 1000);
    return () => clearInterval(t);
  }, []);
  useEffect(() => {
    setStopRequested(false);
    setStopError(null);
  }, [run.runId]);
  const stopping = run.running && (stopRequested || run.stopping);
  // Offer a hard stop if saving takes a while (or the harness is stuck loading).
  // The stop time lives in the store, so this still works after leaving and reopening the dashboard.
  const stopSince = run.stoppingSince;
  const canForce = stopping && stopSince != null && Date.now() - stopSince > 15_000;
  const stop = async (force = false) => {
    if (!force && !window.confirm(`Stop training ${ai.settings?.name ?? "this AI"} V${run.version}?\n\nIt saves a checkpoint first, so you can resume it later.`)) return;
    if (force && !window.confirm("Force-stop now? The run is killed without saving anything since its last checkpoint.")) return;
    setStopError(null);
    setStopRequested(true);
    try {
      await window.ny.stopTraining();
    } catch (e) {
      setStopRequested(false);
      setStopError(errText(e));
    }
  };

  const name = ai.settings?.name ?? "AI";
  const s = run.step;
  const total = run.totalSteps ?? s?.total ?? 0;
  const done = s?.step ?? run.startStep;
  const frac = total ? done / total : 0;
  const failed = !!run.error;
  const phaseLabel = run.running ? (stopping ? "Stopping and saving…" : PHASE_LABEL[run.phase] ?? run.phase) : failed ? "Failed" : PHASE_LABEL[run.phase] ?? "Finished";
  const badge = failed ? "failed" : run.running ? "training" : run.phase === "stopped" ? "stopped" : "done";

  const prevInfo = [...ai.versions].reverse().find((v) => v.version < run.version && v.metrics && v.metrics.status === "done");
  const prev: Side | null = prevInfo?.metrics ? sideFromVersion(prevInfo.metrics) : null;
  const latestEval = run.evals.length ? run.evals[run.evals.length - 1] : null;
  const cur: Side = {
    label: `V${run.version}`,
    metrics: run.done?.metrics && Object.keys(run.done.metrics).length ? run.done.metrics : latestEval?.[1] ?? {},
    directions: run.directions,
    params: run.params,
    data: run.data,
    elapsed: run.done?.elapsed ?? s?.elapsed ?? null,
    steps: run.done?.steps_done ?? done,
    cfg: ai.settings?.cfg,
    live: run.running,
  };
  const headline = run.headline ?? prevInfo?.metrics?.headline ?? null;
  const headNow = headline ? cur.metrics[headline] : null;
  const headPrev = headline && prev ? prev.metrics[headline] : null;

  const smooth = ema(run.loss);
  const lossSeries = [
    { label: "raw", points: run.loss, color: "#8b7cff", faint: true },
    { label: "smoothed", points: smooth, color: "#8b7cff", area: true },
  ];
  const evalSeries = headline
    ? [
        { label: `V${run.version}`, points: run.evals.map(([x, m]) => [x, m[headline]] as [number, number]), color: "#2dd4ee", area: true },
        ...(prevInfo?.metrics?.history?.eval?.length
          ? [{ label: `V${prevInfo.version}`, points: prevInfo.metrics.history.eval.map(([x, m]) => [x, m[headline]] as [number, number]), color: "#6d7383", dashed: true }]
          : []),
      ]
    : [];

  const stageIndex = failed ? -1 : STAGES.findIndex((st) => st.phases.includes(run.phase));
  const skipped = run.done?.skipped_steps ?? s?.skipped_steps ?? 0;
  const finishAt = run.running && s?.eta ? finishTime(new Date(Date.now() + s.eta * 1000)) : null;
  const recentLoss = smooth.slice(-120).map(([, y]) => y);

  return (
    <div className="dash">
      <section className={`hero ${run.running ? "is-live" : ""} ${failed ? "is-failed" : ""}`}>
        <ProgressRing value={frac} size={148} stroke={10}>
          <div className="ring-pct num">{Math.floor(frac * 100)}<span>%</span></div>
          <div className="ring-sub num">{fmtCount(done)} / {fmtCount(total)}</div>
        </ProgressRing>

        <div className="hero-main">
          <div className="hero-top">
            <StatusBadge status={badge} label={phaseLabel} />
            <span className="hero-run">{name} <span className="grad-text">V{run.version}</span></span>
            {s && <span className="muted-2 small">epoch {s.epoch}</span>}
          </div>
          <div className="hero-time">
            {run.running ? (
              <>
                <div>
                  <div className="stat-label">Time left</div>
                  <div className="hero-big num" title={s?.eta_rough ? "Rough until the first evaluation and checkpoint have been timed" : undefined}>
                    {s ? <>{s.eta_rough && "~"}{fmtDuration(s.eta)}</> : "—"}
                  </div>
                </div>
                <div className="hero-side">
                  <div><span className="muted-2">Elapsed</span> <b className="num">{fmtDuration(cur.elapsed)}</b></div>
                  <div><span className="muted-2">Finishes around</span> <b className="num">{finishAt ?? "—"}</b></div>
                </div>
              </>
            ) : (
              <>
                <div>
                  <div className="stat-label">{failed ? "Stopped by an error after" : run.phase === "stopped" ? "Stopped after" : "Trained in"}</div>
                  <div className="hero-big num">{fmtDuration(cur.elapsed)}</div>
                </div>
                {headline && headNow != null && (
                  <div className="hero-side">
                    <div><span className="muted-2">Final {headline}</span> <b className="num">{fmtMetric(headNow)}</b></div>
                    <div>{prev ? <><span className="muted-2">vs V{prevInfo!.version}</span> <Delta prev={headPrev} cur={headNow} direction={run.directions[headline]} /></> : <span className="muted-2">first version</span>}</div>
                  </div>
                )}
              </>
            )}
          </div>
          <div className="hero-bar">
            <div className={`hero-bar-fill ${run.running ? "anim" : ""}`} style={{ width: `${frac * 100}%` }} />
          </div>
          <ol className="stepper">
            {STAGES.map((st, i) => {
              const state = failed ? "" : i < stageIndex || (!run.running && run.phase === "done") ? "done" : i === stageIndex ? "now" : "";
              return (
                <li key={st.label} className={state}>
                  <span className="stepper-dot">{state === "done" ? <Check size={10} strokeWidth={3} /> : failed && i === 1 ? <X size={10} strokeWidth={3} /> : null}</span>
                  {st.label}
                </li>
              );
            })}
          </ol>
        </div>

        <div className="hero-actions">
          {run.running ? (
            canForce ? (
              <button className="btn danger" onClick={() => void stop(true)} title="Kill the training process without waiting for it to save">
                <Power size={15} /> Force stop
              </button>
            ) : (
              <button className="btn danger" disabled={stopping} onClick={() => void stop()}>
                <CircleStop size={15} /> {stopping ? "Stopping…" : "Stop & save"}
              </button>
            )
          ) : (
            <>
              <button className="btn primary" onClick={onTrainNext}>
                <Play size={13} fill="currentColor" /> {run.phase === "stopped" ? "Resume or retrain" : `Train V${run.version + 1}`}
              </button>
              {run.done?.status === "done" && (
                <button className="btn" onClick={onAsk}>
                  <MessageCircle size={15} /> Talk to V{run.version}
                </button>
              )}
            </>
          )}
        </div>
      </section>

      {stopError && <ErrorBox title="Couldn't stop the run:" text={stopError} onDismiss={() => setStopError(null)} />}
      {run.error && <ErrorBox title={run.oom ? "Out of GPU memory." : "Training failed."} text={run.error} />}
      {run.warnings.length > 0 && (
        <div className="alert warn">
          <div className="grow">{run.warnings[run.warnings.length - 1]}</div>
        </div>
      )}
      {skipped > 0 && (
        <div className="alert warn">
          <div className="grow">
            {fmtCount(skipped)} step{skipped === 1 ? " was" : "s were"} skipped because the loss or gradients became NaN or infinite. If this keeps happening, lower the learning rate.
          </div>
        </div>
      )}

      <div className="kpi-row">
        <div className="kpi">
          <Stat label="Loss" value={s ? fmtMetric(s.loss) : "—"} />
          <Sparkline values={recentLoss} height={28} color="#8b7cff" className="kpi-spark" />
        </div>
        <div className="kpi accent">
          <Stat label={headline ? `Eval ${headline}` : "Evaluation"} value={fmtMetric(headNow)} sub={headPrev != null ? <><Delta prev={headPrev} cur={headNow} direction={headline ? run.directions[headline] : "lower"} small /> vs V{prevInfo!.version}</> : latestEval ? `at step ${fmtCount(latestEval[0])}` : "not yet"} />
        </div>
        <div className="kpi"><Stat label="Speed" value={s ? `${s.steps_per_sec.toFixed(1)}` : "—"} sub="steps / second" /></div>
        <div className="kpi"><Stat label="Throughput" value={s?.items_per_sec ? fmtCount(s.items_per_sec) : "—"} sub={`${(run.data.unit as string) ?? "items"} / second`} /></div>
        <div className="kpi"><Stat label="Learning rate" value={s ? (s.lr === 0 ? "0" : s.lr.toExponential(2)) : "—"} sub="warm-up, then cosine" /></div>
        <div className="kpi">
          <Stat
            label="Model"
            value={run.params != null ? fmtCount(run.params) : "—"}
            sub={run.trainable != null && run.trainable !== run.params ? `${fmtCount(run.trainable)} trained (LoRA)` : "parameters"}
          />
        </div>
      </div>

      <div className="dash-grid">
        <Card title="Training loss" icon={TrendingDown} right={<Legend series={[{ label: "raw", points: [], color: "#4a4763" }, { label: "smoothed", points: [], color: "#8b7cff" }]} />} className="span-7">
          <LineChart series={lossSeries} xMax={total} logY height={250} />
        </Card>
        <Card title={headline ? `Eval ${headline}` : "Evaluation"} icon={LineIcon} right={<Legend series={evalSeries} />} className="span-5 fill">
          <LineChart series={evalSeries} xMax={Math.max(total, prevInfo?.metrics?.total_steps ?? 0)} height={250} fill empty="The first evaluation hasn't run yet." />
        </Card>

        <section className="term-card span-8">
          <header className="term-head">
            <SquareTerminal size={14} />
            <span>Terminal</span>
            <span className="term-path mono">runner · {name} V{run.version} · {run.device ?? "…"}</span>
            <span className="grow" />
            {run.running ? <span className="term-live"><i className="pulse" /> streaming</span> : <span className="muted-2 small">exited{run.exitCode != null ? ` (${run.exitCode})` : ""}</span>}
          </header>
          <Terminal chunks={run.chunks} />
        </section>
        <Card title="Devices" icon={Cpu} right={run.torch ? <span className="muted-2 small mono">torch {run.torch}{run.cuda ? ` · CUDA ${run.cuda}` : ""}</span> : null} className="span-4">
          <Devices active={run.device} />
        </Card>

        <Card
          title={prev ? `V${prevInfo!.version} → V${run.version}` : `V${run.version}`}
          icon={Scale}
          right={run.running && latestEval ? <span className="muted-2 small">live, at step {fmtCount(latestEval[0])}</span> : null}
          className="span-5"
        >
          <CompareTable prev={prev} cur={cur} headline={headline} />
        </Card>
        <Card title="Test prompts" icon={MessageCircle} right={<span className="muted-2 small">answered when training ends</span>} className="span-7">
          {run.samples.length || prevInfo?.samples.length ? (
            <SampleCompare prevLabel={prev ? `V${prevInfo!.version}` : undefined} prev={prevInfo?.samples ?? []} curLabel={`V${run.version}`} cur={run.samples} />
          ) : (
            <div className="chart-empty" style={{ height: 120 }}><Gauge size={15} style={{ marginRight: 8 }} /> No test prompts for this AI.</div>
          )}
        </Card>
      </div>
    </div>
  );
}
