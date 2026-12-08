import { useEffect, useState } from "react";
import { Check, CircleStop, Cpu, Gauge, LineChart as LineIcon, MessageCircle, Play, Scale, SquareTerminal, TrendingDown, X } from "lucide-react";
import type { AIEntry } from "../../../shared/types";
import { CompareTable, SampleCompare, Side, sideFromVersion } from "../components/Compare";
import { ema, Legend, LineChart } from "../components/Chart";
import { Devices } from "../components/Devices";
import { Terminal } from "../components/Terminal";
import { Card, Delta, ProgressRing, Sparkline, Stat, StatusBadge } from "../components/ui";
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
  const [stopping, setStopping] = useState(false);
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick((x) => x + 1), 1000);
    return () => clearInterval(t);
  }, []);
  useEffect(() => {
    setStopping(false);
  }, [run.runId]);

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
  const finishAt = run.running && s?.eta ? new Date(Date.now() + s.eta * 1000).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }) : null;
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
                  <div className="hero-big num">{s ? fmtDuration(s.eta) : "—"}</div>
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
            <button
              className="btn danger"
              disabled={stopping}
              onClick={() => {
                setStopping(true);
                void window.ny.stopTraining();
              }}
            >
              <CircleStop size={15} /> Stop &amp; save
            </button>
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

      {run.error && (
        <div className="alert bad">
          <X size={16} className="alert-icon" />
          <div className="grow"><b>Training failed.</b> {run.error}</div>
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
