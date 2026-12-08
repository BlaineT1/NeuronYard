import { useEffect, useState, type ReactElement } from "react";
import { Activity, AlertTriangle, Code2, FileCode2, Folder, FolderOpen, Layers, LineChart as LineIcon, MessageCircle, Play, Scale, TrendingDown, Wand2 } from "lucide-react";
import type { AIEntry } from "../../../shared/types";
import { CompareTable, SampleCompare, sideFromVersion } from "../components/Compare";
import { ema, Legend, LineChart } from "../components/Chart";
import { Card, Delta, KIND, KindIcon, Stat, StatusBadge } from "../components/ui";
import { fmtCount, fmtDate, fmtDuration, fmtMetric } from "../format";
import { store, useStore } from "../store";
import { AskModel } from "./AskModel";
import { CodegenPanel } from "./CodegenPanel";
import { TrainingDashboard } from "./TrainingDashboard";
import { TrainNextDialog, TrainRequest } from "./TrainNextDialog";

type Tab = "live" | "versions" | "ask" | "code";

export function AIPage({ id, onBack }: { id: string; onBack: () => void }) {
  const aisVersion = useStore((s) => s.aisVersion);
  const run = useStore((s) => s.run);
  const codegen = useStore((s) => s.codegen[id]);
  const [ai, setAi] = useState<AIEntry | null>(null);
  const [tab, setTab] = useState<Tab>("versions");
  const [dialog, setDialog] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void window.ny.getAI(id).then(setAi);
  }, [id, aisVersion]);

  const myRun = run && run.aiId === id ? run : null;
  useEffect(() => {
    if (myRun?.running) setTab("live");
  }, [myRun?.runId, myRun?.running]);

  if (!ai) return <div className="page" />;
  const s = ai.settings;
  if (!s)
    return (
      <div className="page">
        <button className="link" onClick={onBack}>← All AIs</button>
        <div className="alert bad">{ai.error}</div>
      </div>
    );

  const busyElsewhere = !!(run?.running && run.aiId !== id);
  const start = async (req: TrainRequest = {}) => {
    setError(null);
    setDialog(false);
    try {
      const r = await window.ny.startTraining(id, req);
      store.beginRun({ runId: r.runId, aiId: id, version: r.version });
      setTab("live");
    } catch (e) {
      setError(cleanErr(e));
    }
  };
  const regenerate = async (change?: string) => {
    setError(null);
    try {
      store.resetCodegen(id);
      await window.ny.regenerate(id, change);
    } catch (e) {
      setError(cleanErr(e));
    }
  };

  const showCodegen = codegen && (codegen.running || codegen.error || (codegen.result && ai.versions.length === 0 && !myRun));
  const last = ai.versions[ai.versions.length - 1];
  const params = last?.metrics?.params;
  const trainLabel = `Train V${(last?.version ?? 0) + 1}`;
  const onTrain = () => (ai.versions.length ? setDialog(true) : void start());

  return (
    <div className="page">
      <header className="ai-hero">
        <KindIcon kind={s.kind} size={60} />
        <div className="grow min0">
          <div className="ai-hero-title">
            <h1>{s.name}</h1>
            {last && <span className="vbadge lg">V{myRun?.running ? myRun.version : last.version}</span>}
          </div>
          <div className="ai-meta">
            <span>{KIND[s.kind].label}</span>
            {s.kind === "chatbot" && <span>{s.approach === "finetune" ? `fine-tuned from ${String(s.cfg.model.base_model ?? "")}` : "from scratch"}</span>}
            {params != null && <span>{fmtCount(params)} parameters</span>}
            <span>created {fmtDate(s.created_at)}</span>
          </div>
          <button className="ai-path" onClick={() => void window.ny.openFolder(id)} title="Open this folder">
            <Folder size={12} /> {ai.dir}
          </button>
        </div>
        <div className="actions">
          <button className="btn" onClick={() => void window.ny.openFolder(id)}>
            <FolderOpen size={15} /> Open folder
          </button>
          {!myRun?.running && !showCodegen && !(tab === "live" && myRun) && (
            <button className="btn primary" disabled={!ai.hasCode || busyElsewhere || !!codegen?.running} title={busyElsewhere ? "Another AI is training" : undefined} onClick={onTrain}>
              <Play size={14} fill="currentColor" /> {trainLabel}
            </button>
          )}
        </div>
      </header>
      {error && <div className="alert bad"><div>{error}</div></div>}
      {busyElsewhere && (
        <div className="alert warn">
          <AlertTriangle size={16} className="alert-icon" />
          <div className="grow">Another AI is training right now, so this one can't start until it finishes or is stopped.</div>
        </div>
      )}

      {showCodegen && codegen ? (
        <CodegenPanel view={codegen} name={s.name} onTrain={() => void start()} onRetry={() => void regenerate()} />
      ) : !ai.hasCode ? (
        <div className="empty">
          <span className="empty-step-icon"><Wand2 size={17} /></span>
          <b>This AI has no code yet</b>
          <span className="muted small">Claude writes its ai.py from the settings you chose, then tests it on your GPU.</span>
          <button className="btn primary" onClick={() => void regenerate()}><Wand2 size={15} /> Generate it with Claude</button>
        </div>
      ) : (
        <>
          <nav className="tabs">
            {myRun && (
              <button className={tab === "live" ? "on" : ""} onClick={() => setTab("live")}>
                {myRun.running ? <i className="pulse" /> : <Activity size={15} />} {myRun.running ? "Training" : "Last run"}
              </button>
            )}
            <button className={tab === "versions" ? "on" : ""} onClick={() => setTab("versions")}>
              <Layers size={15} /> Versions <span className="tab-count">{ai.versions.length}</span>
            </button>
            <button className={tab === "ask" ? "on" : ""} onClick={() => setTab("ask")}>
              <MessageCircle size={15} /> {s.kind === "chatbot" ? "Chat" : "Try it"}
            </button>
            <button className={tab === "code" ? "on" : ""} onClick={() => setTab("code")}>
              <Code2 size={15} /> Code
            </button>
          </nav>
          {tab === "live" && myRun && <TrainingDashboard run={myRun} ai={ai} onAsk={() => setTab("ask")} onTrainNext={() => setDialog(true)} />}
          {tab === "versions" && <Versions ai={ai} onTrain={onTrain} trainLabel={trainLabel} />}
          {tab === "ask" && <AskModel ai={ai} />}
          {tab === "code" && <CodeTab ai={ai} busy={!!myRun?.running || busyElsewhere} onChange={(c) => void regenerate(c)} />}
        </>
      )}
      {dialog && <TrainNextDialog ai={ai} onClose={() => setDialog(false)} onStart={(r) => void start(r)} />}
    </div>
  );
}

function cleanErr(e: unknown) {
  const m = e instanceof Error ? e.message : String(e);
  return m.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
}

const statusOf = (s: string) => (s === "training" ? "failed" : s) as "done" | "stopped" | "failed";

function Versions({ ai, onTrain, trainLabel }: { ai: AIEntry; onTrain: () => void; trainLabel: string }) {
  const vs = ai.versions.filter((v) => v.metrics);
  const done = vs.filter((v) => v.metrics!.status === "done");
  const [selected, setSelected] = useState<number | null>(done.length ? done[done.length - 1].version : vs.length ? vs[vs.length - 1].version : null);
  if (!vs.length)
    return (
      <div className="empty">
        <span className="empty-step-icon"><Play size={16} /></span>
        <b>No versions yet</b>
        <span className="muted small">Train V1 and it shows up here, with its charts and answers.</span>
        <button className="btn primary" onClick={onTrain}><Play size={14} fill="currentColor" /> Train V1</button>
      </div>
    );
  const cur = vs.find((v) => v.version === selected) ?? vs[vs.length - 1];
  const prevOf = (n: number) => [...done].reverse().find((v) => v.version < n) ?? null;
  const prev = prevOf(cur.version);
  const m = cur.metrics!;
  const headline = m.headline ?? null;
  const loss = m.history?.loss ?? [];
  const evalSeries = headline
    ? [
        { label: `V${cur.version}`, points: (m.history?.eval ?? []).map(([x, e]) => [x, e[headline]] as [number, number]), color: "#2dd4ee", area: true },
        ...(prev?.metrics?.history ? [{ label: `V${prev.version}`, points: prev.metrics.history.eval.map(([x, e]) => [x, e[headline]] as [number, number]), color: "#6d7383", dashed: true }] : []),
      ]
    : [];
  const hv = headline && m.final_metrics ? m.final_metrics[headline] : null;
  const pv = headline && prev?.metrics?.final_metrics ? prev.metrics.final_metrics[headline] : null;

  return (
    <div className="versions">
      <aside className="vlist">
        <div className="vlist-head">
          <h3>History</h3>
          <button className="btn sm" onClick={onTrain}><Play size={11} fill="currentColor" /> {trainLabel}</button>
        </div>
        <div className="vlist-items">
          {[...vs].reverse().map((v) => {
            const mm = v.metrics!;
            const h = mm.headline ?? headline;
            const p = prevOf(v.version)?.metrics?.final_metrics;
            return (
              <button key={v.version} className={`vitem ${v.version === cur.version ? "on" : ""}`} onClick={() => setSelected(v.version)}>
                <span className={`vitem-dot s-${mm.status}`} />
                <div className="vitem-body">
                  <div className="vitem-top">
                    <b>V{v.version}</b>
                    {mm.status !== "done" && <StatusBadge status={statusOf(mm.status)} small />}
                    <span className="grow" />
                    <span className="vitem-date">{fmtDate(mm.finished_at ?? mm.started_at)}</span>
                  </div>
                  {h && mm.final_metrics && (
                    <div className="vitem-metric">
                      <span>{h}</span>
                      <b className="num">{fmtMetric(mm.final_metrics[h])}</b>
                      <Delta prev={p?.[h]} cur={mm.final_metrics[h]} direction={mm.directions?.[h]} small />
                    </div>
                  )}
                  <div className="vitem-meta">{fmtCount(mm.steps_done ?? null)} steps · {fmtDuration(mm.elapsed)}</div>
                </div>
              </button>
            );
          })}
        </div>
      </aside>

      <div className="vdetail">
        <div className="vdetail-head">
          <h2>{ai.settings?.name} V{cur.version}</h2>
          <StatusBadge status={statusOf(m.status)} />
          <span className="grow" />
          <span className="muted small">{prev ? `compared with V${prev.version}` : "first version"}</span>
        </div>
        {m.error && <div className="alert bad"><div>V{cur.version} failed: {m.error}</div></div>}

        <div className="kpis">
          <Stat label={headline ? `Final ${headline}` : "Score"} value={fmtMetric(hv)} accent sub={<Delta prev={pv} cur={hv} direction={headline ? m.directions?.[headline] : "lower"} small />} />
          <Stat label="Steps" value={fmtCount(m.steps_done ?? null)} sub={`of ${fmtCount(m.total_steps)}`} />
          <Stat label="Training time" value={fmtDuration(m.elapsed)} sub={m.gpu?.replace("NVIDIA GeForce ", "") ?? m.device} />
          <Stat label="Parameters" value={fmtCount(m.params)} sub={m.trainable_params !== m.params ? `${fmtCount(m.trainable_params)} trained` : "all trained"} />
          <Stat
            label="Data"
            value={m.data.examples != null ? fmtCount(m.data.examples as number) : m.data.tokens != null ? `${fmtCount(m.data.tokens as number)} ${(m.data.unit as string) ?? "tokens"}` : "—"}
            sub={(m.data.description as string) ?? (m.data.examples != null ? "examples" : undefined)}
          />
        </div>

        <div className="grid-2">
          <Card title={prev ? `V${prev.version} → V${cur.version}` : `V${cur.version}`} icon={Scale}>
            <CompareTable prev={prev?.metrics ? sideFromVersion(prev.metrics) : null} cur={sideFromVersion(m)} headline={headline} />
          </Card>
          <Card title={`Eval ${headline ?? ""}`} icon={LineIcon} right={<Legend series={evalSeries} />} className="fill">
            <LineChart series={evalSeries} height={230} empty="No evaluations recorded." fill />
          </Card>
        </div>
        <Card title="Training loss" icon={TrendingDown} right={<Legend series={[{ label: "raw", points: [], color: "#6d7383" }, { label: "smoothed", points: [], color: "#8b7cff" }]} />}>
          <LineChart series={[{ label: "raw", points: loss, color: "#8b7cff", faint: true }, { label: "smoothed", points: ema(loss), color: "#8b7cff", area: true }]} xMax={m.total_steps} logY height={220} />
        </Card>
        <Card title="Test prompts" icon={MessageCircle} right={<span className="muted small">every version answers the same prompts</span>}>
          <SampleCompare prevLabel={prev ? `V${prev.version}` : undefined} prev={prev?.samples ?? []} curLabel={`V${cur.version}`} cur={cur.samples} />
          {!cur.samples.length && <div className="muted small">No test-prompt answers saved for this version.</div>}
        </Card>
      </div>
    </div>
  );
}

function CodeTab({ ai, busy, onChange }: { ai: AIEntry; busy: boolean; onChange: (change?: string) => void }) {
  const [code, setCode] = useState("");
  const [change, setChange] = useState("");
  useEffect(() => {
    void window.ny.readCode(ai.id).then(setCode);
  }, [ai.id, ai.settings?.codegen?.generated_at]);
  const cg = ai.settings?.codegen;
  const lines = code.replace(/\n$/, "").split("\n");
  return (
    <div className="code-tab">
      <div className="stack">
        <Card title="Change with Claude" icon={Wand2}>
          <p className="muted small" style={{ marginBottom: 12 }}>
            Describe what to change (“make it twice as big”, “use the ‘review’ column”, “add dropout”). Claude edits ai.py and it is smoke-tested again before you can train.
          </p>
          <textarea rows={4} value={change} onChange={(e) => setChange(e.target.value)} placeholder="What should change?" />
          <div className="row" style={{ marginTop: 12 }}>
            <button className="btn primary" disabled={busy || !change.trim()} onClick={() => onChange(change.trim())}><Wand2 size={14} /> Change with Claude</button>
            <button className="btn ghost" disabled={busy} onClick={() => onChange()}>Regenerate from scratch</button>
          </div>
        </Card>
        {cg && (
          <Card title="About this code" icon={FileCode2}>
            <dl className="facts">
              <dt>Written by</dt><dd className="mono">{cg.model}</dd>
              <dt>When</dt><dd>{fmtDate(cg.generated_at)}</dd>
              <dt>Attempts</dt><dd>{cg.attempts}</dd>
              <dt>Lines</dt><dd>{lines.length}</dd>
            </dl>
            {cg.notes && <p className="notes">{cg.notes}</p>}
          </Card>
        )}
      </div>
      <section className="code-view">
        <header className="code-view-head">
          <FileCode2 size={14} />
          <span className="mono">ai.py</span>
          <span className="grow" />
          <span className="muted-2 small">{lines.length} lines · Python</span>
        </header>
        <pre className="code">
          {highlightAll(lines).map((l, i) => (
            <div key={i} className="code-line">
              <span className="ln">{i + 1}</span>
              <span>{l}</span>
            </div>
          ))}
        </pre>
      </section>
    </div>
  );
}

/** Highlights each line, carrying triple-quoted strings across lines. */
function highlightAll(lines: string[]) {
  let open: string | null = null; // the quote that opened a multi-line string
  return lines.map((line) => {
    const str = (s: string) => <span key="str" className="tk-s">{s}</span>;
    if (open) {
      const end = line.indexOf(open);
      if (end < 0) return str(line || " ");
      open = null;
      return [str(line.slice(0, end + 3)), ...tokens(line.slice(end + 3))];
    }
    const body = line.replace(/#.*$/, "");
    for (const q of ['"""', "'''"]) {
      if ((body.split(q).length - 1) % 2 === 1) {
        open = q;
        const start = line.lastIndexOf(q);
        return [...tokens(line.slice(0, start)), str(line.slice(start))];
      }
    }
    return highlight(line);
  });
}

// A deliberately small Python highlighter: enough colour to make the code easy to scan.
const KW = new Set("def class return if elif else for while in not and or import from as with try except finally raise yield lambda pass break continue None True False is global nonlocal assert del async await".split(" "));
const TOKEN = /(#.*$)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|(@\w+)|(\b[A-Za-z_]\w*\b)/g;
function highlight(line: string) {
  const out = tokens(line);
  return out.length ? out : " ";
}

function tokens(line: string) {
  const out: (string | ReactElement)[] = [];
  let last = 0;
  let prevWord = "";
  for (const m of line.matchAll(TOKEN)) {
    const i = m.index ?? 0;
    if (i > last) out.push(line.slice(last, i));
    const [t, comment, str, num, deco, word] = m;
    let cls = "";
    if (comment) cls = "tk-c";
    else if (str) cls = "tk-s";
    else if (num) cls = "tk-n";
    else if (deco) cls = "tk-d";
    else if (word && KW.has(word)) cls = "tk-k";
    else if (word && (prevWord === "def" || prevWord === "class")) cls = "tk-f";
    else if (word && /^(self|cfg|torch|nn|F)$/.test(word)) cls = "tk-b";
    else if (word && line[i + word.length] === "(") cls = "tk-call";
    out.push(cls ? <span key={i} className={cls}>{t}</span> : t);
    if (word) prevWord = word;
    last = i + t.length;
  }
  if (last < line.length) out.push(line.slice(last));
  return out;
}
