import { useEffect, useState, type ReactElement } from "react";
import { Activity, AlertTriangle, Check, Code2, FileCode2, Folder, FolderOpen, Layers, LineChart as LineIcon, MessageCircle, Pencil, Play, RotateCcw, Scale, Trash2, TrendingDown, Wand2, X } from "lucide-react";
import type { AIEntry, VersionInfo } from "../../../shared/types";
import { CompareTable, SampleCompare, sideFromVersion } from "../components/Compare";
import { ema, Legend, LineChart } from "../components/Chart";
import { Card, Delta, ErrorBox, errText, KIND, KindIcon, Stat, StatusBadge } from "../components/ui";
import { fmtCount, fmtDate, fmtDuration, fmtMetric } from "../format";
import { store, useStore } from "../store";
import { AskModel } from "./AskModel";
import { CodegenPanel } from "./CodegenPanel";
import { TrainingDashboard } from "./TrainingDashboard";
import { TrainNextDialog, TrainRequest } from "./TrainNextDialog";

type Tab = "live" | "versions" | "ask" | "code";

export function AIPage({ id, onBack, onOpenSettings }: { id: string; onBack: () => void; onOpenSettings: () => void }) {
  const aisVersion = useStore((s) => s.aisVersion);
  const run = useStore((s) => s.run);
  const codegen = useStore((s) => s.codegen[id]);
  const otherGen = useStore((s) => Object.values(s.codegen).some((c) => c.running && c.aiId !== id));
  const [ai, setAi] = useState<AIEntry | null>(null);
  const [tab, setTab] = useState<Tab>("versions");
  const [dialog, setDialog] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);

  useEffect(() => {
    void window.ny.getAI(id).then(setAi, (e) => setError(errText(e)));
  }, [id, aisVersion]);

  const myRun = run && run.aiId === id ? run : null;
  useEffect(() => {
    if (myRun?.running) setTab("live");
  }, [myRun?.runId, myRun?.running]);

  const remove = async () => {
    if (!window.confirm(`Remove ${ai?.settings?.name ?? "this AI"} from NeuronYard?\n\nIts folder and every trained version stay on disk, so you can add it back later with “Open an AI folder”.`)) return;
    try {
      await window.ny.removeAI(id);
      store.dismissCodegen(id);
      store.refreshAIs();
      onBack();
    } catch (e) {
      setError(errText(e));
    }
  };

  if (!ai) return <div className="page">{error && <ErrorBox text={error} />}</div>;
  const s = ai.settings;
  if (!s)
    return (
      <div className="page">
        <button className="link" onClick={onBack}>← All AIs</button>
        <div className="alert bad">
          <div className="grow">
            <b>{ai.error}.</b> <span className="mono small">{ai.dir}</span>
            <div className="muted small">If you moved the folder, remove it here and add it back with “Open an AI folder”.</div>
          </div>
          <button className="btn sm" onClick={() => void remove()}><Trash2 size={13} /> Remove from list</button>
        </div>
      </div>
    );

  const busyElsewhere = !!(run?.running && run.aiId !== id);
  const training = !!myRun?.running;
  const start = async (req: TrainRequest = {}) => {
    setError(null);
    setDialog(false);
    try {
      const r = await window.ny.startTraining(id, req);
      store.beginRun({ runId: r.runId, aiId: id, version: r.version });
      store.refreshAIs(); // so a new version shows up in the list right away
      setTab("live");
    } catch (e) {
      setError(errText(e));
    }
  };
  const regenerate = async (change?: string) => {
    setError(null);
    store.resetCodegen(id, change);
    try {
      await window.ny.regenerate(id, change);
    } catch (e) {
      // Refused before it started (for example something else is running): show it in the panel, with a way out.
      store.failCodegen(id, errText(e));
    }
  };
  const saveName = async () => {
    if (renaming == null) return;
    try {
      await window.ny.renameAI(id, renaming);
      setRenaming(null);
      store.refreshAIs();
    } catch (e) {
      setError(errText(e));
    }
  };

  // A failed "Change with Claude" on an AI that still has working code can be dismissed back to its versions.
  const showCodegen = codegen && (codegen.running || codegen.error || (codegen.result && ai.versions.length === 0 && !myRun));
  const last = ai.versions[ai.versions.length - 1];
  const params = last?.metrics?.params;
  const trainLabel = `Train V${(last?.version ?? 0) + 1}`;
  const canResume = !!last?.resumable && !training;
  const blocked = training || busyElsewhere || !!codegen?.running || otherGen;
  const blockedWhy = training ? "Training is running" : busyElsewhere ? "Another AI is training" : otherGen ? "Claude is writing code for another AI" : codegen?.running ? "Claude is writing this AI's code" : undefined;
  const onTrain = () => (ai.versions.length ? setDialog(true) : void start());
  const statusOfVersion = (v: VersionInfo) => statusOf(v.metrics!.status, training && myRun?.version === v.version);

  return (
    <div className="page">
      <header className="ai-hero">
        <KindIcon kind={s.kind} size={60} />
        <div className="grow min0">
          <div className="ai-hero-title">
            {renaming != null ? (
              <form
                className="rename"
                onSubmit={(e) => {
                  e.preventDefault();
                  void saveName();
                }}
              >
                <input autoFocus maxLength={60} value={renaming} onChange={(e) => setRenaming(e.target.value)} onKeyDown={(e) => e.key === "Escape" && setRenaming(null)} aria-label="New name" />
                <button className="btn sm primary" disabled={!renaming.trim()} title="Save name"><Check size={13} /></button>
                <button type="button" className="btn sm ghost" onClick={() => setRenaming(null)} title="Cancel"><X size={13} /></button>
              </form>
            ) : (
              <>
                <h1>{s.name}</h1>
                <button className="btn ghost icon sm" title="Rename" aria-label="Rename" onClick={() => setRenaming(s.name)}><Pencil size={13} /></button>
              </>
            )}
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
          <button className="btn ghost icon" title="Remove from NeuronYard (keeps the folder)" aria-label="Remove from NeuronYard" disabled={training || !!codegen?.running} onClick={() => void remove()}>
            <Trash2 size={15} />
          </button>
          {canResume && !showCodegen && (
            <button className="btn" disabled={blocked} title={blockedWhy} onClick={() => void start({ resume: true })}>
              <RotateCcw size={14} /> Resume V{last.version}
            </button>
          )}
          {!training && !showCodegen && !(tab === "live" && myRun) && (
            <button className="btn primary" disabled={!ai.hasCode || blocked} title={blockedWhy} onClick={onTrain}>
              <Play size={14} fill="currentColor" /> {trainLabel}
            </button>
          )}
        </div>
      </header>
      {error && <ErrorBox text={error} onDismiss={() => setError(null)} />}
      {busyElsewhere && (
        <div className="alert warn">
          <AlertTriangle size={16} className="alert-icon" />
          <div className="grow">Another AI is training right now, so this one can't start until it finishes or is stopped.</div>
        </div>
      )}

      {showCodegen && codegen ? (
        <CodegenPanel
          view={codegen}
          name={s.name}
          hasCode={ai.hasCode}
          onTrain={() => void start()}
          onRetry={() => void regenerate(codegen.change)}
          onCancel={() => void window.ny.cancelCodegen()}
          onDismiss={() => store.dismissCodegen(id)}
          onOpenSettings={onOpenSettings}
        />
      ) : !ai.hasCode ? (
        <div className="empty">
          <span className="empty-step-icon"><Wand2 size={17} /></span>
          <b>This AI has no code yet</b>
          <span className="muted small">Claude writes its ai.py from the settings you chose, then tests it on your GPU.</span>
          <button className="btn primary" disabled={busyElsewhere || otherGen} title={blockedWhy} onClick={() => void regenerate()}><Wand2 size={15} /> Generate it with Claude</button>
          {(busyElsewhere || otherGen) && <span className="muted-2 small">{blockedWhy}; try again when it finishes.</span>}
        </div>
      ) : (
        <>
          <nav className="tabs" role="tablist">
            {myRun && (
              <button role="tab" aria-selected={tab === "live"} className={tab === "live" ? "on" : ""} onClick={() => setTab("live")}>
                {myRun.running ? <i className="pulse" /> : <Activity size={15} />} {myRun.running ? "Training" : "Last run"}
              </button>
            )}
            <button role="tab" aria-selected={tab === "versions"} className={tab === "versions" ? "on" : ""} onClick={() => setTab("versions")}>
              <Layers size={15} /> Versions <span className="tab-count">{ai.versions.length}</span>
            </button>
            <button role="tab" aria-selected={tab === "ask"} className={tab === "ask" ? "on" : ""} onClick={() => setTab("ask")}>
              <MessageCircle size={15} /> {s.kind === "chatbot" ? "Chat" : "Try it"}
            </button>
            <button role="tab" aria-selected={tab === "code"} className={tab === "code" ? "on" : ""} onClick={() => setTab("code")}>
              <Code2 size={15} /> Code
            </button>
          </nav>
          {tab === "live" && myRun && <TrainingDashboard run={myRun} ai={ai} onAsk={() => setTab("ask")} onTrainNext={() => setDialog(true)} />}
          {tab === "versions" && <Versions ai={ai} onTrain={onTrain} trainLabel={trainLabel} canTrain={!blocked} statusOfVersion={statusOfVersion} />}
          {tab === "ask" && <AskModel ai={ai} paused={training || busyElsewhere || !!codegen?.running || otherGen} />}
          {tab === "code" && <CodeTab ai={ai} busy={blocked} onChange={(c) => void regenerate(c)} />}
        </>
      )}
      {dialog && <TrainNextDialog ai={ai} onClose={() => setDialog(false)} onStart={(r) => void start(r)} />}
    </div>
  );
}

/** The live run's version shows as training whatever its file says (a resumed run still reads "stopped"); a "training" file that isn't live was cut off. */
const statusOf = (s: string, live: boolean) => (live ? "training" : s === "training" ? "failed" : s) as "done" | "stopped" | "failed" | "training";

function Versions({ ai, onTrain, trainLabel, canTrain, statusOfVersion }: {
  ai: AIEntry;
  onTrain: () => void;
  trainLabel: string;
  canTrain: boolean;
  statusOfVersion: (v: VersionInfo) => ReturnType<typeof statusOf>;
}) {
  const vs = ai.versions.filter((v) => v.metrics);
  const done = vs.filter((v) => v.metrics!.status === "done");
  const [selected, setSelected] = useState<number | null>(done.length ? done[done.length - 1].version : vs.length ? vs[vs.length - 1].version : null);
  if (!vs.length)
    return (
      <div className="empty">
        <span className="empty-step-icon"><Play size={16} /></span>
        <b>No versions yet</b>
        <span className="muted small">Train V1 and it shows up here, with its charts and answers.</span>
        <button className="btn primary" disabled={!canTrain} onClick={onTrain}><Play size={14} fill="currentColor" /> Train V1</button>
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
          <button className="btn sm" disabled={!canTrain} onClick={onTrain}><Play size={11} fill="currentColor" /> {trainLabel}</button>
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
                    {mm.status !== "done" && <StatusBadge status={statusOfVersion(v)} small />}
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
          <StatusBadge status={statusOfVersion(cur)} />
          <span className="grow" />
          <span className="muted small">{prev ? `compared with V${prev.version}` : "first version"}</span>
        </div>
        {m.error && statusOfVersion(cur) !== "training" && <ErrorBox title={`V${cur.version} ${m.status === "stopped" ? "stopped" : "failed"}:`} text={m.error} />}
        {cur.resumable && statusOfVersion(cur) !== "training" && cur.version === vs[vs.length - 1].version && (
          <div className="muted small">A checkpoint was saved, so V{cur.version} can be resumed with “Resume V{cur.version}” above.</div>
        )}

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
