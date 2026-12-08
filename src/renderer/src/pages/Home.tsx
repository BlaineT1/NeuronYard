import { useState } from "react";
import { ArrowRight, Boxes, Clock3, Cpu, FolderOpen, Layers, Plus, Sparkles, Wand2, Zap } from "lucide-react";
import type { AIEntry } from "../../../shared/types";
import { ema } from "../components/Chart";
import { Delta, KIND, KindIcon, LogoMark, Sparkline, StatusBadge } from "../components/ui";
import { fmtDate, fmtDuration, fmtMetric } from "../format";
import { useStore } from "../store";

export function Home({ ais, onOpen, onCreate }: { ais: AIEntry[] | null; onOpen: (id: string) => void; onCreate: () => void }) {
  const gpu = useStore((s) => s.gpu);
  const [error, setError] = useState<string | null>(null);

  const addExisting = async () => {
    setError(null);
    try {
      const id = await window.ny.addExisting();
      if (id) onOpen(id);
    } catch (e) {
      setError(e instanceof Error ? e.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") : String(e));
    }
  };

  const versions = ais?.flatMap((a) => a.versions.filter((v) => v.metrics?.status === "done")) ?? [];
  const trainTime = versions.reduce((t, v) => t + (v.metrics?.elapsed ?? 0), 0);
  const g = gpu?.gpus[0];

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <div className="eyebrow">Workspace</div>
          <h1>Your AIs</h1>
          <p className="lede">Build a model, train it on your own GPU, and watch every version get better.</p>
        </div>
        <div className="actions">
          <button className="btn" onClick={() => void addExisting()}>
            <FolderOpen size={15} /> Open AI folder
          </button>
          <button className="btn primary lg" onClick={onCreate}>
            <Plus size={16} strokeWidth={2.4} /> Create AI
          </button>
        </div>
      </header>
      {error && <div className="alert bad">{error}</div>}

      {ais && ais.length === 0 ? (
        <EmptyState onCreate={onCreate} />
      ) : (
        <>
          <div className="summary">
            <SummaryTile icon={Boxes} label="AIs" value={ais ? String(ais.length) : "—"} />
            <SummaryTile icon={Layers} label="Versions trained" value={String(versions.length)} />
            <SummaryTile icon={Clock3} label="Time spent training" value={versions.length ? fmtDuration(trainTime) : "—"} />
            <SummaryTile icon={Cpu} label="GPU" value={g ? g.name.replace("NVIDIA GeForce ", "") : "—"} sub={g ? `${Math.round(g.memTotalMb / 1024)} GB · ${g.util}% busy` : undefined} />
          </div>

          <div className="cards">
            {ais?.map((ai) => <AICard key={ai.id} ai={ai} onOpen={() => onOpen(ai.id)} />)}
            {ais && (
              <button className="ai-card new-card" onClick={onCreate}>
                <span className="new-plus"><Plus size={20} /></span>
                <b>Create another AI</b>
                <span className="muted small">Chatbot, classifier or something of your own</span>
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
}

function SummaryTile({ icon: Icon, label, value, sub }: { icon: typeof Boxes; label: string; value: string; sub?: string }) {
  return (
    <div className="summary-tile">
      <span className="summary-icon"><Icon size={16} /></span>
      <div className="min0">
        <div className="stat-label">{label}</div>
        <div className="summary-value ellipsis">{value}</div>
        {sub && <div className="stat-sub">{sub}</div>}
      </div>
    </div>
  );
}

function AICard({ ai, onOpen }: { ai: AIEntry; onOpen: () => void }) {
  const run = useStore((s) => s.run);
  const codegen = useStore((s) => s.codegen[ai.id]);
  const s = ai.settings;
  const done = ai.versions.filter((v) => v.metrics?.status === "done");
  const last = ai.versions[ai.versions.length - 1];
  const m = last?.metrics;
  const prev = done.filter((v) => v.version < (last?.version ?? 0)).pop()?.metrics;
  const training = run?.running && run.aiId === ai.id;
  const generating = codegen?.running;
  const headline = m?.headline;
  const loss = training ? run!.loss : m?.history?.loss ?? [];
  const spark = ema(loss).map(([, y]) => y);
  const frac = training && run!.totalSteps ? (run!.step?.step ?? 0) / run!.totalSteps : 0;
  const kind = s ? KIND[s.kind] : null;

  return (
    <button className={`ai-card ${training ? "is-live" : ""}`} onClick={onOpen}>
      <div className="ai-card-top">
        <KindIcon kind={s?.kind} size={40} />
        <div className="grow min0">
          <div className="ai-name ellipsis">{s?.name ?? "Unreadable AI"}</div>
          <div className="ai-kind ellipsis">
            {s ? `${kind?.label}${s.kind === "chatbot" ? ` · ${s.approach === "finetune" ? "fine-tuned" : "from scratch"}` : ""}` : ai.error}
          </div>
        </div>
        {last && <span className="vbadge">V{training ? run!.version : last.version}</span>}
      </div>

      <div className="ai-card-chart">
        {spark.length > 1 ? (
          <>
            <Sparkline values={spark} height={58} color={training ? "#2dd4ee" : "#8b7cff"} />
            <span className="ai-card-chart-label">{training ? `training V${run!.version}` : `training loss · V${last?.version}`}</span>
          </>
        ) : (
          <div className="ai-card-placeholder">
            {generating ? <><Wand2 size={14} /> Claude is writing the code…</> : ai.hasCode ? <><Zap size={14} /> Ready to train V1</> : <><Sparkles size={14} /> No code yet</>}
          </div>
        )}
      </div>

      <div className="ai-card-foot">
        {training ? (
          <>
            <StatusBadge status="training" small label={`Training V${run!.version}`} />
            <span className="grow" />
            <span className="num muted">{Math.floor(frac * 100)}%</span>
          </>
        ) : generating ? (
          <StatusBadge status="writing" small />
        ) : m ? (
          <>
            {headline && m.final_metrics ? (
              <div className="ai-card-metric">
                <span className="muted small">{headline}</span>
                <b className="num">{fmtMetric(m.final_metrics[headline])}</b>
                <Delta prev={prev?.final_metrics?.[headline]} cur={m.final_metrics[headline]} direction={m.directions?.[headline]} small />
              </div>
            ) : (
              <StatusBadge status={m.status === "training" ? "failed" : m.status} small />
            )}
            <span className="grow" />
            <span className="muted small">{fmtDate(m.finished_at ?? m.started_at)}</span>
          </>
        ) : (
          <StatusBadge status={ai.hasCode ? "ready" : "new"} small />
        )}
      </div>
      {training && <div className="ai-card-progress"><div style={{ width: `${frac * 100}%` }} /></div>}
    </button>
  );
}

function EmptyState({ onCreate }: { onCreate: () => void }) {
  const steps = [
    { icon: Sparkles, title: "Describe it", text: "Pick a kind of AI, give it a name, choose its data and size." },
    { icon: Wand2, title: "Claude writes the code", text: "Its training code is generated and smoke-tested on your GPU." },
    { icon: Zap, title: "Train and compare", text: "Every run becomes a new version, side by side with the last." },
  ];
  return (
    <div className="empty-hero">
      <div className="empty-glow" />
      <div className="empty-mark"><LogoMark size={64} /></div>
      <h2>Build your first AI</h2>
      <p className="lede">Train a chatbot, a classifier or something of your own, right here on your computer.</p>
      <div className="empty-steps">
        {steps.map((s, i) => (
          <div key={s.title} className="empty-step">
            <span className="empty-step-icon"><s.icon size={17} /></span>
            <div className="empty-step-num">Step {i + 1}</div>
            <b>{s.title}</b>
            <span className="muted small">{s.text}</span>
          </div>
        ))}
      </div>
      <button className="btn primary lg" onClick={onCreate}>
        <Plus size={16} strokeWidth={2.4} /> Create AI <ArrowRight size={15} />
      </button>
    </div>
  );
}
