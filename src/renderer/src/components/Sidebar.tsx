import { Cpu, LayoutGrid, Plus, Settings as SettingsIcon, Thermometer } from "lucide-react";
import type { AIEntry } from "../../../shared/types";
import type { View } from "../App";
import { fmtDuration } from "../format";
import { useStore } from "../store";
import { KindIcon, LogoMark, Sparkline } from "./ui";

export function Sidebar({ ais, view, onNavigate, onCreate, canCreate }: {
  ais: AIEntry[] | null;
  view: View;
  onNavigate: (v: View) => void;
  onCreate: () => void;
  canCreate: boolean;
}) {
  const run = useStore((s) => s.run);
  const codegen = useStore((s) => s.codegen);
  const gpu = useStore((s) => s.gpu);
  const hist = useStore((s) => s.gpuHist);
  const g = gpu?.gpus[0];
  const runAI = run ? ais?.find((a) => a.id === run.aiId) : null;
  const frac = run?.totalSteps ? (run.step?.step ?? run.startStep) / run.totalSteps : 0;

  return (
    <aside className="sidebar">
      <div className="side-brand">
        <LogoMark size={26} />
        <span className="wordmark">NeuronYard</span>
      </div>

      <button className="btn primary side-create" onClick={onCreate} disabled={!canCreate}>
        <Plus size={16} strokeWidth={2.4} /> Create AI
        <kbd>Ctrl N</kbd>
      </button>

      <nav className="side-nav">
        <button className={`side-item ${view.page === "home" ? "on" : ""}`} onClick={() => onNavigate({ page: "home" })}>
          <span className="side-glyph"><LayoutGrid size={15} /></span>
          <span className="grow">All AIs</span>
          {ais && <span className="side-count">{ais.length}</span>}
        </button>

        {ais && ais.length > 0 && <div className="side-label">Your AIs</div>}
        <div className="side-list">
          {ais?.map((ai) => {
            const last = ai.versions[ai.versions.length - 1];
            const training = run?.running && run.aiId === ai.id;
            const writing = codegen[ai.id]?.running;
            return (
              <button
                key={ai.id}
                className={`side-item ai ${view.page === "ai" && view.id === ai.id ? "on" : ""}`}
                onClick={() => onNavigate({ page: "ai", id: ai.id })}
                title={ai.settings?.name}
              >
                <KindIcon kind={ai.settings?.kind} size={22} />
                <span className="grow ellipsis">{ai.settings?.name ?? "Unreadable AI"}</span>
                {training ? (
                  <span className="side-live"><i className="pulse" />{Math.floor(frac * 100)}%</span>
                ) : writing ? (
                  <span className="side-live"><i className="pulse" />code</span>
                ) : last ? (
                  <span className="side-ver">V{last.version}</span>
                ) : null}
              </button>
            );
          })}
        </div>
      </nav>

      <div className="grow" />

      {run?.running && runAI && (
        <button className="side-run" onClick={() => onNavigate({ page: "ai", id: run.aiId })}>
          <div className="side-run-top">
            <i className="pulse" />
            <span className="grow ellipsis">Training {runAI.settings?.name} V{run.version}</span>
            <span className="num">{Math.floor(frac * 100)}%</span>
          </div>
          <div className="side-run-bar"><div style={{ width: `${frac * 100}%` }} /></div>
          <div className="side-run-foot">{run.step ? `${fmtDuration(run.step.eta)} left` : "Starting…"}</div>
        </button>
      )}

      {g && (
        <div className="side-system">
          <div className="side-system-head">
            <Cpu size={13} />
            <span className="grow ellipsis">{g.name.replace("NVIDIA GeForce ", "")}</span>
            <span className="num muted-2"><Thermometer size={11} /> {Math.round(g.tempC)}°</span>
          </div>
          <Sparkline values={hist.length > 1 ? hist : [0, 0]} min={0} max={100} height={30} color="#8b7cff" className="side-spark" />
          <div className="side-system-rows">
            <span>GPU</span>
            <span className="num">{g.util}%</span>
            <span>VRAM</span>
            <span className="num">{(g.memUsedMb / 1024).toFixed(1)}/{Math.round(g.memTotalMb / 1024)} GB</span>
          </div>
        </div>
      )}

      <button className={`side-item ${view.page === "settings" ? "on" : ""}`} onClick={() => onNavigate({ page: "settings" })}>
        <span className="side-glyph"><SettingsIcon size={15} /></span>
        <span className="grow">Settings</span>
      </button>
    </aside>
  );
}
