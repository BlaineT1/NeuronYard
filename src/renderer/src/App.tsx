import { useEffect, useState } from "react";
import { ArrowLeft, ChevronRight, Loader2 } from "lucide-react";
import type { AIEntry, SetupStatus } from "../../shared/types";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Sidebar } from "./components/Sidebar";
import { AIPage } from "./pages/AIPage";
import { CreateAIWizard } from "./pages/CreateAIWizard";
import { Home } from "./pages/Home";
import { Settings } from "./pages/Settings";
import { Setup } from "./pages/Setup";
import { startStore, store, useStore } from "./store";

export type View = { page: "home" } | { page: "ai"; id: string } | { page: "settings" };

export function App() {
  const [view, setView] = useState<View>({ page: "home" });
  const [creating, setCreating] = useState(false);
  const [wizardHidden, setWizardHidden] = useState(false); // the wizard stays open behind Settings
  const quitting = useStore((s) => s.quitting);
  const setupDone = useStore((s) => s.setupDoneCount);
  const [setup, setSetup] = useState<SetupStatus | null>(null);
  const [ais, setAis] = useState<AIEntry[] | null>(null);
  const aisVersion = useStore((s) => s.aisVersion);

  const recheck = () => void window.ny.checkSetup().then(setSetup);
  useEffect(() => {
    void startStore();
    recheck();
  }, []);
  useEffect(() => {
    void window.ny.listAIs().then(setAis);
  }, [aisVersion]);
  useEffect(() => {
    if (setupDone) recheck();
  }, [setupDone]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n" && setup?.ok) {
        e.preventDefault();
        setCreating(true);
        setWizardHidden(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setup?.ok]);

  const openWizard = () => {
    setCreating(true);
    setWizardHidden(false);
  };
  const needsSetup = !!setup && !setup.ok && view.page !== "settings";
  const current = view.page === "ai" ? ais?.find((a) => a.id === view.id) : null;
  const crumbs = needsSetup ? ["Setup"] : view.page === "home" ? ["Your AIs"] : view.page === "settings" ? ["Settings"] : ["Your AIs", current?.settings?.name ?? "…"];

  return (
    <div className="shell">
      <Sidebar ais={ais} view={view} onNavigate={setView} onCreate={openWizard} canCreate={!!setup?.ok} />
      <div className="main">
        <header className="titlebar">
          <nav className="crumbs">
            {crumbs.map((c, i) => (
              <span key={i} className={i === crumbs.length - 1 ? "here" : ""}>
                {i > 0 && <ChevronRight size={13} className="crumb-sep" />}
                {i === 0 && crumbs.length > 1 ? <button onClick={() => setView({ page: "home" })}>{c}</button> : c}
              </span>
            ))}
          </nav>
        </header>
        <main className="content">
          <ErrorBoundary resetKey={JSON.stringify(view)}>
          {creating && wizardHidden && view.page === "settings" && (
            <div className="page narrow" style={{ paddingBottom: 0 }}>
              <div className="alert warn">
                <div className="grow">Your new AI is waiting. Add the API key below, then go back to finish it.</div>
                <button className="btn sm" onClick={() => setWizardHidden(false)}><ArrowLeft size={13} /> Back to Create AI</button>
              </div>
            </div>
          )}
          {needsSetup ? (
            <Setup status={setup} onDone={recheck} />
          ) : view.page === "home" ? (
            <Home ais={ais} onOpen={(id) => setView({ page: "ai", id })} onCreate={openWizard} />
          ) : view.page === "ai" ? (
            <AIPage key={view.id} id={view.id} onBack={() => setView({ page: "home" })} onOpenSettings={() => setView({ page: "settings" })} />
          ) : (
            <Settings setup={setup} onRecheck={recheck} />
          )}
          </ErrorBoundary>
        </main>
      </div>

      {creating && (
        <CreateAIWizard
          devices={setup?.devices ?? []}
          hidden={wizardHidden}
          onCancel={() => setCreating(false)}
          onOpenSettings={() => {
            setWizardHidden(true);
            setView({ page: "settings" });
          }}
          onCreated={(id) => {
            setCreating(false);
            setWizardHidden(false);
            if (!store.get().codegen[id]) store.resetCodegen(id);
            store.refreshAIs();
            setView({ page: "ai", id });
          }}
        />
      )}
      {quitting && (
        <div className="modal-back quitting" role="alertdialog" aria-live="assertive">
          <div className="quitting-box">
            <Loader2 size={22} className="spin" />
            <b>Saving and quitting…</b>
            <span className="muted small">Stopping the run and saving a checkpoint so you can resume it.</span>
          </div>
        </div>
      )}
    </div>
  );
}
