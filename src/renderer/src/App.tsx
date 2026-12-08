import { useEffect, useState } from "react";
import { ChevronRight } from "lucide-react";
import type { AIEntry, SetupStatus } from "../../shared/types";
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
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n" && setup?.ok) {
        e.preventDefault();
        setCreating(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setup?.ok]);

  const needsSetup = !!setup && !setup.ok && view.page !== "settings";
  const current = view.page === "ai" ? ais?.find((a) => a.id === view.id) : null;
  const crumbs = needsSetup ? ["Setup"] : view.page === "home" ? ["Your AIs"] : view.page === "settings" ? ["Settings"] : ["Your AIs", current?.settings?.name ?? "…"];

  return (
    <div className="shell">
      <Sidebar ais={ais} view={view} onNavigate={setView} onCreate={() => setCreating(true)} canCreate={!!setup?.ok} />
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
          {needsSetup ? (
            <Setup status={setup} onDone={recheck} />
          ) : view.page === "home" ? (
            <Home ais={ais} onOpen={(id) => setView({ page: "ai", id })} onCreate={() => setCreating(true)} />
          ) : view.page === "ai" ? (
            <AIPage key={view.id} id={view.id} onBack={() => setView({ page: "home" })} />
          ) : (
            <Settings setup={setup} onRecheck={recheck} />
          )}
        </main>
      </div>

      {creating && (
        <CreateAIWizard
          devices={setup?.devices ?? []}
          onCancel={() => setCreating(false)}
          onOpenSettings={() => {
            setCreating(false);
            setView({ page: "settings" });
          }}
          onCreated={(id) => {
            setCreating(false);
            if (!store.get().codegen[id]) store.resetCodegen(id);
            store.refreshAIs();
            setView({ page: "ai", id });
          }}
        />
      )}
    </div>
  );
}
