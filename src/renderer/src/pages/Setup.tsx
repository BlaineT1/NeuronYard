import { Download, HardDrive, SquareTerminal, XCircle } from "lucide-react";
import type { SetupStatus } from "../../../shared/types";
import { Terminal } from "../components/Terminal";
import { LogoMark } from "../components/ui";
import { store, useStore } from "../store";

/** Shown when the Python environment is missing: installs PyTorch and friends. */
export function Setup({ status, onDone }: { status: SetupStatus; onDone: () => void }) {
  // The install and its log live in the store, so leaving this screen doesn't lose them or allow a second install.
  const install = useStore((s) => s.install);
  return (
    <div className="page narrow">
      <section className="empty-hero setup-hero">
        <div className="empty-glow" />
        <div className="empty-mark"><LogoMark size={56} /></div>
        <h2>Welcome to NeuronYard</h2>
        <p className="lede">
          NeuronYard trains with PyTorch in its own Python environment. This downloads PyTorch with CUDA support (about 3 GB) and a few libraries into the
          app's <span className="mono">.venv</span> folder. It only has to happen once.
        </p>
        <div className="setup-why"><HardDrive size={14} /> {status.error}</div>
        <button
          className="btn primary lg"
          disabled={install.running}
          onClick={async () => {
            if (await store.install()) onDone();
          }}
        >
          <Download size={16} /> {install.running ? "Installing…" : install.failed ? "Try again" : "Install"}
        </button>
      </section>
      {install.failed && (
        <div className="alert bad">
          <XCircle size={16} className="alert-icon" />
          <div className="grow">Install failed. The terminal below shows why.</div>
        </div>
      )}
      <section className="term-card">
        <header className="term-head">
          <SquareTerminal size={14} />
          <span>Install log</span>
          <span className="grow" />
          {install.running && <span className="term-live"><i className="pulse" /> installing</span>}
        </header>
        <Terminal chunks={install.chunks} />
      </section>
    </div>
  );
}
