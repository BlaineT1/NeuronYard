import { useEffect, useState } from "react";
import { Download, HardDrive, SquareTerminal, XCircle } from "lucide-react";
import type { SetupStatus } from "../../../shared/types";
import { Terminal } from "../components/Terminal";
import { LogoMark } from "../components/ui";

/** Shown when the Python environment is missing: installs PyTorch and friends. */
export function Setup({ status, onDone }: { status: SetupStatus; onDone: () => void }) {
  const [chunks] = useState<string[]>([]);
  const [, force] = useState(0);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  useEffect(
    () =>
      window.ny.onSetupLine((l) => {
        chunks.push(l + "\r\n");
        force((x) => x + 1);
      }),
    [chunks],
  );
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
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            setFailed(false);
            const ok = await window.ny.installSetup();
            setBusy(false);
            if (ok) onDone();
            else setFailed(true);
          }}
        >
          <Download size={16} /> {busy ? "Installing…" : "Install"}
        </button>
      </section>
      {failed && (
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
          {busy && <span className="term-live"><i className="pulse" /> installing</span>}
        </header>
        <Terminal chunks={chunks} />
      </section>
    </div>
  );
}
