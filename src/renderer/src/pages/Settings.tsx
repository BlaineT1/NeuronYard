import { useEffect, useState } from "react";
import { Cpu, KeyRound, RefreshCw, ShieldCheck } from "lucide-react";
import type { ApiKeyStatus, SetupStatus } from "../../../shared/types";
import { Card, errText, StatusBadge } from "../components/ui";

export function Settings({ setup, onRecheck }: { setup: SetupStatus | null; onRecheck: () => void }) {
  const [status, setStatus] = useState<ApiKeyStatus | null>(null);
  const [key, setKey] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const refresh = () => void window.ny.keyStatus().then(setStatus);
  useEffect(refresh, []);

  return (
    <div className="page narrow">
      <header className="page-head">
        <div>
          <div className="eyebrow">Preferences</div>
          <h1>Settings</h1>
        </div>
      </header>

      <Card
        title="Claude API key"
        icon={KeyRound}
        right={status && <StatusBadge status={status.source === "none" ? "stopped" : "done"} label={status.source === "saved" ? "Saved" : status.source === "env" ? "From environment" : "Not set"} small />}
      >
        <div className="setting-note">
          <ShieldCheck size={16} />
          <p>NeuronYard uses Claude only to write each AI's training code. Training and answering run on your own computer, without the key.</p>
        </div>
        <p className="muted small" style={{ margin: "14px 0 10px" }}>
          {status?.source === "saved" && "A key is saved on this computer, encrypted by Windows."}
          {status?.source === "env" && "Using the ANTHROPIC_API_KEY environment variable."}
          {status?.source === "none" && "No key yet. Paste one below, or set the ANTHROPIC_API_KEY environment variable and restart."}
        </p>
        <div className="row">
          <input className="grow mono" style={{ width: "auto" }} type="password" aria-label="Claude API key" autoComplete="off" spellCheck={false} value={key} placeholder="sk-ant-…" onChange={(e) => setKey(e.target.value)} />
          <button
            className="btn primary"
            disabled={!key.trim()}
            onClick={async () => {
              try {
                await window.ny.saveKey(key.trim());
                setKey("");
                setMsg("Saved.");
                refresh();
              } catch (e) {
                setMsg(errText(e));
              }
            }}
          >
            Save key
          </button>
          {status?.source === "saved" && (
            <button
              className="btn"
              onClick={async () => {
                try {
                  await window.ny.clearKey();
                  setMsg("Removed.");
                } catch (e) {
                  setMsg(errText(e));
                }
                refresh();
              }}
            >
              Remove
            </button>
          )}
        </div>
        {msg && <div className="hint" style={{ marginTop: 8 }}>{msg}</div>}
        <p className="hint" style={{ marginTop: 10 }}>Get a key at console.anthropic.com → API keys.</p>
      </Card>

      <Card title="Python and GPU" icon={Cpu} right={<button className="btn sm" onClick={onRecheck}><RefreshCw size={13} /> Check again</button>}>
        {setup?.ok ? (
          <div className="sys-list">
            {setup.devices.map((d) => (
              <div key={d.id} className="sys-row">
                <span className="device-kind">{d.id}</span>
                <b className="grow">{d.name}</b>
                <span className="num muted">{d.memory_gb ? `${d.memory_gb} GB` : ""}</span>
              </div>
            ))}
            <div className="sys-row"><span className="muted-2 grow">PyTorch</span><span className="num">{setup.torch}</span></div>
            <div className="sys-row"><span className="muted-2 grow">CUDA</span><span className="num">{setup.cuda ?? "none"}</span></div>
            <div className="sys-row"><span className="muted-2 grow">Python</span><span className="num small ellipsis" style={{ maxWidth: 480 }}>{setup.python}</span></div>
          </div>
        ) : (
          <div className="alert warn"><div>{setup?.error ?? "Checking…"}</div></div>
        )}
      </Card>
    </div>
  );
}
