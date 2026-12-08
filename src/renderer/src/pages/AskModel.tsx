import { useEffect, useRef, useState } from "react";
import { ArrowUp, Cpu, Trash2 } from "lucide-react";
import type { AIEntry } from "../../../shared/types";
import { KindIcon } from "../components/ui";

interface Turn {
  who: "you" | "ai";
  text: string;
  version?: number;
  ms?: number;
}

export function AskModel({ ai }: { ai: AIEntry }) {
  const usable = ai.versions.filter((v) => v.metrics?.status === "done" || v.metrics?.status === "stopped");
  const [version, setVersion] = useState<number | null>(usable.length ? usable[usable.length - 1].version : null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const end = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLInputElement>(null);
  useEffect(() => {
    // Block body on purpose: newer Chromium returns a Promise from scrollIntoView, and React
    // would try to call a returned value as the effect's cleanup.
    end.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [turns, busy]);

  if (!usable.length || version == null)
    return (
      <div className="empty">
        <KindIcon kind={ai.settings?.kind} size={40} />
        <b>Nothing to talk to yet</b>
        <span className="muted small">Train a version first, then you can try it here.</span>
      </div>
    );

  const name = ai.settings?.name ?? "AI";
  const suggestions = ai.settings?.cfg.train.test_prompts ?? [];
  const send = async (text?: string) => {
    const prompt = (text ?? input).trim();
    if (!prompt || busy) return;
    setInput("");
    setBusy(true);
    setTurns((t) => [...t, { who: "you", text: prompt }]);
    const t0 = performance.now();
    try {
      const out = await window.ny.ask(ai.id, version, prompt);
      setTurns((t) => [...t, { who: "ai", text: out, version, ms: performance.now() - t0 }]);
    } catch (e) {
      setTurns((t) => [...t, { who: "ai", text: `[${e instanceof Error ? e.message.replace(/^Error invoking remote method 'ask': /, "") : e}]`, version }]);
    } finally {
      setBusy(false);
      box.current?.focus();
    }
  };

  return (
    <div className="ask">
      <header className="ask-head">
        <KindIcon kind={ai.settings?.kind} size={30} />
        <div className="grow min0">
          <b>{name}</b>
          <div className="muted-2 small"><Cpu size={11} /> runs on your own GPU · the first answer takes a few seconds while it loads</div>
        </div>
        <select value={version} onChange={(e) => setVersion(Number(e.target.value))} className="ask-version">
          {usable.map((v) => (
            <option key={v.version} value={v.version}>
              V{v.version}
            </option>
          ))}
        </select>
        {turns.length > 0 && (
          <button className="btn ghost icon" title="Clear the conversation" onClick={() => setTurns([])}>
            <Trash2 size={15} />
          </button>
        )}
      </header>
      <div className="ask-log">
        {turns.length === 0 && (
          <div className="ask-empty">
            <KindIcon kind={ai.settings?.kind} size={52} />
            <h2>Talk to {name} V{version}</h2>
            <p className="muted">Each answer is generated on your computer. Try one of the test prompts:</p>
            {suggestions.length > 0 && (
              <div className="ask-suggest">
                {suggestions.map((s) => (
                  <button key={s} className="chip" onClick={() => void send(s)}>{s}</button>
                ))}
              </div>
            )}
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i} className={`turn ${t.who}`}>
            {t.who === "ai" && <KindIcon kind={ai.settings?.kind} size={28} />}
            <div className="turn-body">
              <div className="who">
                {t.who === "you" ? "You" : <>{name} <span className="vbadge">V{t.version}</span></>}
                {t.ms != null && <span className="muted-2"> · {(t.ms / 1000).toFixed(1)}s</span>}
              </div>
              <div className="text">{t.text}</div>
            </div>
          </div>
        ))}
        {busy && (
          <div className="turn ai">
            <KindIcon kind={ai.settings?.kind} size={28} />
            <div className="turn-body">
              <div className="who">{name} <span className="vbadge">V{version}</span></div>
              <div className="text typing"><i /><i /><i /></div>
            </div>
          </div>
        )}
        <div ref={end} />
      </div>
      <form
        className="ask-input"
        onSubmit={(e) => {
          e.preventDefault();
          void send();
        }}
      >
        <input ref={box} value={input} onChange={(e) => setInput(e.target.value)} placeholder={`Message ${name} V${version}…`} autoFocus />
        <button className="btn primary icon send" disabled={busy || !input.trim()} title="Send" aria-label="Send">
          <ArrowUp size={17} strokeWidth={2.4} />
        </button>
      </form>
    </div>
  );
}
