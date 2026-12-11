import { useEffect, useRef, useState } from "react";
import { ArrowUp, CircleStop, Cpu, PauseCircle, Trash2 } from "lucide-react";
import type { AIEntry } from "../../../shared/types";
import { errText, KindIcon } from "../components/ui";
import { store, useStore, type ChatTurn } from "../store";

const NO_TURNS: ChatTurn[] = [];

export function AskModel({ ai, paused }: { ai: AIEntry; paused?: boolean }) {
  const usable = ai.versions.filter((v) => v.metrics?.status === "done" || v.metrics?.status === "stopped");
  const [version, setVersion] = useState<number | null>(usable.length ? usable[usable.length - 1].version : null);
  // Kept in the store, so switching tabs or AIs doesn't clear the conversation.
  const turns = useStore((s) => s.chats[ai.id] ?? NO_TURNS);
  const setTurns = (f: (t: ChatTurn[]) => ChatTurn[]) => store.setChat(ai.id, f(store.get().chats[ai.id] ?? []));
  const [input, setInput] = useState("");
  // The question in flight is kept in the store too, so leaving and reopening the tab doesn't re-enable Send.
  const askingVersion = useStore((s) => s.asking[ai.id]);
  const busy = askingVersion != null;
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
    if (!prompt || busy || paused) return;
    setInput("");
    store.setAsking(ai.id, version);
    setTurns((t) => [...t, { who: "you", text: prompt }]);
    const t0 = performance.now();
    try {
      const out = await window.ny.ask(ai.id, version, prompt);
      setTurns((t) => [...t, { who: "ai", text: out, version, ms: performance.now() - t0 }]);
    } catch (e) {
      setTurns((t) => [...t, { who: "ai", text: errText(e), version, error: true }]);
    } finally {
      store.setAsking(ai.id, null);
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
        <select value={version} onChange={(e) => setVersion(Number(e.target.value))} className="ask-version" aria-label="Version" disabled={busy}>
          {usable.map((v) => (
            <option key={v.version} value={v.version}>
              V{v.version}
            </option>
          ))}
        </select>
        {turns.length > 0 && (
          <button className="btn ghost icon" title="Clear the conversation" aria-label="Clear the conversation" disabled={busy} onClick={() => setTurns(() => [])}>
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
                  <button key={s} className="chip" disabled={paused || busy} onClick={() => void send(s)}>{s}</button>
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
              <div className={t.error ? "text muted-2" : "text"}>{t.error ? `[${t.text}]` : t.text}</div>
            </div>
          </div>
        ))}
        {busy && (
          <div className="turn ai">
            <KindIcon kind={ai.settings?.kind} size={28} />
            <div className="turn-body">
              <div className="who">{name} <span className="vbadge">V{askingVersion ?? version}</span></div>
              <div className="text typing"><i /><i /><i /></div>
            </div>
          </div>
        )}
        <div ref={end} />
      </div>
      {paused && (
        <div className="alert warn">
          <PauseCircle size={16} className="alert-icon" />
          <div className="grow">Chat is paused while training or a smoke test uses the GPU. It's back when that finishes.</div>
        </div>
      )}
      <form
        className="ask-input"
        onSubmit={(e) => {
          e.preventDefault();
          void send();
        }}
      >
        <input ref={box} value={input} onChange={(e) => setInput(e.target.value)} placeholder={paused ? "Paused while the GPU is busy" : `Message ${name} V${version}…`} disabled={paused} autoFocus aria-label={`Message ${name}`} />
        {busy ? (
          <button type="button" className="btn icon send" title="Stop this answer (unloads the model)" aria-label="Stop" onClick={() => void window.ny.closeAsk()}>
            <CircleStop size={17} />
          </button>
        ) : (
          <button className="btn primary icon send" disabled={paused || !input.trim()} title="Send" aria-label="Send">
            <ArrowUp size={17} strokeWidth={2.4} />
          </button>
        )}
      </form>
    </div>
  );
}
