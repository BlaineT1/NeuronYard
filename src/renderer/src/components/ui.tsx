// Small building blocks shared by every screen.
import { useEffect, useId, useRef, useState, type ReactNode, type RefObject } from "react";
import { Check, Copy, FlaskConical, Image as ImageIcon, MessageSquareText, Tags, X, type LucideIcon } from "lucide-react";
import type { AIKind, Direction } from "../../../shared/types";
import { fmtMetric } from "../format";

// ---------------------------------------------------------------- brand

/** NeuronYard's mark: a hexagon of nodes around a centre node, matching the app icon (build/icon-source.png). */
const HEX: [number, number][] = [
  [16, 7], // top
  [25.5, 11.5], // upper right
  [25.5, 20.5], // lower right
  [16, 25], // bottom
  [6.5, 20.5], // lower left
  [6.5, 11.5], // upper left
];

export function LogoMark({ size = 28 }: { size?: number }) {
  const id = useId();
  const node = `url(#${id}n)`;
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden style={{ overflow: "visible" }}>
      <defs>
        <radialGradient id={`${id}n`} cx="0.38" cy="0.28" r="0.8">
          <stop offset="0" stopColor="#f3eeff" />
          <stop offset="0.45" stopColor="#b49cff" />
          <stop offset="1" stopColor="#7c4dff" />
        </radialGradient>
        <filter id={`${id}glow`} x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="1.1" />
        </filter>
      </defs>
      <g stroke="#9479ff" strokeWidth="1.15" strokeLinecap="round">
        {HEX.map(([x, y], i) => {
          const [nx, ny] = HEX[(i + 1) % HEX.length];
          return <line key={`e${i}`} x1={x} y1={y} x2={nx} y2={ny} />;
        })}
        {HEX.map(([x, y], i) => (
          <line key={`s${i}`} x1={16} y1={16} x2={x} y2={y} />
        ))}
      </g>
      <g fill="#7c4dff" opacity="0.55" filter={`url(#${id}glow)`}>
        {HEX.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={2.6} />)}
        <circle cx={16} cy={16} r={2.9} />
      </g>
      {HEX.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={2.6} fill={node} />)}
      <circle cx={16} cy={16} r={2.9} fill={node} />
    </svg>
  );
}

// ---------------------------------------------------------------- AI kinds

export const KIND: Record<AIKind, { label: string; icon: LucideIcon; tone: string }> = {
  chatbot: { label: "Chatbot", icon: MessageSquareText, tone: "violet" },
  "text-classifier": { label: "Text classifier", icon: Tags, tone: "amber" },
  "image-classifier": { label: "Image classifier", icon: ImageIcon, tone: "pink" },
  custom: { label: "Custom", icon: FlaskConical, tone: "cyan" },
};

export function KindIcon({ kind, size = 32 }: { kind?: AIKind; size?: number }) {
  const k = KIND[kind ?? "custom"];
  const Icon = k.icon;
  return (
    <span className={`kind-icon tone-${k.tone}`} style={{ width: size, height: size, borderRadius: size * 0.3 }}>
      <Icon size={Math.round(size * 0.5)} strokeWidth={1.8} />
    </span>
  );
}

// ---------------------------------------------------------------- status

export type RunStatus = "training" | "done" | "stopped" | "failed" | "writing" | "ready" | "new";
const STATUS_LABEL: Record<RunStatus, string> = {
  training: "Training",
  done: "Done",
  stopped: "Stopped",
  failed: "Failed",
  writing: "Writing code",
  ready: "Ready for V1",
  new: "No code yet",
};
const STATUS_TONE: Record<RunStatus, string> = { training: "live", writing: "live", done: "good", stopped: "warn", failed: "bad", ready: "accent", new: "muted" };

export function StatusBadge({ status, label, small }: { status: RunStatus; label?: string; small?: boolean }) {
  return (
    <span className={`badge tone-${STATUS_TONE[status]} ${small ? "small" : ""}`}>
      <i className="dot" />
      {label ?? STATUS_LABEL[status]}
    </span>
  );
}

/** "▼ 12.4%" coloured by whether the change is an improvement. */
export function Delta({ prev, cur, direction = "lower", small }: { prev?: number | null; cur?: number | null; direction?: Direction; small?: boolean }) {
  if (prev == null || cur == null || !Number.isFinite(prev) || !Number.isFinite(cur)) return null;
  const d = cur - prev;
  if (Math.abs(d) < 1e-12) return <span className={`delta flat ${small ? "small" : ""}`}>no change</span>;
  const better = direction === "higher" ? d > 0 : d < 0;
  const rel = prev !== 0 ? Math.abs(d / prev) * 100 : null;
  return (
    <span className={`delta ${better ? "up" : "down"} ${small ? "small" : ""}`} title={`${fmtMetric(prev)} → ${fmtMetric(cur)}`}>
      {d < 0 ? "▼" : "▲"} {rel != null ? `${rel < 10 ? rel.toFixed(1) : rel.toFixed(0)}%` : fmtMetric(Math.abs(d))}
    </span>
  );
}

// ---------------------------------------------------------------- layout

export function Card({ title, icon: Icon, right, children, className, flush }: {
  title?: ReactNode;
  icon?: LucideIcon;
  right?: ReactNode;
  children?: ReactNode;
  className?: string;
  flush?: boolean;
}) {
  return (
    <section className={`card ${flush ? "flush" : ""} ${className ?? ""}`}>
      {(title || right) && (
        <header className="card-head">
          {Icon && <Icon size={15} strokeWidth={1.9} className="card-icon" />}
          <h3>{title}</h3>
          <div className="grow" />
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, sub, children, accent }: { label: string; value: ReactNode; sub?: ReactNode; children?: ReactNode; accent?: boolean }) {
  return (
    <div className={`stat ${accent ? "accent" : ""}`}>
      <div className="stat-label">{label}</div>
      <div className="stat-value" title={typeof value === "string" ? value : undefined}>{value}</div>
      {sub != null && <div className="stat-sub">{sub}</div>}
      {children}
    </div>
  );
}

export function Meter({ label, value, max, detail, tone }: { label: string; value: number; max: number; detail: string; tone?: string }) {
  const f = max > 0 ? Math.min(1, Math.max(0, value / max)) : 0;
  return (
    <div className="meter">
      <div className="meter-top">
        <span>{label}</span>
        <span className="num">{detail}</span>
      </div>
      <div className="meter-track">
        <div className={`meter-fill ${tone ?? ""} ${f > 0.92 ? "hot" : ""}`} style={{ width: `${f * 100}%` }} />
      </div>
    </div>
  );
}

export function Switch({ checked, onChange, disabled, label }: { checked: boolean; onChange: (v: boolean) => void; disabled?: boolean; label: ReactNode }) {
  return (
    <label className={`switch ${disabled ? "disabled" : ""}`}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="switch-track"><span className="switch-thumb" /></span>
      <span>{label}</span>
    </label>
  );
}

// ---------------------------------------------------------------- tiny charts

export function useSize(ref: RefObject<HTMLElement | null>) {
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const read = () => setSize((s) => (s.w === el.clientWidth && s.h === el.clientHeight ? s : { w: el.clientWidth, h: el.clientHeight }));
    const ro = new ResizeObserver(read);
    ro.observe(el);
    read();
    return () => ro.disconnect();
  }, [ref]);
  return size;
}

/** A small trend line with a soft fill. Scales to its box. */
export function Sparkline({ values, height = 40, color = "#8b7cff", min, max, className }: {
  values: number[];
  height?: number;
  color?: string;
  min?: number;
  max?: number;
  className?: string;
}) {
  const id = useId();
  const v = values.filter(Number.isFinite);
  if (v.length < 2) return <div className={`sparkline empty ${className ?? ""}`} style={{ height }} />;
  const lo = min ?? v.reduce((a, b) => (b < a ? b : a), Infinity);
  const hi = max ?? v.reduce((a, b) => (b > a ? b : a), -Infinity);
  const span = hi - lo || 1;
  const W = 100;
  const pts = v.map((y, i) => [(i / (v.length - 1)) * W, 2 + (1 - (y - lo) / span) * (height - 4)] as const);
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`).join("");
  return (
    <svg className={`sparkline ${className ?? ""}`} viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" style={{ height }}>
      <defs>
        <linearGradient id={`${id}f`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={color} stopOpacity="0.32" />
          <stop offset="1" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={`${line}L${W},${height}L0,${height}Z`} fill={`url(#${id}f)`} />
      <path d={line} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
    </svg>
  );
}

export function ProgressRing({ value, size = 132, stroke = 9, children }: { value: number; size?: number; stroke?: number; children?: ReactNode }) {
  const id = useId();
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const f = Math.max(0, Math.min(1, value));
  return (
    <div className="ring" style={{ width: size, height: size }}>
      <svg width={size} height={size}>
        <defs>
          <linearGradient id={`${id}r`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#b39dff" />
            <stop offset="0.55" stopColor="#6d8bff" />
            <stop offset="1" stopColor="#2dd4ee" />
          </linearGradient>
        </defs>
        <circle cx={size / 2} cy={size / 2} r={r} className="ring-track" strokeWidth={stroke} fill="none" />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={`url(#${id}r)`}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${c * f} ${c}`}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
          className="ring-fill"
        />
      </svg>
      <div className="ring-center">{children}</div>
    </div>
  );
}

/** Keeps a ref'd element's size for charts that draw at real pixel size. */
export function useMeasured<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const size = useSize(ref);
  return [ref, size] as const;
}

// ---------------------------------------------------------------- errors and dialogs

/** Strip Electron's "Error invoking remote method ..." prefix from an IPC error. */
export function errText(e: unknown): string {
  const m = e instanceof Error ? e.message : String(e);
  return m.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
}

/** An error message with Copy and (optionally) Dismiss buttons. */
export function ErrorBox({ title, text, onDismiss, children, max = 4000 }: { title?: ReactNode; text: string; onDismiss?: () => void; children?: ReactNode; max?: number }) {
  const [copied, setCopied] = useState(false);
  const long = text.length > 160 || text.includes("\n");
  return (
    <div className="alert bad" role="alert">
      <div className="grow min0">
        {title && <b>{title} </b>}
        {long ? <pre className="err">{text.length > max ? `…${text.slice(-max)}` : text}</pre> : text}
        {children}
      </div>
      <div className="alert-tools">
        <button
          className="btn ghost icon sm"
          title={copied ? "Copied" : "Copy the full error"}
          aria-label="Copy the full error"
          onClick={() => {
            void navigator.clipboard.writeText(text);
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          }}
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
        </button>
        {onDismiss && (
          <button className="btn ghost icon sm" title="Dismiss" aria-label="Dismiss" onClick={onDismiss}>
            <X size={14} />
          </button>
        )}
      </div>
    </div>
  );
}

/**
 * Makes a modal behave: focus moves into it, Tab stays inside it, Esc closes it,
 * and focus goes back to where it was when it closes.
 */
export function useDialog(ref: RefObject<HTMLElement | null>, onClose: () => void, active = true) {
  const close = useRef(onClose);
  close.current = onClose;
  // Remember what had focus before the dialog first rendered (its autofocus field takes focus on mount,
  // before effects run), so closing can give it back.
  const opener = useRef<HTMLElement | null | undefined>(undefined);
  if (opener.current === undefined) opener.current = document.activeElement as HTMLElement | null;
  useEffect(() => {
    if (!active) return;
    const el = ref.current;
    const before = opener.current;
    const focusables = () =>
      el ? [...el.querySelectorAll<HTMLElement>('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')].filter((x) => x.offsetParent !== null) : [];
    if (el && !el.contains(document.activeElement)) (el.querySelector<HTMLElement>("[autofocus]") ?? focusables()[0] ?? el).focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close.current();
      } else if (e.key === "Tab" && el) {
        const f = focusables();
        if (!f.length) return;
        if (!el.contains(document.activeElement)) {
          e.preventDefault();
          f[0].focus();
          return;
        }
        const first = f[0];
        const last = f[f.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      if (before && before !== document.body && document.contains(before)) before.focus?.();
    };
  }, [ref, active]);
}
