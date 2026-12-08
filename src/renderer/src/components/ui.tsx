// Small building blocks shared by every screen.
import { useEffect, useId, useRef, useState, type ReactNode, type RefObject } from "react";
import { FlaskConical, Image as ImageIcon, MessageSquareText, Tags, type LucideIcon } from "lucide-react";
import type { AIKind, Direction } from "../../../shared/types";
import { fmtMetric } from "../format";

// ---------------------------------------------------------------- brand

/** NeuronYard's mark: a tiny 3-4-2 network. */
export function LogoMark({ size = 28 }: { size?: number }) {
  const id = useId();
  const cols: [number, number[]][] = [
    [7, [9, 16, 23]],
    [16, [5.5, 12, 20, 26.5]],
    [25, [12, 20]],
  ];
  const nodes = cols.map(([x, ys]) => ys.map((y) => [x, y] as const));
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      <defs>
        <linearGradient id={`${id}g`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#b39dff" />
          <stop offset="0.5" stopColor="#6d8bff" />
          <stop offset="1" stopColor="#2dd4ee" />
        </linearGradient>
      </defs>
      <g stroke={`url(#${id}g)`} strokeWidth="0.9" opacity="0.55">
        {nodes.slice(0, -1).map((a, i) => a.flatMap(([x1, y1]) => nodes[i + 1].map(([x2, y2]) => <line key={`${i}${x1}${y1}${x2}${y2}`} x1={x1} y1={y1} x2={x2} y2={y2} />)))}
      </g>
      {nodes.flat().map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r={x === 25 ? 2.9 : 2.4} fill={`url(#${id}g)`} />
      ))}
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
  const lo = min ?? Math.min(...v);
  const hi = max ?? Math.max(...v);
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
