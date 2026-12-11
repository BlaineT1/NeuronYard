import { useId, useState } from "react";
import { fmtCount, fmtMetric } from "../format";
import { useMeasured } from "./ui";

export interface Series {
  label: string;
  points: [number, number][];
  color: string;
  dashed?: boolean;
  /** Fill the area under this line. */
  area?: boolean;
  /** Thin, faint line (raw values behind a smoothed one). */
  faint?: boolean;
}

/** Downsample to at most `n` points, keeping the last one. */
function thin(points: [number, number][], n = 300): [number, number][] {
  if (points.length <= n) return points;
  const step = points.length / n;
  const out: [number, number][] = [];
  for (let i = 0; i < n; i++) out.push(points[Math.floor(i * step)]);
  out.push(points[points.length - 1]);
  return out;
}

/** Light smoothing so noisy training loss reads as a trend. */
export function ema(points: [number, number][], alpha?: number): [number, number][] {
  // Few points: follow closely (early loss drops fast and a slow average lags far behind).
  alpha ??= Math.min(0.5, Math.max(0.03, 10 / Math.max(1, points.length)));
  let s: number | null = null;
  return points.map(([x, y]) => {
    s = s === null ? y : s + alpha * (y - s);
    return [x, s];
  });
}

function nearest(points: [number, number][], x: number) {
  let best: [number, number] | null = null;
  for (const p of points) if (!best || Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p;
  return best;
}

export function LineChart({ series, height = 200, xMax, empty = "Waiting for data…", logY = false, fill = false }: {
  series: Series[];
  height?: number;
  xMax?: number | null;
  empty?: string;
  logY?: boolean;
  /** Grow to fill the parent (a flex column), with `height` as the minimum. */
  fill?: boolean;
}) {
  const id = useId();
  const [ref, size] = useMeasured<HTMLDivElement>();
  const W = size.w;
  const [hoverX, setHoverX] = useState<number | null>(null);
  const ok = (y: number) => Number.isFinite(y) && (!logY || y > 0);
  const all = series.flatMap((s) => s.points).filter(([, y]) => ok(y));
  if (all.length < 2)
    return (
      <div ref={ref} className="chart-empty" style={fill ? { minHeight: height } : { height }}>
        {empty}
      </div>
    );

  const H = fill ? Math.max(height, size.h) : height;
  const pad = { l: 46, r: 12, t: 12, b: 24 };
  const tf = (y: number) => (logY ? Math.log10(y) : y);
  // Plain loops: spreading hundreds of thousands of points into Math.min overflows the stack.
  let x0 = 0;
  let x1 = xMax ?? 0;
  let y0 = Infinity;
  let y1 = -Infinity;
  for (const [x, yRaw] of all) {
    const y = tf(yRaw);
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  if (y1 - y0 < 1e-9) {
    y0 -= 1;
    y1 += 1;
  }
  const padY = (y1 - y0) * 0.08;
  y0 -= padY;
  y1 += padY;
  const iw = Math.max(10, W - pad.l - pad.r);
  const ih = H - pad.t - pad.b;
  const px = (x: number) => pad.l + ((x - x0) / Math.max(1e-9, x1 - x0)) * iw;
  const py = (y: number) => pad.t + (1 - (tf(y) - y0) / (y1 - y0)) * ih;
  const ticks = [0, 1 / 3, 2 / 3, 1].map((f) => y0 + f * (y1 - y0));

  const drawn = series.map((s) => ({ ...s, pts: thin(s.points.filter(([, y]) => ok(y))) }));
  const hx = hoverX == null ? null : x0 + ((hoverX - pad.l) / iw) * (x1 - x0);
  const hits = hx == null ? [] : drawn.filter((s) => !s.faint).map((s) => ({ s, p: nearest(s.pts, hx) })).filter((h) => h.p);
  const tipX = hits.length ? px(hits[0].p![0]) : 0;

  return (
    <div
      ref={ref}
      className="chart-wrap"
      style={fill ? { minHeight: height } : { height: H }}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const x = e.clientX - r.left;
        setHoverX(x >= pad.l && x <= W - pad.r ? x : null);
      }}
      onMouseLeave={() => setHoverX(null)}
    >
      {W > 0 && (
        <svg className="chart" width={W} height={H} role="img" aria-label={chartSummary(series)}>
          <defs>
            {drawn.map((s, i) => (
              <linearGradient key={i} id={`${id}a${i}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor={s.color} stopOpacity="0.28" />
                <stop offset="1" stopColor={s.color} stopOpacity="0" />
              </linearGradient>
            ))}
          </defs>
          {ticks.map((t, i) => {
            const y = pad.t + (1 - (t - y0) / (y1 - y0)) * ih;
            return (
              <g key={i}>
                <line x1={pad.l} x2={W - pad.r} y1={y} y2={y} className="grid" />
                <text x={pad.l - 8} y={y + 3.5} textAnchor="end" className="tick">
                  {fmtMetric(logY ? 10 ** t : t)}
                </text>
              </g>
            );
          })}
          <text x={pad.l} y={H - 6} className="tick">{fmtCount(x0)}</text>
          <text x={pad.l + iw / 2} y={H - 6} textAnchor="middle" className="tick">{fmtCount((x0 + x1) / 2)}</text>
          <text x={W - pad.r} y={H - 6} textAnchor="end" className="tick">{fmtCount(x1)}</text>
          {drawn.map((s, i) => {
            if (!s.pts.length) return null;
            const d = s.pts.map(([x, y], j) => `${j ? "L" : "M"}${px(x).toFixed(1)},${py(y).toFixed(1)}`).join("");
            const last = s.pts[s.pts.length - 1];
            const first = s.pts[0];
            return (
              <g key={s.label}>
                {s.area && <path d={`${d}L${px(last[0]).toFixed(1)},${pad.t + ih}L${px(first[0]).toFixed(1)},${pad.t + ih}Z`} fill={`url(#${id}a${i})`} />}
                <path
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={s.faint ? 1 : 2}
                  strokeOpacity={s.faint ? 0.35 : 1}
                  strokeDasharray={s.dashed ? "5 5" : undefined}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
                {!s.faint && !s.dashed && s.pts.length < 30 && s.pts.map(([x, y], j) => <circle key={j} cx={px(x)} cy={py(y)} r={2.4} fill="var(--surface)" stroke={s.color} strokeWidth={1.6} />)}
                {!s.faint && !s.dashed && (
                  <>
                    <circle cx={px(last[0])} cy={py(last[1])} r={7} fill={s.color} opacity={0.18} />
                    <circle cx={px(last[0])} cy={py(last[1])} r={3.4} fill={s.color} />
                  </>
                )}
              </g>
            );
          })}
          {hits.length > 0 && (
            <g>
              <line x1={tipX} x2={tipX} y1={pad.t} y2={pad.t + ih} className="crosshair" />
              {hits.map(({ s, p }) => (
                <circle key={s.label} cx={px(p![0])} cy={py(p![1])} r={4} fill="var(--bg)" stroke={s.color} strokeWidth={2} />
              ))}
            </g>
          )}
        </svg>
      )}
      {hits.length > 0 && (
        <div className="chart-tip" style={{ left: Math.min(tipX + 12, W - 170), top: pad.t }}>
          <div className="chart-tip-x">step {fmtCount(hits[0].p![0])}</div>
          {hits.map(({ s, p }) => (
            <div key={s.label} className="chart-tip-row">
              <i style={{ background: s.color }} />
              <span>{s.label}</span>
              <b>{fmtMetric(p![1])}</b>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function Legend({ series }: { series: Series[] }) {
  return (
    <div className="legend">
      {series.map((s) => (
        <span key={s.label}>
          <i className={s.dashed ? "dashed" : ""} style={{ background: s.dashed ? undefined : s.color, borderColor: s.color }} />
          {s.label}
        </span>
      ))}
    </div>
  );
}

/** A one-line text version of a chart for screen readers: each series' latest value. */
function chartSummary(series: { label: string; points: [number, number][] }[]): string {
  return series
    .filter((s) => s.points.length)
    .map((s) => {
      const [x, y] = s.points[s.points.length - 1];
      return `${s.label}: ${Number.isFinite(y) ? y.toPrecision(4) : "n/a"} at step ${x}`;
    })
    .join("; ");
}
