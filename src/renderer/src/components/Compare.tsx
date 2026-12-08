import { ArrowRight, CornerDownRight } from "lucide-react";
import type { Direction, Sample, VersionMetrics } from "../../../shared/types";
import { fmtCount, fmtDuration, fmtMetric } from "../format";
import { Delta } from "./ui";

/** What we know about one side of the comparison (a finished version, or the live run). */
export interface Side {
  label: string;
  metrics: Record<string, number>;
  directions: Record<string, Direction>;
  params?: number | null;
  data?: Record<string, unknown>;
  elapsed?: number | null;
  steps?: number | null;
  cfg?: VersionMetrics["cfg"];
  live?: boolean;
}

export function sideFromVersion(m: VersionMetrics): Side {
  return {
    label: `V${m.version}`,
    metrics: m.final_metrics ?? lastEval(m),
    directions: m.directions ?? {},
    params: m.params,
    data: m.data,
    elapsed: m.elapsed ?? null,
    steps: m.steps_done ?? null,
    cfg: m.cfg,
  };
}

function lastEval(m: VersionMetrics): Record<string, number> {
  const e = m.history?.eval;
  return e && e.length ? e[e.length - 1][1] : {};
}

const dataSize = (d?: Record<string, unknown>) => {
  if (!d) return null;
  const n = (d.tokens ?? d.examples) as number | undefined;
  return n == null ? null : `${fmtCount(n)} ${d.tokens != null ? (d.unit as string) ?? "tokens" : "examples"}`;
};

interface Row {
  label: string;
  hint?: string;
  prev: string;
  cur: string;
  a?: number;
  b?: number;
  dir?: Direction;
  main?: boolean;
}

function metricRows(prev: Side, cur: Side, headline?: string | null): Row[] {
  const keys = Array.from(new Set([...Object.keys(cur.metrics), ...Object.keys(prev.metrics)]));
  if (headline) keys.sort((a, b) => (a === headline ? -1 : b === headline ? 1 : 0));
  return keys.map((k) => {
    const dir = cur.directions[k] ?? prev.directions[k] ?? "lower";
    return { label: k, hint: dir === "higher" ? "higher is better" : "lower is better", prev: fmtMetric(prev.metrics[k]), cur: fmtMetric(cur.metrics[k]), a: prev.metrics[k], b: cur.metrics[k], dir, main: k === headline };
  });
}

function settingChanges(prev: Side, cur: Side): string[] {
  if (!prev.cfg || !cur.cfg) return [];
  const out: string[] = [];
  const cmp = (a: Record<string, unknown>, b: Record<string, unknown>) => {
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
      if (["labels", "test_prompts", "init_from"].includes(k)) continue;
      const x = JSON.stringify(a[k]);
      const y = JSON.stringify(b[k]);
      if (x !== y) out.push(`${k.replace(/_/g, " ")} ${x ?? "—"} → ${y ?? "—"}`);
    }
  };
  cmp(prev.cfg.train as unknown as Record<string, unknown>, cur.cfg.train as unknown as Record<string, unknown>);
  cmp(prev.cfg.model, cur.cfg.model);
  if (JSON.stringify(prev.cfg.data) !== JSON.stringify(cur.cfg.data)) out.push("new data source");
  if (cur.cfg.train.init_from) out.push(`started from V${cur.cfg.train.init_from}'s weights`);
  return out;
}

export function CompareTable({ prev, cur, headline }: { prev: Side | null; cur: Side; headline?: string | null }) {
  if (!prev) {
    return (
      <div className="compare-first">
        <b>This is the first version.</b>
        <span className="muted small">Train again and this panel compares the new version with this one, metric by metric.</span>
      </div>
    );
  }
  const rows: Row[] = [
    ...metricRows(prev, cur, headline),
    { label: "parameters", prev: fmtCount(prev.params), cur: fmtCount(cur.params) },
    { label: "data", prev: dataSize(prev.data) ?? "—", cur: dataSize(cur.data) ?? "—" },
    { label: "steps", prev: fmtCount(prev.steps), cur: fmtCount(cur.steps) },
    { label: "training time", prev: fmtDuration(prev.elapsed), cur: fmtDuration(cur.elapsed) },
  ];
  const changes = settingChanges(prev, cur);
  return (
    <div className="compare">
      <div className="compare-head">
        <span />
        <span className="vbadge muted-badge">{prev.label}</span>
        <span />
        <span className="vbadge">{cur.label}{cur.live && <i className="pulse" title="live" />}</span>
        <span />
      </div>
      {rows.map((r) => (
        <div key={r.label} className={`compare-row ${r.main ? "main" : ""}`} title={r.hint}>
          <span className="compare-label">{r.label}</span>
          <span className="num compare-prev">{r.prev}</span>
          <ArrowRight size={12} className="compare-arrow" />
          <span className="num compare-cur">{r.cur}</span>
          <span className="compare-delta">{r.dir && <Delta prev={r.a} cur={r.b} direction={r.dir} small />}</span>
        </div>
      ))}
      {changes.length > 0 && (
        <div className="changes">
          <div className="stat-label">What changed</div>
          <div className="row">
            {changes.map((c) => (
              <span key={c} className="chip mono">{c}</span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function SampleCompare({ prevLabel, prev, curLabel, cur }: { prevLabel?: string; prev: Sample[]; curLabel: string; cur: Sample[] }) {
  const prompts = Array.from(new Set([...cur.map((s) => s.prompt), ...prev.map((s) => s.prompt)]));
  if (!prompts.length) return null;
  const find = (list: Sample[], p: string) => list.find((s) => s.prompt === p)?.output;
  const two = prev.length > 0;
  return (
    <div className={`samples ${two ? "two" : ""}`}>
      {prompts.map((p) => (
        <div key={p} className="sample">
          <div className="sample-prompt"><CornerDownRight size={13} /> {p}</div>
          <div className="sample-answers">
            {two && (
              <div className="answer old">
                <span className="vbadge muted-badge">{prevLabel}</span>
                <p>{find(prev, p) ?? <span className="muted-2">—</span>}</p>
              </div>
            )}
            <div className="answer new">
              <span className="vbadge">{curLabel}</span>
              <p>{find(cur, p) ?? <span className="muted-2">waiting for the end of training…</span>}</p>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
