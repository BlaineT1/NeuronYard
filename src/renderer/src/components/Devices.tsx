import { Thermometer, Zap } from "lucide-react";
import { useStore } from "../store";
import { Meter, Sparkline } from "./ui";

/** Live GPU / CPU / RAM. `active` is the torch device the run uses, e.g. "cuda:0". */
export function Devices({ active }: { active?: string | null }) {
  const stats = useStore((s) => s.gpu);
  const hist = useStore((s) => s.gpuHist);
  const activeIndex = active?.startsWith("cuda") ? Number(active.split(":")[1] ?? 0) : null;
  if (!stats) return <div className="muted small">Reading devices…</div>;
  return (
    <div className="devices">
      {stats.gpus.map((g) => (
        <div key={g.index} className={`device ${activeIndex === g.index ? "in-use" : ""}`}>
          <div className="device-head">
            <span className="device-kind">GPU {g.index}</span>
            <b className="grow ellipsis">{g.name.replace("NVIDIA GeForce ", "")}</b>
            {activeIndex === g.index && <span className="badge tone-live small"><i className="dot" />training here</span>}
          </div>
          <div className="device-util">
            <div>
              <div className="device-util-num num">{g.util}<span>%</span></div>
              <div className="stat-sub">in use</div>
            </div>
            {g.index === 0 && <Sparkline values={hist.length > 1 ? hist : [0, 0]} min={0} max={100} height={52} color="#2dd4ee" className="device-spark" />}
          </div>
          <Meter label="Memory" value={g.memUsedMb} max={g.memTotalMb} detail={`${(g.memUsedMb / 1024).toFixed(1)} / ${(g.memTotalMb / 1024).toFixed(1)} GB`} />
          <div className="device-foot">
            <span><Thermometer size={12} /> <b className="num">{Math.round(g.tempC)}°C</b></span>
            {g.powerW != null && <span><Zap size={12} /> <b className="num">{Math.round(g.powerW)} W</b></span>}
          </div>
        </div>
      ))}
      {stats.gpus.length === 0 && <div className="muted small">No NVIDIA GPU found by nvidia-smi.</div>}
      <div className={`device compact ${active === "cpu" ? "in-use" : ""}`}>
        <div className="device-head">
          <span className="device-kind">CPU</span>
          <b className="grow">System</b>
          {active === "cpu" && <span className="badge tone-live small"><i className="dot" />training here</span>}
        </div>
        <Meter label="Processor" value={stats.cpuPercent} max={100} detail={`${stats.cpuPercent}%`} tone="green" />
        <Meter label="Memory" value={stats.ramUsedGb} max={stats.ramTotalGb} detail={`${stats.ramUsedGb.toFixed(1)} / ${stats.ramTotalGb.toFixed(0)} GB`} tone="green" />
      </div>
    </div>
  );
}
