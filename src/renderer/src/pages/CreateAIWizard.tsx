import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { AlertTriangle, ArrowLeft, ArrowRight, Check, Cpu, Database, FolderOpen, KeyRound, Rocket, Settings2, SlidersHorizontal, Sprout, Wand2, X } from "lucide-react";
import type { AIKind, ApiKeyStatus, Approach, DataSource, Device, Hardware, TrainCfg, WizardInput } from "../../../shared/types";
import { DataPicker } from "../components/DataPicker";
import { errText, KIND, KindIcon, LogoMark, useDialog } from "../components/ui";
import { fmtCount } from "../format";
import { BASE_MODELS, baseModelVram, estimateTransformer, hardwareFor, recommendedBase, recommendedSize, sizePresets, type Arch, type SizeKey, type SizePreset } from "../sizing";
import { useStore } from "../store";

const KINDS: { kind: AIKind; text: string }[] = [
  { kind: "chatbot", text: "Talks back. Train it from scratch or teach a small open model your style." },
  { kind: "text-classifier", text: "Sorts text into labels: sentiment, topic, spam…" },
  { kind: "image-classifier", text: "Tells what's in a picture, from folders of labelled images." },
  { kind: "custom", text: "Describe it in your own words and Claude designs it." },
];

const DEFAULT_PROMPTS: Record<AIKind, string> = {
  chatbot: "Hi! Who are you?\nHow was your day?\nTell me a joke.\nWhat is 2 + 2?",
  "text-classifier": "I loved every minute of it!\nThis was a total waste of money.\nIt arrived on Tuesday.",
  "image-classifier": "",
  custom: "",
};

function defaultTrain(kind: AIKind, approach: Approach): TrainCfg {
  if (kind === "chatbot" && approach === "finetune") return { steps: 600, lr: 2e-4, batch_size: 8, eval_every: 60, device: "auto" };
  if (kind === "chatbot") return { steps: 3000, lr: 1e-3, batch_size: 32, eval_every: 300, device: "auto" };
  if (kind === "text-classifier") return { steps: 1500, lr: 5e-4, batch_size: 32, eval_every: 150, device: "auto" };
  if (kind === "image-classifier") return { steps: 2000, lr: 1e-3, batch_size: 64, eval_every: 200, device: "auto" };
  return { steps: 2000, lr: 3e-4, batch_size: 32, eval_every: 200, device: "auto" };
}

const STEPS = [
  { short: "What", sub: "Name and kind" },
  { short: "Where", sub: "Its folder" },
  { short: "Data", sub: "What it learns from" },
  { short: "Settings", sub: "Size and training" },
  { short: "Review", sub: "Check and generate" },
];

/** Whole numbers of at least 1 (empty inputs arrive as 0 and are caught here). */
const posInt = (v: number) => Number.isInteger(v) && v >= 1;

export function CreateAIWizard({ devices, onCancel, onCreated, onOpenSettings, hidden }: {
  devices: Device[];
  onCancel: () => void;
  onCreated: (id: string) => void;
  onOpenSettings: () => void;
  hidden?: boolean; // kept mounted (with everything typed so far) while Settings is open
}) {
  const [step, setStep] = useState(0);
  const [name, setName] = useState("");
  const [kind, setKind] = useState<AIKind>("chatbot");
  const [approach, setApproach] = useState<Approach>("scratch");
  const [description, setDescription] = useState("");
  const [folder, setFolder] = useState("");
  const [folderTouched, setFolderTouched] = useState(false);
  const [data, setData] = useState<DataSource>({ source: "local", path: "" });
  // A size key follows the presets, which change with the device and batch size; "custom" keeps the user's own numbers.
  const [size, setSize] = useState<SizeKey | "custom">("medium");
  const [scratchCustom, setScratchCustom] = useState<Arch>({ layers: 6, width: 384, heads: 6 });
  const [context, setContext] = useState(256);
  const [base, setBase] = useState<string | null>(null); // null = the recommended model for this device
  const [lora, setLora] = useState(16);
  const [maxLen, setMaxLen] = useState(512);
  const [clsSize, setClsSize] = useState<SizeKey | "custom">("small");
  const [clsCustom, setClsCustom] = useState<Arch>({ layers: 3, width: 256, heads: 4 });
  const [clsMaxLen, setClsMaxLen] = useState(256);
  const [customSize, setCustomSize] = useState<"small" | "medium" | "large">("medium");
  const [train, setTrain] = useState<TrainCfg>(defaultTrain("chatbot", "scratch"));
  const [lr, setLr] = useState(String(train.lr));
  const [prompts, setPrompts] = useState(DEFAULT_PROMPTS.chatbot);
  const [instructions, setInstructions] = useState("");
  const [advanced, setAdvanced] = useState(false);
  const [keyStatus, setKeyStatus] = useState<ApiKeyStatus | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [folderProblem, setFolderProblem] = useState<string | null>(null);
  // Fields the user changed keep their values when the kind or approach changes.
  const [touched, setTouched] = useState<Set<"steps" | "lr" | "batch_size" | "eval_every">>(new Set());
  const touch = (k: "steps" | "lr" | "batch_size" | "eval_every") => setTouched((t) => (t.has(k) ? t : new Set(t).add(k)));
  const [promptsTouched, setPromptsTouched] = useState(false);
  const dialog = useRef<HTMLDivElement>(null);
  const busyRun = useStore((st) => !!st.run?.running);
  const busyGen = useStore((st) => Object.values(st.codegen).some((c) => c.running));

  useEffect(() => {
    if (!hidden) void window.ny.keyStatus().then(setKeyStatus);
  }, [hidden]);
  useEffect(() => {
    if (!folderTouched) void window.ny.defaultFolder(name).then(setFolder);
  }, [name, folderTouched]);
  useEffect(() => {
    const t = defaultTrain(kind, approach);
    // Only the fields the user hasn't changed take the new kind's defaults.
    setTrain((cur) => ({
      ...t,
      device: cur.device,
      steps: touched.has("steps") ? cur.steps : t.steps,
      batch_size: touched.has("batch_size") ? cur.batch_size : t.batch_size,
      eval_every: touched.has("eval_every") || touched.has("steps") ? cur.eval_every : t.eval_every,
    }));
    if (!touched.has("lr")) setLr(String(t.lr));
    if (!promptsTouched) setPrompts(DEFAULT_PROMPTS[kind]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, approach]);
  // Check the folder as soon as it is chosen, not only at the last step.
  useEffect(() => {
    if (!folder.trim()) return setFolderProblem(null);
    let live = true;
    const t = setTimeout(() => void window.ny.checkFolder(folder.trim()).then((p) => live && setFolderProblem(p)), 250);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [folder]);

  const dirty = !!(name.trim() || description.trim() || (data.source === "local" ? data.path : data.id) || instructions.trim());
  const requestClose = () => {
    if (submitting) return;
    if (dirty && !window.confirm("Close Create AI? What you entered will be lost.")) return;
    onCancel();
  };
  useDialog(dialog, requestClose, !hidden);

  const hw = useMemo(() => hardwareFor(train.device, devices), [train.device, devices]);
  const live = useStore((st) => st.gpu);
  const chatPresets = useMemo(() => sizePresets("chat", context, train.batch_size, hw), [context, train.batch_size, hw]);
  const clsPresets = useMemo(() => sizePresets("cls", clsMaxLen, train.batch_size, hw), [clsMaxLen, train.batch_size, hw]);
  const chatRec = recommendedSize(chatPresets, "chat");
  const clsRec = recommendedSize(clsPresets, "cls");
  const presetFor = (list: SizePreset[], key: SizeKey | "custom", rec: SizeKey) => list.find((p) => p.key === key) ?? list.find((p) => p.key === rec)!;
  const chatPreset = presetFor(chatPresets, size, chatRec);
  const clsPreset = presetFor(clsPresets, clsSize, clsRec);
  const scratch: Arch & { context: number } = { ...(size === "custom" ? scratchCustom : chatPreset.arch), context };
  const cls: Arch = clsSize === "custom" ? clsCustom : clsPreset.arch;
  const recBase = recommendedBase(hw, train.batch_size, maxLen);
  const baseId = base ?? recBase;

  const model: Record<string, unknown> = useMemo(() => {
    if (kind === "chatbot" && approach === "finetune") return { base_model: baseId, lora_rank: lora, max_len: maxLen };
    if (kind === "chatbot") return { size: size === "custom" ? "custom" : chatPreset.key, ...scratch };
    if (kind === "text-classifier") return { size: clsSize === "custom" ? "custom" : clsPreset.key, width: cls.width, layers: cls.layers, heads: cls.heads, max_len: clsMaxLen };
    return { size: customSize };
  }, [kind, approach, baseId, lora, maxLen, size, chatPreset, scratch.layers, scratch.width, scratch.heads, context, clsSize, clsPreset, cls, clsMaxLen, customSize]);

  const estimate = useMemo(() => {
    const onGpu = hw?.kind !== "cpu";
    if (kind === "chatbot" && approach === "finetune") {
      const b = BASE_MODELS.find((m) => m.id === baseId);
      return b ? { params: b.params, vramGb: baseModelVram(b.vramGb, train.batch_size, maxLen) } : null;
    }
    if (kind === "chatbot") return estimateTransformer({ ...scratch, context }, train.batch_size, onGpu);
    if (kind === "text-classifier") return estimateTransformer({ ...cls, context: clsMaxLen }, train.batch_size, onGpu);
    return null;
  }, [kind, approach, baseId, scratch, context, cls, clsMaxLen, train.batch_size, maxLen, hw]);

  // Memory other programs are using on that GPU right now (from nvidia-smi), to warn before training starts.
  const gpuIndex = hw?.kind === "gpu" ? Number(hw.device.split(":")[1] ?? 0) : -1;
  const liveGpu = live?.gpus.find((g) => g.index === gpuIndex);
  const inUseGb = liveGpu ? liveGpu.memUsedMb / 1024 : 0;
  const memName = hw ? (hw.kind === "gpu" ? `your ${shortName(hw.name)}'s ${hw.memory_gb} GB` : `your ${hw.memory_gb} GB of RAM`) : "your GPU";

  const dataOk = data.source === "local" ? data.path.trim().length > 0 : data.id.trim().length > 0;
  const nameProblem = !name.trim()
    ? null
    : name.trim().length > 60
      ? "Keep the name under 60 characters."
      : /^[.\s]+$/.test(name.trim())
        ? "Use at least one letter or number."
        : null;

  // Everything on the Settings step that would make the smoke test fail anyway.
  const settingsProblems: string[] = [];
  const lrNum = Number(lr);
  if (!posInt(train.steps)) settingsProblems.push("Steps must be a whole number of at least 1.");
  if (!(Number.isFinite(lrNum) && lrNum > 0 && lrNum < 1)) settingsProblems.push("Learning rate must be a number between 0 and 1, like 0.001 or 3e-4.");
  if (!posInt(train.batch_size)) settingsProblems.push("Batch size must be a whole number of at least 1.");
  if (train.eval_every != null && !posInt(train.eval_every)) settingsProblems.push("Evaluate every must be a whole number of at least 1.");
  const archProblems = (a: Arch, what: string) => {
    if (![a.layers, a.width, a.heads].every(posInt)) settingsProblems.push(`${what}: layers, width and heads must be whole numbers of at least 1.`);
    else if (a.width % a.heads !== 0) settingsProblems.push(`${what}: width (${a.width}) must divide evenly by the number of heads (${a.heads}).`);
  };
  if (kind === "chatbot" && approach === "scratch") {
    archProblems(scratch, "Model");
    if (!posInt(context)) settingsProblems.push("Context must be a whole number of at least 1.");
  }
  if (kind === "chatbot" && approach === "finetune" && !(posInt(lora) && posInt(maxLen))) settingsProblems.push("LoRA rank and max tokens must be whole numbers of at least 1.");
  if (kind === "text-classifier") {
    archProblems(cls, "Model");
    if (!posInt(clsMaxLen)) settingsProblems.push("Max bytes of text must be a whole number of at least 1.");
  }

  const valid = [
    name.trim().length > 0 && !nameProblem && (kind !== "custom" || description.trim().length > 0),
    folder.trim().length > 0 && !folderProblem,
    dataOk,
    settingsProblems.length === 0,
    true,
  ];
  const next = () => {
    if (step < STEPS.length - 1 && valid[step]) setStep(step + 1);
  };

  const submit = async () => {
    setSubmitting(true);
    setError(null);
    const input: WizardInput = {
      name: name.trim(),
      kind,
      approach,
      description,
      instructions,
      folder: folder.trim(),
      data,
      model,
      hardware: hw ?? undefined,
      train: {
        ...train,
        lr: Number(lr),
        test_prompts: prompts.split("\n").map((p) => p.trim()).filter(Boolean),
      },
    };
    try {
      onCreated(await window.ny.createAI(input));
    } catch (e) {
      setError(errText(e));
      setSubmitting(false);
    }
  };

  const gpu = devices.find((d) => d.kind === "gpu");
  const over = !!(estimate && hw && estimate.vramGb > hw.budget_gb);
  const tight = !!(estimate && hw && !over && hw.kind === "gpu" && estimate.vramGb + inUseGb > hw.memory_gb * 0.97);
  const shownName = name.trim() || "Your AI";
  const heads = [
    { title: "Name your AI", text: "Pick what kind of AI to build. Every time you train it, you get a new version: V1, V2, V3…" },
    { title: `Where should ${name.trim() || "it"} live?`, text: "One folder holds everything: its settings, the code Claude writes (ai.py) and every trained version. Copy the folder to back it up or move it." },
    { title: "What does it learn from?", text: "Your own files, or a public dataset from Hugging Face." },
    { title: "Size and training", text: `Sizes are picked for ${memName}, so ${hw?.kind === "cpu" ? "a computer with more memory" : "a bigger GPU"} gets bigger models. Change anything you like; you can retrain with other settings later.` },
    { title: "Review and generate", text: "Claude writes ai.py from these settings, then a smoke test runs it on your GPU." },
  ];

  return (
    <div className="modal-back" hidden={hidden}>
      <div className="modal wizard" role="dialog" aria-modal="true" aria-label="Create AI" ref={dialog} tabIndex={-1}>
        <aside className="wizard-rail">
          <div className="wizard-rail-head">
            <LogoMark size={24} />
            <b>Create AI</b>
          </div>
          <ol className="wizard-steps">
            {STEPS.map((s, i) => {
              const reachable = i <= step || valid.slice(0, i).every(Boolean);
              return (
                <li key={s.short}>
                  <button aria-current={i === step ? "step" : undefined} className={`wstep ${i === step ? "on" : ""} ${i < step ? "done" : ""}`} disabled={!reachable} onClick={() => setStep(i)}>
                    <span className="wstep-num">{i < step ? <Check size={12} strokeWidth={3} /> : i + 1}</span>
                    <span className="wstep-text">
                      <b>{s.short}</b>
                      <span>{s.sub}</span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
          <div className="wizard-preview">
            <KindIcon kind={kind} size={34} />
            <div className="min0">
              <div className="ellipsis wizard-preview-name">{shownName}</div>
              <div className="muted-2 small ellipsis">{KIND[kind].label} · V1 next</div>
            </div>
          </div>
        </aside>

        <div className="wizard-main">
          <header className="wizard-head">
            <div className="min0">
              <div className="wizard-stepof">Step {step + 1} of {STEPS.length}</div>
              <h2>{heads[step].title}</h2>
              <p className="muted">{heads[step].text}</p>
            </div>
            <button className="btn ghost icon" onClick={requestClose} title="Close (Esc)" aria-label="Close"><X size={17} /></button>
          </header>

          <div
            className="wizard-body"
            onKeyDown={(e) => {
              // Enter in a one-line field moves on, like a form.
              const t = e.target as HTMLElement;
              if (e.key === "Enter" && t.tagName === "INPUT" && step < STEPS.length - 1) {
                e.preventDefault();
                next();
              }
            }}
          >
            {step === 0 && (
              <>
                <label className="field">
                  <span className="label">Name</span>
                  <input className="input-lg" autoFocus maxLength={80} value={name} placeholder="e.g. Kevin" onChange={(e) => setName(e.target.value)} aria-invalid={!!nameProblem} />
                  <span className={nameProblem ? "hint bad" : "hint"}>{nameProblem ?? `Versions will be called ${shownName} V1, ${shownName} V2, …`}</span>
                </label>
                <div className="field">
                  <span className="label">What kind of AI?</span>
                  <div className="kind-grid">
                    {KINDS.map((k) => (
                      <button key={k.kind} aria-pressed={kind === k.kind} className={`kind ${kind === k.kind ? "on" : ""}`} onClick={() => setKind(k.kind)}>
                        <KindIcon kind={k.kind} size={34} />
                        <b>{KIND[k.kind].label === "Custom" ? "Something else" : KIND[k.kind].label}</b>
                        <span className="kind-text">{k.text}</span>
                        <span className="kind-check"><Check size={11} strokeWidth={3} /></span>
                      </button>
                    ))}
                  </div>
                </div>
                <label className="field">
                  <span className="label">What should it do? {kind !== "custom" && <span className="muted-2">(optional)</span>}</span>
                  <textarea rows={3} value={description} onChange={(e) => setDescription(e.target.value)}
                    placeholder={kind === "chatbot" ? "e.g. A friendly helper that answers like my grandma" : kind === "custom" ? "e.g. Predict tomorrow's temperature from a CSV of daily weather" : ""} />
                </label>
              </>
            )}

            {step === 1 && (
              <>
                <div className="field">
                  <span className="label">Folder</span>
                  <div className="input-row">
                    <span className="input-icon"><FolderOpen size={15} /></span>
                    <input className="mono" value={folder} onChange={(e) => { setFolder(e.target.value); setFolderTouched(true); }} />
                    <button className="btn" onClick={async () => {
                      const p = await window.ny.pick({ folder: true, title: "Choose where this AI lives" });
                      if (p) { setFolder(p); setFolderTouched(true); }
                    }}>Browse…</button>
                  </div>
                  <span className={folderProblem ? "hint bad" : "hint"}>{folderProblem ?? "Pick a new or empty folder."}</span>
                </div>
                <div className="tree">
                  <div className="tree-row root"><FolderOpen size={14} /> {folder.split(/[\\/]/).pop() || shownName}</div>
                  <div className="tree-row"><span className="tree-branch" /> neuronyard.json <span className="muted-2">settings</span></div>
                  <div className="tree-row"><span className="tree-branch" /> ai.py <span className="muted-2">written by Claude</span></div>
                  <div className="tree-row"><span className="tree-branch" /> versions/ <span className="muted-2">v1, v2, v3… each with its weights, metrics and answers</span></div>
                </div>
              </>
            )}

            {step === 2 && <DataPicker kind={kind} value={data} onChange={setData} />}

            {step === 3 && (
              <>
                {kind === "chatbot" && (
                  <div className="field">
                    <span className="label">How should it start?</span>
                    <div className="kind-grid two">
                      <button aria-pressed={approach === "scratch"} className={`kind ${approach === "scratch" ? "on" : ""}`} onClick={() => setApproach("scratch")}>
                        <span className="kind-icon tone-violet" style={{ width: 34, height: 34, borderRadius: 10 }}><Sprout size={17} /></span>
                        <b>From scratch</b>
                        <span className="kind-text">A brand-new model that is 100% yours. Learns from your data only, so it starts out babbling and needs lots of text.</span>
                        <span className="kind-check"><Check size={11} strokeWidth={3} /></span>
                      </button>
                      <button aria-pressed={approach === "finetune"} className={`kind ${approach === "finetune" ? "on" : ""}`} onClick={() => setApproach("finetune")}>
                        <span className="kind-icon tone-cyan" style={{ width: 34, height: 34, borderRadius: 10 }}><Rocket size={17} /></span>
                        <b>From a small open model</b>
                        <span className="kind-text">Starts from a model that already speaks English and teaches it your data with LoRA. Chats well quickly.</span>
                        <span className="kind-check"><Check size={11} strokeWidth={3} /></span>
                      </button>
                    </div>
                  </div>
                )}

                {kind === "chatbot" && approach === "scratch" && (
                  <div className="field">
                    <span className="label">Size</span>
                    <SizeSeg presets={chatPresets} value={size === "custom" ? "custom" : chatPreset.key} rec={chatRec} onPick={setSize} />
                    <span className="hint">{sizeHint(hw, "chat")}</span>
                    {advanced && (
                      <div className="form-grid">
                        <NumField label="Layers" value={scratch.layers} onChange={(v) => { setSize("custom"); setScratchCustom({ ...scratch, layers: v }); }} />
                        <NumField label="Width" value={scratch.width} onChange={(v) => { setSize("custom"); setScratchCustom({ ...scratch, width: v }); }} />
                        <NumField label="Attention heads" value={scratch.heads} onChange={(v) => { setSize("custom"); setScratchCustom({ ...scratch, heads: v }); }} />
                        <NumField label="Context (bytes)" value={context} onChange={setContext} />
                      </div>
                    )}
                  </div>
                )}

                {kind === "chatbot" && approach === "finetune" && (
                  <div className="field">
                    <span className="label">Base model</span>
                    <select value={baseId} onChange={(e) => setBase(e.target.value)}>
                      {BASE_MODELS.map((m) => {
                        const need = baseModelVram(m.vramGb, train.batch_size, maxLen);
                        const note = m.id === recBase ? " · recommended" : hw && need > hw.budget_gb ? ` · needs ~${Math.ceil(need)} GB, too big` : "";
                        return <option key={m.id} value={m.id}>{m.id} ({fmtCount(m.params)} parameters){note}</option>;
                      })}
                    </select>
                    <span className="hint">
                      {hw ? `Recommended is the biggest that trains comfortably in ${memName}. ` : ""}Downloaded from Hugging Face the first time (about 2 bytes per parameter).
                    </span>
                    {advanced && (
                      <div className="form-grid">
                        <NumField label="LoRA rank" value={lora} onChange={setLora} />
                        <NumField label="Max tokens per example" value={maxLen} onChange={setMaxLen} />
                      </div>
                    )}
                  </div>
                )}

                {kind === "text-classifier" && (
                  <div className="field">
                    <span className="label">Size</span>
                    <SizeSeg presets={clsPresets} value={clsSize === "custom" ? "custom" : clsPreset.key} rec={clsRec} onPick={setClsSize} />
                    <span className="hint">{sizeHint(hw, "cls")}</span>
                    {advanced && (
                      <div className="form-grid">
                        <NumField label="Width" value={cls.width} onChange={(v) => { setClsSize("custom"); setClsCustom({ ...cls, width: v }); }} />
                        <NumField label="Layers" value={cls.layers} onChange={(v) => { setClsSize("custom"); setClsCustom({ ...cls, layers: v }); }} />
                        <NumField label="Heads" value={cls.heads} onChange={(v) => { setClsSize("custom"); setClsCustom({ ...cls, heads: v }); }} />
                        <NumField label="Max bytes of text" value={clsMaxLen} onChange={setClsMaxLen} />
                      </div>
                    )}
                  </div>
                )}

                {(kind === "image-classifier" || kind === "custom") && (
                  <div className="field">
                    <span className="label">Model size</span>
                    <div className="seg wide">
                      {(["small", "medium", "large"] as const).map((s) => (
                        <button key={s} aria-pressed={customSize === s} className={customSize === s ? "on" : ""} onClick={() => setCustomSize(s)}><b>{s[0].toUpperCase() + s.slice(1)}</b></button>
                      ))}
                    </div>
                    <span className="hint">Claude picks the exact architecture to fit this size{hw ? ` and ${memName} (training stays under about ${hw.budget_gb} GB)` : " and your GPU"}.</span>
                  </div>
                )}

                <div className="field">
                  <span className="label">Training</span>
                  <div className="form-grid">
                    <NumField label="Steps" value={train.steps} onChange={(v) => { touch("steps"); setTrain({ ...train, steps: v, eval_every: touched.has("eval_every") ? train.eval_every : Math.max(10, Math.round(v / 10)) }); }} />
                    <label>Learning rate<input className="mono" value={lr} onChange={(e) => { touch("lr"); setLr(e.target.value); }} /></label>
                    <NumField label="Batch size" value={train.batch_size} onChange={(v) => { touch("batch_size"); setTrain({ ...train, batch_size: v }); }} />
                    <label>
                      Device
                      <select value={train.device} onChange={(e) => setTrain({ ...train, device: e.target.value })}>
                        <option value="auto">Auto ({gpu ? shortName(gpu.name) : "CPU"})</option>
                        {devices.map((d) => (
                          <option key={d.id} value={d.id}>{d.id}: {shortName(d.name)}{d.memory_gb ? ` · ${d.memory_gb} GB${d.kind === "cpu" ? " RAM" : ""}` : ""}</option>
                        ))}
                      </select>
                    </label>
                    {advanced && <NumField label="Evaluate every" value={train.eval_every ?? 100} onChange={(v) => { touch("eval_every"); setTrain({ ...train, eval_every: v }); }} />}
                  </div>
                </div>
                {settingsProblems.length > 0 && (
                  <div className="alert warn" role="alert">
                    <AlertTriangle size={16} className="alert-icon" />
                    <div className="grow">{settingsProblems.map((p) => <div key={p}>{p}</div>)}</div>
                  </div>
                )}

                {estimate && (
                  <div className={`estimate ${over || tight ? "over" : ""}`}>
                    <Cpu size={16} className="estimate-icon" />
                    <div className="estimate-main">
                      <div className="estimate-top">
                        <span><b className="num">≈ {fmtCount(estimate.params)}</b> parameters</span>
                        <span><b className="num">≈ {estimate.vramGb.toFixed(1)} GB</b> of {hw ? `${hw.memory_gb} GB ${hw.kind === "gpu" ? "VRAM" : "RAM"}` : "GPU memory"}</span>
                        {hw && <span className="muted-2">training can use ~{hw.budget_gb} GB</span>}
                      </div>
                      {hw && (
                        <div className="meter-track stacked" title={inUseGb ? `${inUseGb.toFixed(1)} GB in use by other programs right now` : undefined}>
                          {inUseGb > 0 && <div className="meter-used" style={{ width: `${Math.min(100, (inUseGb / hw.memory_gb) * 100)}%` }} />}
                          <div className={`meter-fill ${over || tight ? "hot" : ""}`} style={{ width: `${Math.min(100 - Math.min(100, (inUseGb / hw.memory_gb) * 100), (estimate.vramGb / hw.memory_gb) * 100)}%` }} />
                          <div className="meter-budget" style={{ left: `${(hw.budget_gb / hw.memory_gb) * 100}%` }} />
                        </div>
                      )}
                      <span className="hint">
                        {over
                          ? `Too big for ${memName}: pick a smaller size or lower the batch size.`
                          : tight
                            ? `Fits, but other programs are using ${inUseGb.toFixed(1)} GB right now. Close some (games, browsers) before training.`
                            : hw
                              ? `Fits ${memName}${inUseGb > 0.3 ? `, next to the ${inUseGb.toFixed(1)} GB other programs use now` : ""}. Rough estimate.`
                              : "Rough estimate."}
                      </span>
                    </div>
                  </div>
                )}

                {kind !== "image-classifier" && (
                  <label className="field">
                    <span className="label">Test prompts <span className="muted-2">one per line; every version answers these so you can compare</span></span>
                    <textarea rows={4} className="mono" value={prompts} onChange={(e) => { setPromptsTouched(true); setPrompts(e.target.value); }} />
                  </label>
                )}
                <button className="link adv-toggle" onClick={() => setAdvanced(!advanced)}>
                  <SlidersHorizontal size={13} /> {advanced ? "Hide advanced settings" : "Show advanced settings"}
                </button>
              </>
            )}

            {step === 4 && (
              <>
                <div className="review">
                  <Row icon={<KindIcon kind={kind} size={26} />} k="AI" v={`${shownName} · ${KIND[kind].label}${kind === "chatbot" ? (approach === "finetune" ? `, fine-tuned from ${baseId}` : ", from scratch") : ""}`} />
                  <Row icon={<span className="review-icon"><FolderOpen size={14} /></span>} k="Lives in" v={folder} mono />
                  <Row icon={<span className="review-icon"><Database size={14} /></span>} k="Data" v={data.source === "local" ? data.path : `${data.id} (${data.split ?? "train"})`} mono />
                  <Row icon={<span className="review-icon"><Settings2 size={14} /></span>} k="Model" v={Object.entries(model).map(([a, b]) => `${a} ${b}`).join(" · ")} mono />
                  <Row icon={<span className="review-icon"><SlidersHorizontal size={14} /></span>} k="Training" v={`${train.steps} steps · lr ${lr} · batch ${train.batch_size} · ${train.device}`} mono />
                </div>
                <label className="field">
                  <span className="label">Anything else Claude should know? <span className="muted-2">(optional)</span></span>
                  <textarea rows={3} value={instructions} onChange={(e) => setInstructions(e.target.value)} placeholder="e.g. My CSV's text column is called 'body'. Ignore rows with an empty label." />
                </label>
                <div className="claude-note">
                  <Wand2 size={15} />
                  <p>
                    Claude (claude-opus-5-5) writes ai.py from these settings. So that the code can read your data, the first ~1,500 characters of it (or the file
                    names in a folder) are sent along. A smoke test then runs ai.py on your GPU; if it fails, the error goes back to Claude, up to 3 retries.
                  </p>
                </div>
                {(busyRun || busyGen) && (
                  <div className="alert warn">
                    <AlertTriangle size={16} className="alert-icon" />
                    <div className="grow">{busyRun ? "A training run is in progress." : "Claude is writing code for another AI."} Code generation can start once it finishes.</div>
                  </div>
                )}
                {keyStatus?.source === "none" && (
                  <div className="alert warn">
                    <KeyRound size={16} className="alert-icon" />
                    <div className="grow">No Claude API key is set up yet.</div>
                    <button className="btn sm" onClick={onOpenSettings}>Add it in Settings</button>
                  </div>
                )}
              </>
            )}
            {error && (
              <div className="alert bad">
                <AlertTriangle size={16} className="alert-icon" />
                <div className="grow">{error}</div>
              </div>
            )}
          </div>

          <footer className="wizard-foot">
            <button className="btn ghost" onClick={requestClose}>Cancel</button>
            <div className="grow" />
            {step > 0 && <button className="btn" onClick={() => setStep(step - 1)}><ArrowLeft size={14} /> Back</button>}
            {step < STEPS.length - 1 ? (
              <button className="btn primary" disabled={!valid[step]} onClick={next}>Next <ArrowRight size={14} /></button>
            ) : (
              <button className="btn primary" disabled={submitting || busyRun || busyGen} onClick={() => void submit()}>
                <Wand2 size={15} /> {submitting ? "Starting…" : "Generate code"}
              </button>
            )}
          </footer>
        </div>
      </div>
    </div>
  );
}

function shortName(n: string): string {
  return n.replace(/^NVIDIA (GeForce )?/, "");
}

function sizeHint(hw: Hardware | null, kind: "chat" | "cls"): string {
  if (!hw) return "Couldn't read your GPU's memory, so these are fixed sizes.";
  const where = hw.kind === "gpu" ? `your ${shortName(hw.name)} (${hw.memory_gb} GB)` : `the CPU (${hw.memory_gb} GB RAM, capped so training stays fast enough)`;
  return kind === "chat"
    ? `Scaled to ${where}: Large fills most of it. Bigger models need more text and more steps to beat smaller ones.`
    : `Scaled to ${where}. Most text sorting works well at Small or Medium.`;
}

function SizeSeg({ presets, value, rec, onPick }: { presets: SizePreset[]; value: SizeKey | "custom"; rec: SizeKey; onPick: (k: SizeKey) => void }) {
  return (
    <div className="seg wide">
      {presets.map((p) => (
        <button key={p.key} aria-pressed={value === p.key} className={value === p.key ? "on" : ""} onClick={() => onPick(p.key)} title={`${p.arch.layers} layers × ${p.arch.width} wide, about ${p.vramGb.toFixed(1)} GB`}>
          <b>{p.label}</b>
          <span className="num">{fmtCount(p.params)}</span>
          {p.key === rec && <span className="seg-rec">recommended</span>}
        </button>
      ))}
      {value === "custom" && <button className="on"><b>Custom</b></button>}
    </div>
  );
}

function NumField({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  return (
    <label>
      {label}
      <input className="mono" type="number" min={1} step={1} value={Number.isFinite(value) && value !== 0 ? value : ""} aria-invalid={!posInt(value)} onChange={(e) => onChange(e.target.value === "" ? 0 : Number(e.target.value))} />
    </label>
  );
}

function Row({ icon, k, v, mono }: { icon: ReactNode; k: string; v: string; mono?: boolean }) {
  return (
    <div className="review-row">
      {icon}
      <div className="review-k">{k}</div>
      <div className={`review-v ${mono ? "mono" : ""}`}>{v}</div>
    </div>
  );
}
