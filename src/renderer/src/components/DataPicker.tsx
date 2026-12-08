import { Check, Database, File, FileText, Folder, Globe, HardDrive } from "lucide-react";
import type { AIKind, DataSource } from "../../../shared/types";

const SUGGESTED: Record<AIKind, { id: string; split?: string; note: string }[]> = {
  chatbot: [
    { id: "databricks/databricks-dolly-15k", note: "15K human-written instruction/answer pairs" },
    { id: "HuggingFaceH4/ultrachat_200k", split: "train_sft", note: "200K multi-turn chats (large)" },
    { id: "roneneldan/TinyStories", note: "short children's stories; good from scratch" },
  ],
  "text-classifier": [
    { id: "stanfordnlp/imdb", note: "movie reviews, positive / negative" },
    { id: "dair-ai/emotion", note: "tweets labelled with 6 emotions" },
    { id: "fancyzhx/ag_news", note: "news headlines in 4 topics" },
  ],
  "image-classifier": [
    { id: "ylecun/mnist", note: "handwritten digits" },
    { id: "zalando-datasets/fashion_mnist", note: "clothing items, 10 classes" },
    { id: "uoft-cs/cifar10", note: "small photos, 10 classes" },
  ],
  custom: [],
};

const HINT: Record<AIKind, string> = {
  chatbot: "A .txt of text, chat logs as .jsonl ({\"messages\": [...]} or {\"prompt\", \"response\"}), or a folder of them.",
  "text-classifier": "A .csv or .jsonl with a text column and a label column, or a folder with one sub-folder of .txt files per label.",
  "image-classifier": "A folder with one sub-folder of images per class (cats/, dogs/, …).",
  custom: "Any file or folder; describe it on the first step so Claude knows how to read it.",
};

export function DataPicker({ kind, value, onChange }: { kind: AIKind; value: DataSource; onChange: (d: DataSource) => void }) {
  const local = value.source === "local";
  const browse = async (folder: boolean) => {
    const p = await window.ny.pick({ folder, title: folder ? "Choose a data folder" : "Choose a data file" });
    if (p) onChange({ source: "local", path: p });
  };
  return (
    <div className="data-picker">
      <div className="source-tabs">
        <button className={local ? "on" : ""} onClick={() => onChange({ source: "local", path: value.source === "local" ? value.path : "" })}>
          <HardDrive size={16} />
          <span><b>My files</b><span>A file or folder on this computer</span></span>
        </button>
        <button className={!local ? "on" : ""} onClick={() => onChange({ source: "hf", id: value.source === "hf" ? value.id : "", split: "train" })}>
          <Globe size={16} />
          <span><b>Public dataset</b><span>From huggingface.co</span></span>
        </button>
      </div>
      {value.source === "local" ? (
        <div className="field">
          <span className="label">Path</span>
          <div className="input-row">
            <span className="input-icon"><FileText size={15} /></span>
            <input className="mono" value={value.path} placeholder="C:\path\to\data" onChange={(e) => onChange({ source: "local", path: e.target.value })} />
            <button className="btn" onClick={() => void browse(false)}><File size={14} /> File…</button>
            <button className="btn" onClick={() => void browse(true)}><Folder size={14} /> Folder…</button>
          </div>
          <span className="hint">{HINT[kind]}</span>
        </div>
      ) : (
        <>
          <div className="field">
            <span className="label">Dataset</span>
            <div className="input-row">
              <span className="input-icon"><Database size={15} /></span>
              <input className="mono" value={value.id} placeholder="owner/dataset on huggingface.co" onChange={(e) => onChange({ ...value, id: e.target.value })} />
              <input className="mono w-split" value={value.split ?? "train"} title="split" onChange={(e) => onChange({ ...value, split: e.target.value })} />
            </div>
          </div>
          <div className="form-grid two">
            <label>Config / subset <input className="mono" value={value.config ?? ""} placeholder="optional" onChange={(e) => onChange({ ...value, config: e.target.value || null })} /></label>
            <label>Text column <input className="mono" value={value.text_field ?? ""} placeholder="optional" onChange={(e) => onChange({ ...value, text_field: e.target.value || null })} /></label>
          </div>
          {SUGGESTED[kind].length > 0 && (
            <div className="field">
              <span className="label">Suggestions</span>
              <div className="suggest">
                {SUGGESTED[kind].map((s) => (
                  <button key={s.id} className={`suggest-item ${value.id === s.id ? "on" : ""}`} onClick={() => onChange({ source: "hf", id: s.id, split: s.split ?? "train" })}>
                    <Database size={14} className="suggest-icon" />
                    <span className="grow min0">
                      <b className="mono">{s.id}</b>
                      <span>{s.note}</span>
                    </span>
                    {value.id === s.id && <Check size={15} className="suggest-check" />}
                  </button>
                ))}
              </div>
            </div>
          )}
          <span className="hint">Downloaded from Hugging Face the first time it's used, then cached.</span>
        </>
      )}
    </div>
  );
}
