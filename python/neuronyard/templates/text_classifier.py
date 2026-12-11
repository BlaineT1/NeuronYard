"""Text classifier trained from scratch: a small byte-level transformer encoder.

Data: a .csv or .jsonl with a text column and a label column, a folder with
one sub-folder of .txt files per label, or a Hugging Face dataset
(text_field + "label"). The label names are saved with the weights.
"""
import csv
import glob
import json
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

METRICS = {"accuracy": "higher", "loss": "lower"}
TEST_PROMPTS = ["I loved every minute of it!", "This was a total waste of money.", "It arrived on Tuesday."]

TEXT_KEYS = ("text", "sentence", "content", "review", "message")
LABEL_KEYS = ("label", "labels", "category", "class", "sentiment")


def pick(row, keys, wanted=None):
    if wanted and wanted in row:
        return row[wanted]
    for k in keys:
        if k in row:
            return row[k]
    raise KeyError(f"Couldn't find a column named any of {keys} in {list(row)}")


def read_pairs(cfg, limit):
    d = cfg["data"]
    if d["source"] == "hf":
        from datasets import load_dataset
        split = d.get("split") or "train"
        ds = load_dataset(d["id"], d.get("config") or None, split=split)
        if limit:  # many datasets are sorted by label: sample across the whole split
            ds = ds.shuffle(seed=0).select(range(min(len(ds), limit * 5)))
        names = getattr(ds.features.get("label"), "names", None) if hasattr(ds, "features") else None
        pairs = []
        for r in ds:
            lab = pick(r, LABEL_KEYS, d.get("label_field"))
            pairs.append((str(pick(r, TEXT_KEYS, d.get("text_field"))), names[lab] if names else str(lab)))
        random.Random(0).shuffle(pairs)
        return pairs[:limit] if limit else pairs
    path = d["path"]
    pairs = []
    if os.path.isdir(path) and any(os.path.isdir(os.path.join(path, x)) for x in os.listdir(path)):
        for lab in sorted(os.listdir(path)):
            for fp in glob.glob(os.path.join(path, lab, "*.txt")):
                with open(fp, encoding="utf-8-sig", errors="replace") as f:
                    pairs.append((f.read(), lab))
    else:
        # utf-8-sig: Excel's "CSV UTF-8" starts with a BOM; newline="" as the csv module wants.
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            if path.lower().endswith(".csv"):
                rows = list(csv.DictReader(f))
            else:
                rows = [json.loads(l) for l in f if l.strip()]
        pairs = [(str(pick(r, TEXT_KEYS, d.get("text_field"))), str(pick(r, LABEL_KEYS, d.get("label_field")))) for r in rows]
    random.Random(0).shuffle(pairs)
    return pairs[:limit] if limit else pairs


def encode(text, max_len):
    b = list(text.encode("utf-8", errors="replace"))[:max_len]
    return b + [0] * (max_len - len(b)), len(b)


def to_batches(pairs, labels, bs, max_len):
    idx = {l: i for i, l in enumerate(labels)}
    out = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        enc = [encode(t, max_len) for t, _ in chunk]
        out.append((torch.tensor([e[0] for e in enc]), torch.tensor([max(1, e[1]) for e in enc]),
                    torch.tensor([idx[l] for _, l in chunk])))
    return out


class Shuffled:
    def __init__(self, batches):
        self.batches = batches

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        order = list(range(len(self.batches)))
        random.shuffle(order)
        return (self.batches[i] for i in order)


def load_data(cfg):
    pairs = read_pairs(cfg, 200 if cfg.get("smoke") else None)
    labels = sorted({l for _, l in pairs})
    if len(labels) < 2:
        raise ValueError(f"Need at least 2 different labels; found {labels}.")
    cfg["model"]["labels"] = labels           # build_model reads this
    if len(pairs) < 10:
        raise ValueError(f"Found only {len(pairs)} labelled examples; need at least 10 "
                         "(and many more for a useful classifier).")
    max_len = int(cfg["model"].get("max_len", 256))
    bs = int(cfg["train"].get("batch_size", 32))
    n_val = min(max(1, len(pairs) // 10), len(pairs) - 1)
    val, train = pairs[:n_val], pairs[n_val:]
    info = {"examples": len(pairs), "classes": len(labels),
            "description": f"{len(pairs):,} examples in {len(labels)} classes: {', '.join(labels[:8])}"}
    return Shuffled(to_batches(train, labels, bs, max_len)), to_batches(val, labels, bs, max_len), info


class Classifier(nn.Module):
    def __init__(self, labels, width=256, layers=3, heads=4, max_len=256):
        super().__init__()
        self.labels, self.max_len = list(labels), max_len
        self.tok = nn.Embedding(256, width)
        self.pos = nn.Embedding(max_len, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(width, len(labels))

    def forward(self, ids, lengths):
        mask = torch.arange(ids.shape[1], device=ids.device)[None, :] >= lengths[:, None]
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        x = self.enc(x, src_key_padding_mask=mask)
        x = x.masked_fill(mask[..., None], 0).sum(1) / lengths[:, None]
        return self.out(x)


def build_model(cfg, device):
    m = cfg["model"]
    return Classifier(m["labels"], int(m.get("width", 256)), int(m.get("layers", 3)),
                      int(m.get("heads", 4)), int(m.get("max_len", 256))).to(device)


def train_step(model, batch, device):
    ids, lengths, y = (t.to(device) for t in batch)
    return {"loss": F.cross_entropy(model(ids, lengths).float(), y), "items": len(y)}


def evaluate(model, eval_set, device):
    correct = total = loss = 0.0
    for batch in eval_set:
        ids, lengths, y = (t.to(device) for t in batch)
        logits = model(ids, lengths).float()
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return {"accuracy": correct / total, "loss": loss / total}


def sample(model, prompt, device):
    ids, n = encode(prompt, model.max_len)
    logits = model(torch.tensor([ids], device=device), torch.tensor([max(1, n)], device=device))
    p = F.softmax(logits.float(), -1)[0]
    top = torch.topk(p, min(3, len(model.labels)))
    return ", ".join(f"{model.labels[i]} {v:.0%}" for v, i in zip(top.values.tolist(), top.indices.tolist()))


def save(model, out_dir):
    torch.save({"state": model.state_dict(), "labels": model.labels}, os.path.join(out_dir, "model.pt"))


def load(out_dir, cfg, device):
    ckpt = torch.load(os.path.join(out_dir, "model.pt"), map_location="cpu")
    data_labels = cfg["model"].get("labels")  # set by load_data when training continues
    if data_labels is not None and list(data_labels) != list(ckpt["labels"]):
        raise ValueError(f"The saved model knows the labels {ckpt['labels']}, but the data has "
                         f"{list(data_labels)}. Train a fresh version instead of continuing from this one.")
    cfg["model"]["labels"] = ckpt["labels"]
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["state"])
    return model
