"""Chatbot trained from scratch: a small GPT that reads raw bytes.

Data: a .txt file of text, chat logs in .jsonl ({"messages": [...]} or
{"prompt": ..., "response": ...}), a folder of those, or a Hugging Face
dataset. Conversations are written as "User: ...\nBot: ...\n\n" so the model
learns to answer after "Bot:".
"""
import glob
import json
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

METRICS = {"loss": "lower", "perplexity": "lower"}
TEST_PROMPTS = ["Hi! Who are you?", "How was your day?", "Tell me a joke.", "What is 2 + 2?"]

SIZES = {  # layers, width, heads
    "tiny": (4, 256, 4),
    "small": (6, 384, 6),
    "medium": (8, 512, 8),
}


# ------------------------------------------------------------------ data

def turns_to_text(turns):
    lines = []
    for t in turns:
        role = (t.get("role") or t.get("from") or "").lower()
        who = "User" if role in ("user", "human", "prompter") else "Bot"
        if role == "system":
            continue
        lines.append(f"{who}: {t.get('content') or t.get('value') or ''}".strip())
    return "\n".join(lines) + "\n\n"


def record_to_text(r, text_field=None):
    if text_field and text_field in r:
        v = r[text_field]
        return turns_to_text(v) if isinstance(v, list) else str(v) + "\n\n"
    for key in ("messages", "conversations", "conversation", "dialog"):
        if isinstance(r.get(key), list) and r[key] and isinstance(r[key][0], dict):
            return turns_to_text(r[key])
    for q, a in (("prompt", "response"), ("instruction", "output"), ("question", "answer"), ("input", "output")):
        if q in r and a in r:
            return f"User: {r[q]}\nBot: {r[a]}\n\n"
    if "text" in r:
        return str(r["text"]) + "\n\n"
    return " ".join(str(v) for v in r.values() if isinstance(v, str)) + "\n\n"


def read_local(path, limit):
    files = sorted(glob.glob(os.path.join(path, "**", "*.*"), recursive=True)) if os.path.isdir(path) else [path]
    parts, n = [], 0
    for fp in files:
        ext = os.path.splitext(fp)[1].lower()
        with open(fp, encoding="utf-8-sig", errors="replace") as f:
            if ext in (".jsonl", ".json"):
                raw = f.read()
                rows = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
                for r in rows:
                    parts.append(record_to_text(r))
                    n += 1
                    if limit and n >= limit:
                        return "".join(parts)
            elif ext in (".txt", ".md", ".csv", ".log"):
                parts.append(f.read() + "\n\n")
                n += 1
        if limit and n >= limit:
            break
    text = "".join(parts)
    return text[: limit * 400] if limit else text


def read_hf(d, limit):
    from datasets import load_dataset
    split = d.get("split") or "train"
    if limit:
        split = f"{split}[:{limit}]"
    ds = load_dataset(d["id"], d.get("config") or None, split=split)
    return "".join(record_to_text(r, d.get("text_field")) for r in ds)


class RandomChunks:
    """Re-iterable: each pass yields `per_epoch` random batches of byte chunks."""

    def __init__(self, data, batch_size, context, per_epoch):
        self.data, self.bs, self.ctx, self.per_epoch = data, batch_size, context, per_epoch

    def __len__(self):
        return self.per_epoch

    def __iter__(self):
        hi = len(self.data) - self.ctx - 1
        for _ in range(self.per_epoch):
            idx = torch.randint(0, hi, (self.bs,))
            yield torch.stack([self.data[i:i + self.ctx + 1] for i in idx])


def load_data(cfg):
    limit = 200 if cfg.get("smoke") else None
    d = cfg["data"]
    text = read_local(d["path"], limit) if d["source"] == "local" else read_hf(d, limit)
    data = torch.tensor(list(text.encode("utf-8", errors="replace")), dtype=torch.long)
    ctx = int(cfg["model"].get("context", 256))
    if len(data) < 4 * (ctx + 1):
        raise ValueError(f"Only {len(data)} bytes of text; need at least {4 * (ctx + 1)}.")
    # The last 10% (at least two contexts' worth) is held out; it never overlaps the training text.
    split = min(int(len(data) * 0.9), len(data) - 2 * (ctx + 1) - 1)
    train, val = data[:split], data[split:]
    bs = int(cfg["train"].get("batch_size", 32))
    per_epoch = max(1, len(train) // (bs * ctx))
    g = torch.Generator().manual_seed(0)
    n_eval = 2 if cfg.get("smoke") else 40
    eval_idx = torch.randint(0, len(val) - ctx - 1, (n_eval, bs), generator=g)
    eval_set = [torch.stack([val[i:i + ctx + 1] for i in row]) for row in eval_idx]
    info = {"examples": None, "tokens": len(data), "unit": "bytes",
            "description": f"{len(data) / 1e6:.2f} MB of text"}
    return RandomChunks(train, bs, ctx, per_epoch), eval_set, info


# ------------------------------------------------------------------ model

class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(c, dim=2)
        q, k, v = (z.view(b, t, self.heads, c // self.heads).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, layers, width, heads, context):
        super().__init__()
        self.context = context
        self.tok = nn.Embedding(256, width)
        self.pos = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(width)
        self.head = nn.Linear(width, 256, bias=False)
        self.head.weight = self.tok.weight
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=0.02)
            if isinstance(mod, nn.Linear) and mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def build_model(cfg, device):
    m = cfg["model"]
    layers, width, heads = SIZES.get(m.get("size", "small"), SIZES["small"])
    layers = int(m.get("layers", layers))
    width = int(m.get("width", width))
    heads = int(m.get("heads", heads))
    return TinyGPT(layers, width, heads, int(m.get("context", 256))).to(device)


def train_step(model, batch, device):
    batch = batch.to(device, non_blocking=True)
    x, y = batch[:, :-1], batch[:, 1:]
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1))
    return {"loss": loss, "items": x.numel()}


def evaluate(model, eval_set, device):
    total = 0.0
    for batch in eval_set:
        batch = batch.to(device)
        logits = model(batch[:, :-1])
        total += F.cross_entropy(logits.reshape(-1, 256).float(), batch[:, 1:].reshape(-1)).item()
    loss = total / len(eval_set)
    return {"loss": loss, "perplexity": math.exp(min(loss, 20))}


def sample(model, prompt, device, max_new=240, temperature=0.8, top_k=40):
    text = f"User: {prompt}\nBot:"
    idx = torch.tensor([list(text.encode("utf-8"))], dtype=torch.long, device=device)
    out = bytearray()
    for _ in range(max_new):
        logits = model(idx[:, -model.context:])[:, -1, :].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        out.append(int(nxt))
        idx = torch.cat([idx, nxt], dim=1)
        s = out.decode("utf-8", errors="ignore")
        if "\nUser:" in s or "\n\n" in s:
            break
    s = out.decode("utf-8", errors="replace")
    return s.split("\nUser:")[0].split("\n\n")[0].strip()
