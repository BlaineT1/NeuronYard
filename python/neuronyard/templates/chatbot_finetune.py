"""Chatbot fine-tuned from a small open model with LoRA.

Only a small adapter is trained and saved; the base model is downloaded once
from Hugging Face. Data: chat logs (.jsonl with {"messages": [...]} or
{"prompt": ..., "response": ...}), plain text, or a Hugging Face dataset.
"""
import glob
import json
import math
import os
import random

import torch

METRICS = {"loss": "lower", "perplexity": "lower"}
TEST_PROMPTS = ["Hi! Who are you?", "How was your day?", "Tell me a joke.", "What is 2 + 2?"]

DEFAULT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"


# ------------------------------------------------------------------ data

def to_messages(r, text_field=None):
    """One record -> a list of chat messages, or a plain string."""
    if text_field and text_field in r:
        r = {"messages": r[text_field]} if isinstance(r[text_field], list) else {"text": r[text_field]}
    for key in ("messages", "conversations", "conversation"):
        if isinstance(r.get(key), list) and r[key] and isinstance(r[key][0], dict):
            msgs = []
            for t in r[key]:
                role = (t.get("role") or t.get("from") or "").lower()
                role = {"human": "user", "prompter": "user", "gpt": "assistant", "bot": "assistant"}.get(role, role)
                if role not in ("user", "assistant", "system"):
                    role = "assistant"
                msgs.append({"role": role, "content": str(t.get("content") or t.get("value") or "")})
            return msgs
    for q, a in (("prompt", "response"), ("instruction", "output"), ("question", "answer"), ("input", "output")):
        if q in r and a in r:
            return [{"role": "user", "content": str(r[q])}, {"role": "assistant", "content": str(r[a])}]
    return str(r.get("text", " ".join(str(v) for v in r.values() if isinstance(v, str))))


def read_records(cfg, limit):
    d = cfg["data"]
    if d["source"] == "hf":
        from datasets import load_dataset
        split = d.get("split") or "train"
        ds = load_dataset(d["id"], d.get("config") or None, split=f"{split}[:{limit}]" if limit else split)
        return [to_messages(r, d.get("text_field")) for r in ds]
    path = d["path"]
    files = sorted(glob.glob(os.path.join(path, "**", "*.*"), recursive=True)) if os.path.isdir(path) else [path]
    out = []
    for fp in files:
        ext = os.path.splitext(fp)[1].lower()
        with open(fp, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        if ext in (".jsonl", ".json"):
            rows = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
            out += [to_messages(r) for r in rows]
        elif ext in (".txt", ".md", ".log", ".csv"):
            out += [p for p in raw.split("\n\n") if p.strip()]
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out


def render(tok, item):
    if isinstance(item, str):
        return item + (tok.eos_token or "")
    if tok.chat_template:
        return tok.apply_chat_template(item, tokenize=False)
    return "".join(f"{'User' if m['role'] == 'user' else 'Bot'}: {m['content']}\n" for m in item) + (tok.eos_token or "")


class Batches:
    """Re-iterable: shuffles the examples each pass and pads each batch."""

    def __init__(self, examples, bs, pad_id):
        self.examples, self.bs, self.pad_id = examples, bs, pad_id

    def __len__(self):
        return math.ceil(len(self.examples) / self.bs)

    def __iter__(self):
        order = list(range(len(self.examples)))
        random.shuffle(order)
        for i in range(0, len(order), self.bs):
            yield collate([self.examples[j] for j in order[i:i + self.bs]], self.pad_id)


def collate(rows, pad_id):
    n = max(len(r) for r in rows)
    ids = torch.full((len(rows), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = 1
    labels = ids.masked_fill(mask == 0, -100)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def get_tokenizer(cfg):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"].get("base_model", DEFAULT_BASE))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_data(cfg):
    smoke = cfg.get("smoke")
    records = read_records(cfg, 64 if smoke else None)
    if len(records) < 4:
        raise ValueError(f"Found only {len(records)} examples; need at least 4.")
    tok = get_tokenizer(cfg)
    max_len = int(cfg["model"].get("max_len", 512))
    examples = [tok(render(tok, r), add_special_tokens=False)["input_ids"][:max_len] for r in records]
    examples = [e for e in examples if len(e) > 1]
    random.Random(0).shuffle(examples)
    n_val = max(2, len(examples) // 20)
    val, train = examples[:n_val], examples[n_val:]
    bs = int(cfg["train"].get("batch_size", 8))
    eval_set = [collate(val[i:i + bs], tok.pad_token_id) for i in range(0, min(len(val), bs * (1 if smoke else 20)), bs)]
    info = {"examples": len(examples), "tokens": sum(len(e) for e in examples), "unit": "tokens",
            "description": f"{len(examples):,} conversations, {sum(len(e) for e in examples):,} tokens"}
    return Batches(train, bs, tok.pad_token_id), eval_set, info


# ------------------------------------------------------------------ model

def _attach_lora(model, cfg):
    from peft import LoraConfig, get_peft_model
    r = int(cfg["model"].get("lora_rank", 16))
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    return model


def _finish(model, cfg, device):
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.ny_tokenizer = get_tokenizer(cfg)
    return model.to(device)


def _base(cfg):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(cfg["model"].get("base_model", DEFAULT_BASE),
                                                dtype=torch.bfloat16)


def build_model(cfg, device):
    return _finish(_attach_lora(_base(cfg), cfg), cfg, device)


def train_step(model, batch, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    out = model(**batch)
    return {"loss": out.loss, "items": int(batch["attention_mask"].sum())}


def evaluate(model, eval_set, device):
    losses = [model(**{k: v.to(device) for k, v in b.items()}).loss.item() for b in eval_set]
    loss = sum(losses) / len(losses)
    return {"loss": loss, "perplexity": math.exp(min(loss, 20))}


def sample(model, prompt, device):
    tok = model.ny_tokenizer
    msgs = [{"role": "user", "content": prompt}]
    if tok.chat_template:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    else:
        ids = tok(f"User: {prompt}\nBot:", return_tensors="pt")
    ids = {k: v.to(device) for k, v in ids.items()}
    out = model.generate(**ids, max_new_tokens=160, do_sample=True, temperature=0.7, top_p=0.9,
                         pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def save(model, out_dir):
    model.save_pretrained(out_dir)


def load(out_dir, cfg, device):
    from peft import PeftModel
    model = PeftModel.from_pretrained(_base(cfg), out_dir, is_trainable=True)
    return _finish(model, cfg, device)
