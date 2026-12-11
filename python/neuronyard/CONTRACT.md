# The ai.py contract

Every AI in NeuronYard is one Python file, `ai.py`, in the AI's folder. The
harness (`neuronyard.runner`) imports it and calls the functions below. The
harness owns the training loop, the optimizer, the learning-rate schedule,
mixed precision, progress, time left, checkpoints and versions. `ai.py` only
says what the model is, what the data is, and how to score it.

Available libraries: Python standard library, `torch`, `torchvision`,
`transformers`, `peft`, `datasets`, `numpy`. Nothing else.

## `cfg`

A plain dict loaded from the AI's `neuronyard.json`. Keys the harness sets:

- `cfg["data"]`: where the data is. Either
  `{"source": "local", "path": "C:/..."}` (a file or a folder) or
  `{"source": "hf", "id": "owner/name", "config": null, "split": "train", "text_field": null}`
  for a public Hugging Face dataset.
- `cfg["model"]`: model settings chosen in the wizard (sizes, base model, LoRA rank...).
- `cfg["train"]`: `steps`, `lr`, `batch_size`, `eval_every`, `device`, `seed`, ... (read by the harness;
  `batch_size` and similar are also useful in `load_data`). The harness seeds `random`, `numpy`
  and `torch` from `seed` (default 0) before calling anything, so don't reseed globally.
- `cfg["smoke"]`: `True` during the smoke test. `load_data` must then load only a
  tiny slice of the data (for example at most 200 examples) so the test is fast.
- `cfg["ai_dir"]`: the AI's folder, for caches.

## Required functions

```python
def build_model(cfg, device) -> torch.nn.Module
```
Create the model and move it to `device`. Freeze anything that must not train
(for LoRA: only the adapter is trainable).

```python
def load_data(cfg) -> (train_batches, eval_set, info)
```
- `train_batches`: something the harness can call `iter()` on again and again
  (a list or a `DataLoader`), each item one batch. The harness loops it over
  epochs as needed; batches may live on the CPU. Give it a `len()` (the batches per
  epoch) if you can. If you use a `DataLoader` with `num_workers > 0` (Windows starts
  workers by re-importing `ai.py`): define the `Dataset` class at module top level and
  pass `persistent_workers=True`; otherwise use `num_workers=0`.
- `eval_set`: anything; it is only passed back to `evaluate`.
- `info`: a dict for the dashboard, for example
  `{"examples": 12000, "tokens": 2400000, "description": "chat logs from my_chats.jsonl"}`.

```python
def train_step(model, batch, device) -> torch.Tensor | dict
```
Move the batch to `device`, run the model and return the loss tensor. Do NOT
call `backward()`, `optimizer.step()` or `zero_grad()`; the harness does that.
You may return `{"loss": loss, "items": n}` where `items` is the number of
tokens or examples in the batch, so the dashboard can show throughput. Count
`items` on the CPU (before `.to(device)`); never call `.item()`, `int()` or
`float()` on a GPU tensor here, as that makes every step wait for the GPU.

```python
def evaluate(model, eval_set, device) -> dict[str, float]
```
Score the model on held-out data (never on training data). The harness already calls
`model.eval()`, `torch.no_grad()` and, on the GPU, the same bf16 autocast as training. Return plain floats, for example `{"loss": 1.92, "perplexity": 6.8}`
or `{"accuracy": 0.91, "loss": 0.31}`. Keep it fast (a few seconds).

## Optional

```python
METRICS = {"loss": "lower", "perplexity": "lower", "accuracy": "higher"}
```
Which way is better for each metric. The first one is the headline metric.
Without it, `accuracy` (higher) or `loss` (lower) is used.

```python
def sample(model, prompt: str, device) -> str
```
Run the model on one input and return text: a chatbot's reply, or a
classifier's label with confidence. Used for the side-by-side test prompts and
the Ask box. The harness calls `model.eval()`, `torch.no_grad()` and bf16 autocast first.

```python
TEST_PROMPTS = ["Hi! Who are you?", "Tell me a joke."]
```
Fixed inputs every version answers, so versions can be compared side by side.

```python
def save(model, out_dir: str) -> None
def load(out_dir: str, cfg, device) -> torch.nn.Module
```
How to write and read the trained weights. Without them the harness saves the
`state_dict` to `model.pt` and loads it into `build_model(cfg, device)`. Define
both for LoRA (save only the adapter) or for anything that the default does not suit.
When continuing from a saved version the harness calls `load` instead of
`build_model`, so `load` must build the model itself and must not load a second
copy of a base model. The Ask box calls `load` (or, without it, the default
path through `build_model`) WITHOUT calling `load_data`. So if the model needs
anything that comes from the data (label names, a vocabulary...), define `save`
and `load`: write it next to the weights in `save` and read it back in `load`.

## Rules

- Never print progress bars; the harness reports progress. Ordinary `print`
  lines are fine and show up in the terminal panel.
- Never download anything except the dataset in `cfg["data"]` and, for
  fine-tuning, the base model named in `cfg["model"]`.
- Honour `cfg["smoke"]`.
- Read local files with `encoding="utf-8-sig", errors="replace"` (`-sig` drops the
  byte-order mark Excel writes); for `csv` readers also pass `newline=""`.
