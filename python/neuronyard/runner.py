"""Train one version of an AI and report everything the dashboard needs.

Usage:
    python -m neuronyard.runner --ai <ai folder> --version 3
    python -m neuronyard.runner --ai <ai folder> --smoke      # quick check of ai.py
    python -m neuronyard.runner --ai <ai folder> --version 3 --resume

Output: ordinary log lines for the terminal panel, and machine-readable
events as lines that start with "@@NY " followed by JSON. Send "stop" on
stdin to save a checkpoint and exit.
"""
import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone

# Hugging Face "hub kernels" need Triton, which has no Windows build; without
# this, transformers models crash on model.train(). Also silence a noisy warning.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402

from .devices import list_devices, pick_device

EVENT = "@@NY "
STOP = threading.Event()


# ---------------------------------------------------------------- output

def emit(event_type, /, **data):
    print(EVENT + json.dumps({"type": event_type, **data}, default=float), flush=True)


def log(msg):
    print(msg, flush=True)


def fmt_time(s):
    if s is None or not math.isfinite(s):
        return "--"
    s = int(s)
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return f"{h}h{m:02d}m" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s")


def listen_for_stop():
    def run():
        try:
            for line in sys.stdin:
                if line.strip().lower() == "stop":
                    STOP.set()
                    return
        except Exception:  # noqa: BLE001  stdin closed or not a pipe
            pass
    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------- loading

def load_ai_module(ai_dir):
    path = os.path.join(ai_dir, "ai.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No ai.py in {ai_dir}")
    sys.path.insert(0, ai_dir)
    spec = importlib.util.spec_from_file_location("ai", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [f for f in ("build_model", "load_data", "train_step", "evaluate") if not hasattr(mod, f)]
    if missing:
        raise AttributeError(f"ai.py is missing required function(s): {', '.join(missing)}")
    return mod


def load_settings(ai_dir):
    with open(os.path.join(ai_dir, "neuronyard.json"), encoding="utf-8") as f:
        return json.load(f)


def metric_directions(ai, metrics):
    dirs = dict(getattr(ai, "METRICS", {}) or {})
    for k in metrics:
        if k not in dirs:
            dirs[k] = "higher" if any(w in k.lower() for w in ("acc", "f1", "score", "bleu")) else "lower"
    return dirs


def headline_metric(ai, metrics):
    declared = list((getattr(ai, "METRICS", {}) or {}).keys())
    for k in declared:
        if k in metrics:
            return k
    for k in ("accuracy", "loss"):
        if k in metrics:
            return k
    return next(iter(metrics), None)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_model(ai, model, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    if hasattr(ai, "save"):
        ai.save(model, out_dir)
    else:
        torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))


def load_model(ai, cfg, out_dir, device):
    if hasattr(ai, "load"):
        return ai.load(out_dir, cfg, device)
    model = ai.build_model(cfg, device)
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"), map_location=device))
    return model


def run_eval(ai, model, eval_set, device):
    model.eval()
    with torch.no_grad():
        metrics = ai.evaluate(model, eval_set, device)
    model.train()
    return {k: float(v) for k, v in metrics.items()}


def run_samples(ai, model, prompts, device):
    if not hasattr(ai, "sample"):
        return []
    model.eval()
    out = []
    with torch.no_grad():
        for p in prompts:
            try:
                out.append({"prompt": p, "output": str(ai.sample(model, p, device))})
            except Exception as e:  # noqa: BLE001  one bad prompt shouldn't stop training
                out.append({"prompt": p, "output": f"[error: {e}]"})
    model.train()
    return out


def lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def batches_forever(train_batches):
    epoch = 0
    while True:
        n = 0
        for b in train_batches:
            n += 1
            yield epoch, b
        if n == 0:
            raise RuntimeError("load_data returned no training batches.")
        epoch += 1


def thin(points, keep=1500):
    """Every n-th point, so long runs still give a small metrics.json."""
    if len(points) <= keep:
        return points
    n = math.ceil(len(points) / keep)
    return points[::n] + ([points[-1]] if (len(points) - 1) % n else [])


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)


# ---------------------------------------------------------------- main loop

def train(ai_dir, version, smoke=False, resume=False):
    settings = load_settings(ai_dir)
    name = settings.get("name", os.path.basename(ai_dir))
    cfg = dict(settings.get("cfg", {}))
    tcfg = dict(cfg.get("train", {}))
    cfg["smoke"] = smoke
    cfg["ai_dir"] = ai_dir

    device = pick_device(tcfg.get("device", "auto"))
    emit("hello", name=name, version=version, kind=settings.get("kind"), smoke=smoke,
         devices=list_devices(), device=str(device), torch=torch.__version__,
         cuda=torch.version.cuda, python=sys.version.split()[0])
    log(f"NeuronYard  {name}  {'smoke test' if smoke else f'V{version}'}  on {device}")

    emit("phase", phase="loading code")
    ai = load_ai_module(ai_dir)

    emit("phase", phase="loading data")
    t = time.time()
    train_batches, eval_set, data_info = ai.load_data(cfg)
    data_info = dict(data_info or {})
    try:
        data_info.setdefault("batches_per_epoch", len(train_batches))
    except TypeError:
        pass
    log(f"data ready in {time.time() - t:.1f}s  {data_info.get('description', '')}")

    emit("phase", phase="building model")
    model = ai.build_model(cfg, device)

    out_dir = None if smoke else os.path.join(ai_dir, "versions", f"v{version}")
    init_from = tcfg.get("init_from")
    start_step = 0
    trainer_state = None
    if resume and out_dir and os.path.exists(os.path.join(out_dir, "trainer_state.pt")):
        model = load_model(ai, cfg, out_dir, device)
        trainer_state = torch.load(os.path.join(out_dir, "trainer_state.pt"), map_location="cpu")
        start_step = trainer_state["step"]
        log(f"resuming V{version} from step {start_step}")
    elif init_from and not smoke:
        src = os.path.join(ai_dir, "versions", f"v{init_from}")
        model = load_model(ai, cfg, src, device)
        log(f"starting from V{init_from}'s weights")
    model.train()

    total_params, trainable = count_params(model)
    emit("info", params=total_params, trainable_params=trainable, data=data_info)
    log(f"model: {total_params:,} parameters ({trainable:,} trainable)")

    total_steps = 2 if smoke else int(tcfg.get("steps", 1000))
    if not smoke and tcfg.get("epochs") and data_info.get("batches_per_epoch"):
        total_steps = int(tcfg["epochs"] * data_info["batches_per_epoch"])
    eval_every = max(1, int(tcfg.get("eval_every", max(50, total_steps // 10))))
    base_lr = float(tcfg.get("lr", 3e-4))
    warmup = min(100, max(1, total_steps // 20))
    use_amp = device.type == "cuda" and tcfg.get("amp", True) and torch.cuda.is_bf16_supported()

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("build_model returned a model with no trainable parameters.")
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=float(tcfg.get("weight_decay", 0.01)))
    if trainer_state:
        opt.load_state_dict(trainer_state["optimizer"])

    prompts = list(tcfg.get("test_prompts") or getattr(ai, "TEST_PROMPTS", []) or [])
    if smoke:
        prompts = prompts[:1] or ["Hello"]

    history = trainer_state["history"] if trainer_state else {"loss": [], "eval": []}
    started = time.time() - (trainer_state["elapsed"] if trainer_state else 0.0)
    started_at = trainer_state["started_at"] if trainer_state else datetime.now(timezone.utc).isoformat()
    meta = {"name": name, "version": version, "kind": settings.get("kind"), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "params": total_params, "trainable_params": trainable, "data": data_info,
            "cfg": {k: v for k, v in cfg.items() if k not in ("smoke", "ai_dir")},
            "started_at": started_at, "total_steps": total_steps}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        write_json(os.path.join(out_dir, "metrics.json"), {**meta, "status": "training"})

    emit("phase", phase="training")
    emit("plan", total_steps=total_steps, start_step=start_step, eval_every=eval_every)

    step_ema = None
    eval_time = 0.0
    items_ema = None
    last_emit = 0.0
    last_log = 0.0
    metrics = {}
    stream = batches_forever(train_batches)
    epoch = 0
    # Skip ahead through the data when resuming so the epoch counter lines up.
    for _ in range(start_step):
        epoch, _b = next(stream)

    step = start_step
    while step < total_steps and not STOP.is_set():
        t0 = time.time()
        epoch, batch = next(stream)
        lr = lr_at(step, total_steps, base_lr, warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = ai.train_step(model, batch, device)
        loss_t, items = (out["loss"], out.get("items")) if isinstance(out, dict) else (out, None)
        if not torch.is_tensor(loss_t) or not loss_t.requires_grad:
            raise RuntimeError("train_step must return the loss as a tensor that is attached to the model (requires_grad).")
        opt.zero_grad(set_to_none=True)
        loss_t.float().backward()
        torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("grad_clip", 1.0)))
        opt.step()
        loss = float(loss_t.detach())
        if not math.isfinite(loss):
            raise RuntimeError(f"Loss became {loss} at step {step + 1}. Try a lower learning rate.")
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.time() - t0
        step_ema = dt if step_ema is None else 0.9 * step_ema + 0.1 * dt
        if items:
            ips = float(items) / max(dt, 1e-9)
            items_ema = ips if items_ema is None else 0.9 * items_ema + 0.1 * ips
        history["loss"].append([step, loss])

        if step % eval_every == 0 or step == total_steps:
            emit("phase", phase="evaluating")
            te = time.time()
            metrics = run_eval(ai, model, eval_set, device)
            eval_time = time.time() - te
            history["eval"].append([step, metrics])
            emit("eval", step=step, metrics=metrics, directions=metric_directions(ai, metrics),
                 headline=headline_metric(ai, metrics))
            log(f"eval @ {step}: " + "  ".join(f"{k} {v:.4g}" for k, v in metrics.items()))
            emit("phase", phase="training")

        now = time.time()
        remaining = total_steps - step
        evals_left = remaining // eval_every
        eta = remaining * (step_ema or 0) + evals_left * eval_time
        if now - last_emit > 0.25 or step == total_steps:
            last_emit = now
            emit("step", step=step, total=total_steps, loss=loss, lr=lr, epoch=epoch + 1,
                 elapsed=now - started, eta=eta, steps_per_sec=1 / max(step_ema, 1e-9),
                 items_per_sec=items_ema)
        if now - last_log > 2 or step == total_steps:
            last_log = now
            tp = f"  {items_ema:,.0f} items/s" if items_ema else ""
            log(f"step {step}/{total_steps}  epoch {epoch + 1}  loss {loss:.4g}  lr {lr:.2e}{tp}  "
                f"elapsed {fmt_time(now - started)}  left {fmt_time(eta)}")

    stopped = STOP.is_set() and step < total_steps
    elapsed = time.time() - started

    if smoke:
        emit("phase", phase="checking save and load")
        if not metrics:
            metrics = run_eval(ai, model, eval_set, device)
        samples = run_samples(ai, model, prompts, device)
        tmp = tempfile.mkdtemp(prefix="neuronyard-smoke-")
        try:
            save_model(ai, model, tmp)
            reloaded = load_model(ai, cfg, tmp, device)
            run_eval(ai, reloaded, eval_set, device)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        emit("samples", step=step, samples=samples)
        emit("done", status="smoke-ok", metrics=metrics, elapsed=elapsed)
        log("smoke test passed")
        return

    emit("phase", phase="saving")
    save_model(ai, model, out_dir)
    if stopped:
        torch.save({"step": step, "optimizer": opt.state_dict(), "history": history,
                    "elapsed": elapsed, "started_at": started_at},
                   os.path.join(out_dir, "trainer_state.pt"))
    else:
        if os.path.exists(os.path.join(out_dir, "trainer_state.pt")):
            os.remove(os.path.join(out_dir, "trainer_state.pt"))
        emit("phase", phase="testing prompts")
        samples = run_samples(ai, model, prompts, device)
        write_json(os.path.join(out_dir, "samples.json"), samples)
        emit("samples", step=step, samples=samples)

    status = "stopped" if stopped else "done"
    write_json(os.path.join(out_dir, "metrics.json"), {
        **meta, "status": status, "steps_done": step, "elapsed": elapsed,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "final_metrics": metrics, "directions": metric_directions(ai, metrics),
        "headline": headline_metric(ai, metrics),
        "history": {"loss": thin(history["loss"]), "eval": history["eval"]},
        "items_per_sec": items_ema,
    })
    emit("done", status=status, metrics=metrics, elapsed=elapsed, steps_done=step)
    log(f"{'stopped at step ' + str(step) + ', checkpoint saved' if stopped else 'finished'} "
        f"in {fmt_time(elapsed)}  ->  {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", required=True, help="the AI's folder")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    listen_for_stop()
    try:
        train(os.path.abspath(args.ai), args.version, smoke=args.smoke, resume=args.resume)
    except Exception as e:  # noqa: BLE001  report every failure to the app
        tb = traceback.format_exc()
        log(tb)
        emit("error", message=f"{type(e).__name__}: {e}", traceback=tb)
        sys.exit(1)


if __name__ == "__main__":
    main()
