"""Train one version of an AI and report everything the dashboard needs.

Usage:
    python -m neuronyard.runner --ai <ai folder> --version 3
    python -m neuronyard.runner --ai <ai folder> --smoke      # quick check of ai.py
    python -m neuronyard.runner --ai <ai folder> --version 3 --resume

Output: ordinary log lines for the terminal panel, and machine-readable
events as lines that start with "@@NY " followed by JSON (NaN/Infinity are
written as null). Send "stop" on stdin to save a checkpoint and exit.
"""
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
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

from .devices import list_devices, pick_device  # noqa: E402

try:
    import numpy as np  # noqa: E402
except Exception:  # noqa: BLE001
    np = None

EVENT = "@@NY "
STOP = threading.Event()
WARMUP_STEPS = 3      # the first steps are slow (CUDA warm-up); not counted in the time per step
MAX_BAD_STEPS = 20    # give up after this many NaN/inf steps in a row
OOM_HINT = ("The GPU ran out of memory. Try a smaller batch_size, a shorter context / max_len, "
            "a smaller model, or gradient checkpointing in ai.py.")


class SmokeStopped(Exception):
    """STOP arrived during a smoke test: that is a failed test, not a pass."""


class NonFiniteLoss(RuntimeError):
    pass


# ---------------------------------------------------------------- output

class SafeStream:
    """Wraps stdout/stderr: never raises when the app has gone away, and
    remembers whether the last write ended a line (so events start on a new line)."""

    def __init__(self, stream, on_broken=None):
        self._s, self._on_broken = stream, on_broken
        self.at_line_start = True
        self.broken = False

    def _broke(self):
        if not self.broken:
            self.broken = True
            if self._on_broken:
                self._on_broken()

    def write(self, s):
        if self.broken:
            return len(s)
        try:
            n = self._s.write(s)
        except (OSError, ValueError):
            self._broke()
            return len(s)
        if s:
            self.at_line_start = s.endswith("\n")
        return n

    def flush(self):
        if self.broken:
            return
        try:
            self._s.flush()
        except (OSError, ValueError):
            self._broke()

    def __getattr__(self, name):
        return getattr(self._s, name)


def setup_stdio(on_broken=None):
    """UTF-8 output that survives odd characters and a closed pipe. If stdout
    breaks (the app quit), `on_broken` runs; the runner uses it to stop and save."""
    for name in ("stdout", "stderr"):
        s = getattr(sys, name)
        if s is None or isinstance(s, SafeStream):
            continue
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001  not a TextIOWrapper
            pass
        setattr(sys, name, SafeStream(s, on_broken if name == "stdout" else None))


def clean(x):
    """JSON-safe copy: NaN/inf -> None, tensors/numpy -> plain numbers or lists."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, dict):
        return {k if isinstance(k, str) else str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    if torch.is_tensor(x):
        return clean(x.item() if x.numel() == 1 else x.tolist())
    if hasattr(x, "tolist"):  # numpy arrays and scalars
        return clean(x.tolist())
    try:
        return clean(float(x))
    except (TypeError, ValueError):
        return str(x)


def dumps(obj, **kw):
    return json.dumps(clean(obj), allow_nan=False, **kw)


def emit(event_type, /, **data):
    out = sys.stdout
    if out is None:
        return
    line = EVENT + dumps({"type": event_type, **data})
    try:
        # ai.py may have printed without a newline; never glue an event onto that.
        out.write(("" if getattr(out, "at_line_start", False) else "\n") + line + "\n")
        out.flush()
    except (OSError, ValueError):
        pass


def log(msg):
    out = sys.stdout
    if out is None:
        return
    try:
        out.write(("" if getattr(out, "at_line_start", False) else "\n") + f"{msg}\n")
        out.flush()
    except (OSError, ValueError):
        pass


def fmt_time(s):
    if s is None or not math.isfinite(s):
        return "--"
    s = int(s)
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return f"{h}h{m:02d}m" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s")


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def describe_error(e):
    msg = f"{type(e).__name__}: {e}"
    return f"{OOM_HINT}\n\nOriginal error: {msg}" if is_oom(e) else msg


def _stdin_lines():
    """Lines from stdin. On Windows a pipe is polled instead of read with a
    blocking call: while a blocking read is pending, new processes (DataLoader
    workers) hang at startup."""
    if os.name == "nt" and sys.stdin is not None:
        try:
            import _winapi
            import msvcrt
            fd = sys.stdin.fileno()
            handle = msvcrt.get_osfhandle(fd)
            _winapi.PeekNamedPipe(handle, 0)
        except Exception:  # noqa: BLE001  not a pipe (a console or a file): read normally
            pass
        else:
            buf = b""
            while True:
                try:
                    avail = _winapi.PeekNamedPipe(handle, 0)[0]
                except OSError:  # the other end closed
                    return
                if not avail:
                    time.sleep(0.1)
                    continue
                data = os.read(fd, avail)
                if not data:
                    return
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode("utf-8", errors="replace")
    yield from sys.stdin


def listen_for_stop():
    def run():
        try:
            for line in _stdin_lines():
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
    if ai_dir not in sys.path:
        sys.path.insert(0, ai_dir)
    spec = importlib.util.spec_from_file_location("ai", path)
    mod = importlib.util.module_from_spec(spec)
    # Registered before running it, so classes defined in ai.py can be pickled
    # (DataLoader worker processes on Windows re-import it as "ai").
    sys.modules["ai"] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop("ai", None)
        raise
    missing = [f for f in ("build_model", "load_data", "train_step", "evaluate") if not hasattr(mod, f)]
    if missing:
        raise AttributeError(f"ai.py is missing required function(s): {', '.join(missing)}")
    return mod


def load_settings(ai_dir):
    with open(os.path.join(ai_dir, "neuronyard.json"), encoding="utf-8-sig") as f:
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
    # Load to the CPU first so the GPU never holds two copies of the weights.
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"), map_location="cpu"))
    return model


STATE_FILE = "trainer_state.pt"
CKPT_TMP = ".checkpoint-tmp"
FINAL_TMP = ".final-tmp"


def retry(fn, *args, tries=6):
    """Run fn, retrying a few times on PermissionError (OneDrive or antivirus
    briefly locking a file), with a short back-off (about 3 s in all)."""
    for i in range(tries):
        try:
            return fn(*args)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 * 2 ** i)


def remove_quietly(path):
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def move_in(src_dir, out_dir, skip=(), moved=None):
    """Move every file/folder of src_dir into out_dir, replacing what is there."""
    for name in os.listdir(src_dir):
        if name in skip:
            continue
        dst = os.path.join(out_dir, name)
        if os.path.isdir(dst) and not os.path.islink(dst):
            retry(shutil.rmtree, dst)
        retry(os.replace, os.path.join(src_dir, name), dst)
        if moved is not None:
            moved.append(name)


def save_checkpoint(ai, model, out_dir, state):
    """Weights + trainer_state.pt, written to a temp folder first and then moved
    in. The old trainer_state.pt is moved aside (not deleted) until the new files
    are ready, and is never left next to weights it doesn't match."""
    tmp = os.path.join(out_dir, CKPT_TMP)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        save_model(ai, model, tmp)
        torch.save(state, os.path.join(tmp, STATE_FILE))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    final = os.path.join(out_dir, STATE_FILE)
    aside = final + ".old"
    had_old = os.path.exists(final)
    if had_old:
        retry(os.replace, final, aside)
    moved = []
    try:
        move_in(tmp, out_dir, skip={STATE_FILE}, moved=moved)
        retry(os.replace, os.path.join(tmp, STATE_FILE), final)
    except BaseException:
        if had_old and not moved and not os.path.exists(final):
            try:  # nothing was replaced: the old checkpoint is still whole
                os.replace(aside, final)
            except OSError:
                pass
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    remove_quietly(aside)
    shutil.rmtree(tmp, ignore_errors=True)


def save_final(ai, model, out_dir):
    """The finished weights, written to a temp folder and then moved in."""
    tmp = os.path.join(out_dir, FINAL_TMP)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        save_model(ai, model, tmp)
        move_in(tmp, out_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def remove_leftovers(out_dir):
    """Temp folders of a save that was killed (they hold a full copy of the weights)."""
    for name in (CKPT_TMP, FINAL_TMP, STATE_FILE + ".old"):
        remove_quietly(os.path.join(out_dir, name))


def file_sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def amp_enabled(device, tcfg):
    return device.type == "cuda" and bool(tcfg.get("amp", True)) and torch.cuda.is_bf16_supported()


def autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def run_eval(ai, model, eval_set, device, amp=False):
    model.eval()
    try:
        with torch.no_grad(), autocast(device, amp):
            metrics = ai.evaluate(model, eval_set, device)
    finally:
        model.train()
    return {k: float(v) for k, v in metrics.items()}


def run_samples(ai, model, prompts, device, amp=False):
    if not hasattr(ai, "sample"):
        return []
    model.eval()
    out = []
    try:
        with torch.no_grad(), autocast(device, amp):
            for p in prompts:
                if STOP.is_set():  # keep the answers we have
                    break
                try:
                    out.append({"prompt": p, "output": str(ai.sample(model, p, device))})
                except Exception as e:  # noqa: BLE001  one bad prompt shouldn't stop training
                    out.append({"prompt": p, "output": f"[error: {e}]"})
    finally:
        model.train()
    return out


def lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def batches_forever(train_batches, start_step=0):
    """(epoch, batch) forever. When resuming at `start_step`, start in the epoch
    that step falls in and only run the rest of that epoch's batches."""
    try:
        n = len(train_batches)
    except TypeError:
        n = None
    if n == 0:
        raise RuntimeError("load_data returned no training batches.")
    if n is None:
        # No len(): count through the data the slow way to line up the epoch.
        def plain():
            epoch = 0
            while True:
                count = 0
                for b in train_batches:
                    count += 1
                    yield epoch, b
                if count == 0:
                    raise RuntimeError("load_data returned no training batches.")
                epoch += 1
        stream = plain()
        for _ in range(start_step):
            next(stream)
        yield from stream
        return
    epoch, done_in_epoch = divmod(start_step, n)
    while True:
        count = 0
        for b in train_batches:
            if count >= n - done_in_epoch:
                break
            count += 1
            yield epoch, b
        if count == 0:
            raise RuntimeError("load_data returned no training batches.")
        epoch += 1
        done_in_epoch = 0


def thin(points, keep=1500):
    """Every n-th point, so long runs still give a small metrics.json."""
    if len(points) <= keep:
        return points
    n = math.ceil(len(points) / keep)
    return points[::n] + ([points[-1]] if (len(points) - 1) % n else [])


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_json(path, obj):
    text = dumps(obj, indent=2)
    tmp = path + ".tmp"
    try:
        _write_text(tmp, text)
        retry(os.replace, tmp, path)
    except PermissionError:
        # Something keeps the file locked; write it in place instead.
        retry(_write_text, path, text)
        remove_quietly(tmp)


def update_json(path, **fields):
    """Change a few fields of an existing JSON file (e.g. mark a version failed)."""
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8-sig") as f:
            obj = json.load(f)
        obj.update(fields)
        write_json(path, obj)
    except Exception as e:  # noqa: BLE001
        log(f"(could not update {path}: {e})")


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    if np is not None:
        np.random.seed(seed % 2**32)


def get_rng_state(device):
    s = {"torch": torch.get_rng_state(), "random": random.getstate()}
    if device.type == "cuda":
        s["cuda"] = torch.cuda.get_rng_state_all()
    if np is not None:
        s["numpy"] = np.random.get_state()
    return s


def set_rng_state(s, device):
    try:
        torch.set_rng_state(s["torch"])
        random.setstate(s["random"])
        if device.type == "cuda" and "cuda" in s and len(s["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(s["cuda"])
        if np is not None and "numpy" in s:
            np.random.set_state(s["numpy"])
    except Exception as e:  # noqa: BLE001  a different machine/setup: just carry on
        log(f"(could not restore the random state: {e})")


def make_optimizer(params, lr, weight_decay, device):
    """AdamW; the fused CUDA version when possible (faster, and it can skip a
    NaN step on the GPU without waiting for it). Returns (optimizer, fused)."""
    if device.type == "cuda" and all(p.is_cuda and p.is_floating_point() for p in params):
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True), True
        except (RuntimeError, ValueError, TypeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay), False


# ---------------------------------------------------------------- main loop

def train(ai_dir, version, smoke=False, resume=False):
    settings = load_settings(ai_dir)
    name = settings.get("name", os.path.basename(ai_dir))
    out_dir = None if smoke else os.path.join(ai_dir, "versions", f"v{version}")
    state_path = os.path.join(out_dir, STATE_FILE) if out_dir else None
    metrics_path = os.path.join(out_dir, "metrics.json") if out_dir else None
    resume = resume and not smoke
    if out_dir and os.path.isdir(out_dir):
        remove_leftovers(out_dir)

    resume_usable = False     # trainer_state.pt loaded and matches ai.py
    start_step = 0

    def stopped_before_training():
        if smoke:
            raise SmokeStopped()
        emit("done", status="stopped", metrics={}, elapsed=0.0, steps_done=start_step)
        log("stopped before training started; nothing was changed")

    try:
        trainer_state = None
        saved_cfg = copy.deepcopy(settings.get("cfg", {}))   # the settings this run trains with
        ai_hash = file_sha256(os.path.join(ai_dir, "ai.py"))
        if resume:
            if not os.path.exists(state_path):
                raise FileNotFoundError(
                    f"Nothing to resume: V{version} has no saved checkpoint (no {state_path}). "
                    "Train a new version instead.")
            trainer_state = torch.load(state_path, map_location="cpu", weights_only=False)
            start_step = int(trainer_state["step"])
            if trainer_state.get("ai_hash") and ai_hash and trainer_state["ai_hash"] != ai_hash:
                raise RuntimeError(f"ai.py changed since V{version} was stopped, so it can't be resumed. "
                                   "Train a new version instead.")
            resume_usable = True
            if isinstance(trainer_state.get("cfg"), dict):
                saved_cfg = copy.deepcopy(trainer_state["cfg"])   # not today's neuronyard.json
        cfg = copy.deepcopy(saved_cfg)
        tcfg = dict(cfg.get("train", {}))
        cfg["smoke"] = smoke
        cfg["ai_dir"] = ai_dir

        seed_everything(int(tcfg.get("seed", 0)))
        torch.set_float32_matmul_precision("high")
        device = pick_device(tcfg.get("device", "auto"))
        emit("hello", name=name, version=version, kind=settings.get("kind"), smoke=smoke,
             devices=list_devices(), device=str(device), torch=torch.__version__,
             cuda=torch.version.cuda, python=sys.version.split()[0])
        log(f"NeuronYard  {name}  {'smoke test' if smoke else f'V{version}'}  on {device}")
        if resume and not trainer_state.get("cfg"):
            log("(this checkpoint is from an older NeuronYard: resuming with the current settings)")

        emit("phase", phase="loading code")
        ai = load_ai_module(ai_dir)
        if STOP.is_set():
            return stopped_before_training()

        emit("phase", phase="loading data")
        t = time.time()
        train_batches, eval_set, data_info = ai.load_data(cfg)
        data_info = dict(data_info or {})
        try:
            data_info.setdefault("batches_per_epoch", len(train_batches))
        except TypeError:
            pass
        log(f"data ready in {time.time() - t:.1f}s  {data_info.get('description', '')}")
        if STOP.is_set():
            return stopped_before_training()

        emit("phase", phase="building model")
        init_from = tcfg.get("init_from")
        # Build OR load, never both, so the GPU only ever holds one copy of the model.
        if resume:
            model = load_model(ai, cfg, out_dir, device)
            log(f"resuming V{version} from step {start_step}")
        elif init_from and not smoke:
            src = os.path.join(ai_dir, "versions", f"v{init_from}")
            if not os.path.isdir(src):
                raise FileNotFoundError(f"Can't start from V{init_from}: {src} does not exist.")
            model = load_model(ai, cfg, src, device)
            log(f"starting from V{init_from}'s weights")
        else:
            model = ai.build_model(cfg, device)
        model.train()
        if STOP.is_set():
            return stopped_before_training()

        total_params, trainable = count_params(model)
        emit("info", params=total_params, trainable_params=trainable, data=data_info)
        log(f"model: {total_params:,} parameters ({trainable:,} trainable)")

        total_steps = 2 if smoke else int(tcfg.get("steps", 1000))
        if not smoke and tcfg.get("epochs") and data_info.get("batches_per_epoch"):
            total_steps = int(tcfg["epochs"] * data_info["batches_per_epoch"])
        eval_every = max(1, int(tcfg.get("eval_every", max(50, total_steps // 10))))
        base_lr = float(tcfg.get("lr", 3e-4))
        warmup = min(100, max(1, total_steps // 20))
        use_amp = amp_enabled(device, tcfg)
        clip = float(tcfg.get("grad_clip", 1.0))

        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("build_model returned a model with no trainable parameters.")
        opt, fused = make_optimizer(params, base_lr, float(tcfg.get("weight_decay", 0.01)), device)
        if trainer_state:
            opt.load_state_dict(trainer_state["optimizer"])
            # The saved param groups decide: a checkpoint from a non-fused optimizer
            # (CPU, older harness) stays non-fused.
            fused = all(g.get("fused") for g in opt.param_groups)
            if fused and device.type != "cuda":
                for g in opt.param_groups:
                    g["fused"] = False
                fused = False

        prompts = list(tcfg.get("test_prompts") or getattr(ai, "TEST_PROMPTS", []) or [])
        if smoke:
            prompts = prompts[:1] or ["Hello"]

        history = trainer_state["history"] if trainer_state else {"loss": [], "eval": []}
        skipped_total = int(trainer_state.get("skipped_steps", 0)) if trainer_state else 0
        started = time.time() - (trainer_state["elapsed"] if trainer_state else 0.0)
        started_at = trainer_state["started_at"] if trainer_state else datetime.now(timezone.utc).isoformat()
        meta = {"name": name, "version": version, "kind": settings.get("kind"), "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "params": total_params, "trainable_params": trainable, "data": data_info,
                "cfg": {k: v for k, v in cfg.items() if k not in ("smoke", "ai_dir")},
                "started_at": started_at, "total_steps": total_steps}

        step = start_step
        saved_step, saved_skipped = start_step, skipped_total   # what the checkpoint on disk holds
        metrics, metrics_step = {}, None
        if history["eval"] and history["eval"][-1][0] <= start_step:
            metrics = dict(history["eval"][-1][1])
            if history["eval"][-1][0] == start_step:
                metrics_step = start_step
        items_ema = None

        def record(status, **extra):
            """metrics.json: everything so far (also while training, so a killed run keeps it)."""
            r = {**meta, "status": status, "steps_done": step, "elapsed": time.time() - started,
                 "final_metrics": metrics, "directions": metric_directions(ai, metrics),
                 "headline": headline_metric(ai, metrics),
                 "history": {"loss": thin(history["loss"]), "eval": history["eval"]},
                 "items_per_sec": items_ema, "skipped_steps": skipped_total}
            if status != "training":
                r["finished_at"] = datetime.now(timezone.utc).isoformat()
            r.update(extra)
            return r

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            write_json(metrics_path, record("training", resumable=bool(trainer_state)))
    except SmokeStopped:
        raise
    except BaseException as e:
        if resume and metrics_path:
            update_json(metrics_path, status="failed", error=describe_error(e),
                        resumable=resume_usable and os.path.exists(state_path))
        raise

    emit("phase", phase="training")
    emit("plan", total_steps=total_steps, start_step=start_step, eval_every=eval_every)
    if trainer_state and trainer_state.get("rng"):
        set_rng_state(trainer_state["rng"], device)

    epoch = 0
    last_loss = None

    # Timing. Nothing here waits for the GPU except flush_pending(), a few times a second.
    pending = []                  # (step, loss tensor) since the last report
    pending_items = []
    bad_new = bad_run = None      # NaN/inf step counters, kept on the GPU
    t_loop = time.time()
    eval_secs = 0.0               # time spent in evals/checkpoints since t_loop
    mark = None                   # (time, step, eval_secs) once warm-up is over
    last_report = (t_loop, start_step, 0.0)
    step_time = None              # seconds per step after warm-up
    eval_time = None              # seconds per eval (+ checkpoint)
    last_emit = last_log = 0.0

    def evals_left():
        def n_at(s):
            return s // eval_every
        return n_at(total_steps) - n_at(step) + (1 if total_steps % eval_every else 0)

    def flush_pending():
        """Read the losses and NaN/inf counters off the GPU into history.
        Returns (items since the last flush, current run of bad steps)."""
        nonlocal pending, pending_items, skipped_total, last_loss
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        losses = torch.stack([l for _, l in pending]).tolist() if pending else []
        finite = [(s, v) for (s, _), v in zip(pending, losses) if math.isfinite(v)]
        history["loss"].extend([s, v] for s, v in finite)
        items = sum(float(i) for i in pending_items) if pending_items else 0.0
        pending, pending_items = [], []
        run = 0
        if bad_new is not None:
            bad, run = int(bad_new.item()), int(bad_run.item())
            bad_new.zero_()
            if bad:
                skipped_total += bad
                log(f"skipped {bad} step(s) with a NaN/inf loss or gradient (total {skipped_total})")
        if finite:
            last_loss = sum(v for _, v in finite) / len(finite)
        return items, run

    def report(force_log=False):
        nonlocal step_time, items_ema, last_report, last_emit, last_log
        items, run = flush_pending()
        if run >= MAX_BAD_STEPS:
            raise NonFiniteLoss(
                f"The loss was NaN/inf for {run} steps in a row (at step {step}). "
                "A lower learning rate usually fixes this.")
        now = time.time()
        t0, s0, e0 = last_report
        busy = now - t0 - (eval_secs - e0)
        if items and step > s0 and busy > 0:
            ips = items / busy
            items_ema = ips if items_ema is None else 0.7 * items_ema + 0.3 * ips
        last_report = (now, step, eval_secs)
        if mark and step > mark[1]:
            step_time = (now - mark[0] - (eval_secs - mark[2])) / (step - mark[1])
        done = step - start_step
        st = step_time if step_time is not None else (now - t_loop - eval_secs) / max(1, done)
        left = evals_left()
        eta = (total_steps - step) * st + left * (eval_time or 0.0)
        rough = step_time is None or (eval_time is None and left > 0)

        last_emit = now
        if last_loss is not None:
            emit("step", step=step, total=total_steps, loss=last_loss, lr=lr, epoch=epoch + 1,
                 elapsed=now - started, eta=eta, steps_per_sec=1 / max(st, 1e-9),
                 items_per_sec=items_ema, eta_rough=rough, skipped_steps=skipped_total)
        if now - last_log > 2 or force_log:
            last_log = now
            tp = f"  {items_ema:,.0f} items/s" if items_ema else ""
            ls = f"{last_loss:.4g}" if last_loss is not None else "--"
            log(f"step {step}/{total_steps}  epoch {epoch + 1}  loss {ls}  lr {lr:.2e}{tp}  "
                f"elapsed {fmt_time(now - started)}  left {'~' if rough else ''}{fmt_time(eta)}")

    def checkpoint():
        """Weights + trainer state for --resume, and metrics.json with the progress so far."""
        nonlocal saved_step, saved_skipped
        save_checkpoint(ai, model, out_dir, {
            "step": step, "optimizer": opt.state_dict(), "history": history,
            "elapsed": time.time() - started, "started_at": started_at,
            "rng": get_rng_state(device), "skipped_steps": skipped_total,
            "cfg": saved_cfg, "ai_hash": ai_hash})
        saved_step, saved_skipped = step, skipped_total
        write_json(metrics_path, record("training", resumable=True))

    def evaluate_now():
        nonlocal metrics, metrics_step
        emit("phase", phase="evaluating")
        metrics = run_eval(ai, model, eval_set, device, use_amp)
        metrics_step = step
        history["eval"].append([step, metrics])
        emit("eval", step=step, metrics=metrics, directions=metric_directions(ai, metrics),
             headline=headline_metric(ai, metrics))
        log(f"eval @ {step}: " + "  ".join(f"{k} {v:.4g}" for k, v in metrics.items()))

    def on_fatal(e):
        """Save what we have so the run can be resumed, then let the error through."""
        nonlocal metrics, step, skipped_total
        if smoke or out_dir is None:
            return
        try:
            flush_pending()
        except BaseException:  # noqa: BLE001  e.g. the GPU itself failed
            pass
        try:
            opt.zero_grad(set_to_none=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if step > saved_step:
                emit("phase", phase="saving")
                checkpoint()
                log(f"saved a checkpoint at step {step} after the error")
        except BaseException as e2:  # noqa: BLE001
            log(f"could not save a checkpoint after the error: {type(e2).__name__}: {e2}")
        resumable = os.path.exists(state_path)
        if resumable and saved_step < step:
            # Describe the checkpoint on disk, not the steps after it that were lost.
            step, skipped_total = saved_step, saved_skipped
            history["loss"] = [p for p in history["loss"] if p[0] <= step]
            history["eval"] = [p for p in history["eval"] if p[0] <= step]
            metrics = dict(history["eval"][-1][1]) if history["eval"] else {}
        elif not metrics and history["eval"]:
            metrics = dict(history["eval"][-1][1])
        try:
            write_json(metrics_path, record("failed", error=describe_error(e), resumable=resumable))
        except Exception:  # noqa: BLE001
            pass

    lr = lr_at(step, total_steps, base_lr, warmup)
    final_saved = False
    stream = batches_forever(train_batches, start_step)
    try:
        while step < total_steps and not STOP.is_set():
            epoch, batch = next(stream)
            lr = lr_at(step, total_steps, base_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            with autocast(device, use_amp):
                out = ai.train_step(model, batch, device)
            loss_t, items = (out["loss"], out.get("items")) if isinstance(out, dict) else (out, None)
            if not torch.is_tensor(loss_t) or not loss_t.requires_grad:
                raise RuntimeError("train_step must return the loss as a tensor that is attached to the model (requires_grad).")
            opt.zero_grad(set_to_none=True)
            loss_t.float().backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, clip if clip > 0 else float("inf"))
            loss_d = loss_t.detach().float().reshape(())
            # Never step on a NaN/inf loss or gradient: that would ruin the weights.
            bad = (~torch.isfinite(loss_d) | ~torch.isfinite(gnorm.to(loss_d.device))).float()
            if bad_new is None:
                bad_new, bad_run = torch.zeros_like(bad), torch.zeros_like(bad)
            if fused:
                opt.found_inf = bad   # the fused kernel skips the update on the GPU
                opt.step()
            elif not bad.item():
                opt.step()
            bad_new += bad
            bad_run = (bad_run + bad) * bad
            step += 1
            pending.append((step, loss_d))
            if items is not None:
                pending_items.append(items.detach() if torch.is_tensor(items) else items)
            if step == start_step + WARMUP_STEPS:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                mark = (time.time(), step, eval_secs)

            is_eval = step % eval_every == 0 or step == total_steps
            if is_eval or len(pending) >= 256 or time.time() - last_emit > 0.25:
                report(force_log=step == total_steps)
            if is_eval:
                te = time.time()
                evaluate_now()
                if out_dir and step < total_steps:
                    # So a crash or power cut loses at most one eval interval. A failed
                    # save (disk full, file locked) is not a reason to stop training.
                    try:
                        checkpoint()
                    except Exception as e:  # noqa: BLE001
                        msg = f"could not save a checkpoint at step {step} ({type(e).__name__}: {e}); training goes on"
                        log(f"warning: {msg}")
                        emit("warning", message=msg, step=step)
                dt = time.time() - te
                eval_secs += dt
                eval_time = dt if eval_time is None else 0.5 * eval_time + 0.5 * dt
                emit("phase", phase="training")
        if pending:
            report(force_log=True)

        stopped = STOP.is_set() and step < total_steps

        if smoke:
            if STOP.is_set():
                raise SmokeStopped()
            emit("phase", phase="checking save and load")
            if not metrics:
                metrics = run_eval(ai, model, eval_set, device, use_amp)
            samples = run_samples(ai, model, prompts, device, use_amp)
            tmp = tempfile.mkdtemp(prefix="neuronyard-smoke-")
            try:
                save_model(ai, model, tmp)
                # Free the trained copy before loading it back, as a real resume would.
                opt.zero_grad(set_to_none=True)
                opt = params = model = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                reloaded = load_model(ai, cfg, tmp, device)
                run_eval(ai, reloaded, eval_set, device, use_amp)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            if STOP.is_set():
                raise SmokeStopped()
            emit("samples", step=step, samples=samples)
            emit("done", status="smoke-ok", metrics=metrics, elapsed=time.time() - started)
            log("smoke test passed")
            return

        # A headline metric for this exact step, also when stopped between evals.
        if metrics_step != step:
            try:
                evaluate_now()
            except Exception as e:  # noqa: BLE001
                if not stopped:
                    raise
                log(f"final eval failed ({type(e).__name__}: {e}); keeping the last one")

        emit("phase", phase="saving")
        if stopped:
            checkpoint()
        else:
            # Final weights in place and recorded as done BEFORE the checkpoint goes,
            # so neither a crash nor a Stop during the test prompts loses the version.
            save_final(ai, model, out_dir)
            write_json(metrics_path, record("done"))
            final_saved = True
            remove_quietly(state_path)
            remove_leftovers(out_dir)
            emit("phase", phase="testing prompts")
            try:
                samples = run_samples(ai, model, prompts, device, use_amp)
                write_json(os.path.join(out_dir, "samples.json"), samples)
                emit("samples", step=step, samples=samples)
            except Exception as e:  # noqa: BLE001  the version itself is safe
                log(f"warning: the test prompts failed ({type(e).__name__}: {e})")
    except SmokeStopped:
        raise
    except BaseException as e:
        if not final_saved:
            on_fatal(e)
        raise

    status = "stopped" if stopped else "done"
    elapsed = time.time() - started
    write_json(metrics_path, record(status, resumable=stopped))
    emit("done", status=status, metrics=metrics, elapsed=elapsed, steps_done=step,
         skipped_steps=skipped_total)
    log(f"{'stopped at step ' + str(step) + ', checkpoint saved' if stopped else 'finished'} "
        f"in {fmt_time(elapsed)}  ->  {out_dir}")


def main():
    setup_stdio(on_broken=STOP.set)   # the app went away: stop and save a checkpoint
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", required=True, help="the AI's folder")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    listen_for_stop()
    try:
        train(os.path.abspath(args.ai), args.version, smoke=args.smoke, resume=args.resume)
    except SmokeStopped:
        msg = "The smoke test was stopped before it finished."
        log(msg)
        emit("error", message=msg, traceback="", stopped=True)
        sys.exit(1)
    except BaseException as e:  # noqa: BLE001  report every failure to the app
        if isinstance(e, SystemExit):
            raise
        tb = traceback.format_exc()
        log(tb)
        emit("error", message=describe_error(e), traceback=tb, oom=is_oom(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
