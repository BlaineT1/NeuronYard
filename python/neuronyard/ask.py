"""Keep one trained version loaded and answer prompts.

Usage: python -m neuronyard.ask --ai <folder> --version 2
Reads one JSON line per prompt on stdin: {"id": 1, "prompt": "hi"}
Writes "@@NY " + {"type": "answer", "id": 1, "output": "..."} per prompt.
"""
import argparse
import json
import os
import sys
import traceback

import torch

from .devices import pick_device
from .runner import (amp_enabled, autocast, describe_error, emit, is_oom, load_ai_module,
                     load_model, load_settings, setup_stdio)


def main():
    setup_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", required=True)
    ap.add_argument("--version", type=int, required=True)
    args = ap.parse_args()
    ai_dir = os.path.abspath(args.ai)

    try:
        settings = load_settings(ai_dir)
        cfg = dict(settings.get("cfg", {}))
        cfg["smoke"] = False
        cfg["ai_dir"] = ai_dir
        tcfg = cfg.get("train", {}) or {}
        torch.set_float32_matmul_precision("high")
        device = pick_device(tcfg.get("device", "auto"))
        use_amp = amp_enabled(device, tcfg)
        ai = load_ai_module(ai_dir)
        if not hasattr(ai, "sample"):
            raise RuntimeError("This AI's ai.py has no sample() function, so it can't answer prompts.")
        model = load_model(ai, cfg, os.path.join(ai_dir, "versions", f"v{args.version}"), device)
        model.eval()
        emit("ready", device=str(device))
    except Exception as e:  # noqa: BLE001
        emit("error", message=describe_error(e), traceback=traceback.format_exc(), oom=is_oom(e))
        sys.exit(1)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        try:
            with torch.no_grad(), autocast(device, use_amp):
                out = ai.sample(model, req["prompt"], device)
            emit("answer", id=req.get("id"), output=str(out))
        except Exception as e:  # noqa: BLE001
            emit("answer", id=req.get("id"), output=f"[error: {describe_error(e)}]")


if __name__ == "__main__":
    main()
