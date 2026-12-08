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
from .runner import EVENT, load_ai_module, load_model, load_settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", required=True)
    ap.add_argument("--version", type=int, required=True)
    args = ap.parse_args()
    ai_dir = os.path.abspath(args.ai)

    def emit(event_type, /, **d):
        print(EVENT + json.dumps({"type": event_type, **d}), flush=True)

    try:
        settings = load_settings(ai_dir)
        cfg = dict(settings.get("cfg", {}))
        cfg["smoke"] = False
        cfg["ai_dir"] = ai_dir
        device = pick_device(cfg.get("train", {}).get("device", "auto"))
        ai = load_ai_module(ai_dir)
        if not hasattr(ai, "sample"):
            raise RuntimeError("This AI's ai.py has no sample() function, so it can't answer prompts.")
        model = load_model(ai, cfg, os.path.join(ai_dir, "versions", f"v{args.version}"), device)
        model.eval()
        emit("ready", device=str(device))
    except Exception as e:  # noqa: BLE001
        emit("error", message=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        sys.exit(1)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            with torch.no_grad():
                out = ai.sample(model, req["prompt"], device)
            emit("answer", id=req.get("id"), output=str(out))
        except Exception as e:  # noqa: BLE001
            emit("answer", id=req.get("id"), output=f"[error: {type(e).__name__}: {e}]")


if __name__ == "__main__":
    main()
