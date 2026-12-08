"""Find compute devices and pick the one an AI trains on."""
import platform

import torch


def list_devices():
    """Every device the harness can train on, GPUs first."""
    out = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append({
                "id": f"cuda:{i}",
                "kind": "gpu",
                "name": p.name,
                "memory_gb": round(p.total_memory / 2**30, 1),
            })
    out.append({"id": "cpu", "kind": "cpu", "name": platform.processor() or "CPU", "memory_gb": None})
    return out


def pick_device(wanted="auto"):
    """'auto' means the first GPU if there is one, else the CPU."""
    if wanted in (None, "", "auto"):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if wanted.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device {wanted} was chosen, but PyTorch cannot see a CUDA GPU.")
    return torch.device(wanted)


if __name__ == "__main__":
    import json
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "devices": list_devices()}))
