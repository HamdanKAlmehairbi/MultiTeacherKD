import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_str):
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def enable_fast_training_flags():
    """cudnn.benchmark on + TF32 matmul on for speed on Ada Lovelace GPUs.

    Trade reproducibility for throughput. Fine for training runs; do not enable
    if you need bit-for-bit determinism across runs.
    """
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def amp_dtype(name):
    """Map perf flag name to dtype. Default 'bf16' on Ada; 'none' to disable AMP."""
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[name]


def maybe_compile(model, mode="default"):
    """Wrap in torch.compile if available (PyTorch 2.x + Triton). No-op on Windows."""
    if not hasattr(torch, "compile"):
        return model
    # Triton ships on Linux; on Windows, torch.compile will fail at first forward.
    import sys
    if sys.platform.startswith("win"):
        print("[compile] skipped on Windows (Triton not supported)")
        return model
    try:
        return torch.compile(model, mode=mode)
    except Exception as e:
        print(f"[compile] skipped ({e})")
        return model


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


class JsonlLogger:
    def __init__(self, path):
        ensure_dir(os.path.dirname(path))
        self.f = open(path, "a", buffering=1)

    def log(self, **fields):
        self.f.write(json.dumps(fields) + "\n")

    def close(self):
        self.f.close()
