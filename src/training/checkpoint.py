"""Atomic checkpoint save/load for training resumption.

Schema:
    {
        "model": state_dict,
        "optimizer": state_dict (optional),
        "scheduler": state_dict (optional),
        "epoch": int,
        "step": int,
        "rng_torch": tensor,
        "rng_numpy": dict,
        "rng_python": tuple,
        "controller_state": dict (optional),
        "gate": state_dict (optional),
        ... extra kwargs
    }
"""
import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, *, model, optimizer=None, scheduler=None, gate=None, **extras):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = dict(extras)
    bundle["model"] = model.state_dict()
    if optimizer is not None:
        bundle["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        bundle["scheduler"] = scheduler.state_dict()
    if gate is not None:
        bundle["gate"] = gate.state_dict()
    bundle["rng_torch"] = torch.get_rng_state()
    if torch.cuda.is_available():
        bundle["rng_torch_cuda"] = torch.cuda.get_rng_state_all()
    bundle["rng_numpy"] = np.random.get_state()
    bundle["rng_python"] = random.getstate()

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path, *, model=None, optimizer=None, scheduler=None, gate=None, map_location="cpu"):
    bundle = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None and "model" in bundle:
        model.load_state_dict(bundle["model"])
    if optimizer is not None and "optimizer" in bundle:
        optimizer.load_state_dict(bundle["optimizer"])
    if scheduler is not None and "scheduler" in bundle:
        scheduler.load_state_dict(bundle["scheduler"])
    if gate is not None and "gate" in bundle:
        gate.load_state_dict(bundle["gate"])
    if "rng_torch" in bundle:
        torch.set_rng_state(bundle["rng_torch"].cpu())
    if "rng_torch_cuda" in bundle and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in bundle["rng_torch_cuda"]])
    if "rng_numpy" in bundle:
        np.random.set_state(bundle["rng_numpy"])
    if "rng_python" in bundle:
        random.setstate(bundle["rng_python"])
    return bundle
