"""Rank CIFAR-100 training samples by hardness using a trained T_g.

Hardness score = normalized entropy + (1 - margin_on_true_class).

Output: JSON mapping str(sample_idx) -> hardness_float. Used by V1 specialist
training (`teacher.mining.rank_path`) to oversample the top fraction.
"""
import json
import math
import os
import sys
from pathlib import Path

import hydra
import timm
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.utils import (amp_dtype, ensure_dir, enable_fast_training_flags,
                                 get_device, set_seed)

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="teacher_config")
def main(cfg: DictConfig):
    teacher_ckpt = cfg.get("teacher_ckpt")
    out_path = cfg.get("out_path", "cache/Tg_hard_rank.json")
    if not teacher_ckpt:
        raise SystemExit("teacher_ckpt=<path> required")

    set_seed(cfg.seed)
    perf = cfg.get("perf", {})
    if perf.get("cudnn_benchmark", False) or perf.get("tf32", False):
        enable_fast_training_flags()
    device = get_device(cfg.device)
    dtype = amp_dtype(perf.get("amp", "none")) if device.type == "cuda" else None

    sd = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    inner_cfg = sd["cfg"]
    num_classes = inner_cfg["teacher"]["num_classes"]
    model = timm.create_model(inner_cfg["teacher"]["name"], pretrained=False,
                              num_classes=num_classes).to(device)
    model.load_state_dict(sd["model"])
    model.eval()

    # Canonical (light) augmentation for ranking — matches probe/cache protocol.
    train_loader, _ = instantiate(cfg.data, augmentation="light", sampler_weights=None)
    train_set = train_loader.dataset
    loader = DataLoader(train_set, batch_size=cfg.data.batch_size, shuffle=False,
                        num_workers=0, pin_memory=True)

    log_C = math.log(num_classes)
    rank = {}
    global_idx = 0
    use_amp = dtype is not None and device.type == "cuda"
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(x).float()
            else:
                logits = model(x)
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1) / log_C  # normalized [0,1]
            p_true = probs.gather(1, y.unsqueeze(1)).squeeze(1)
            p_top_other = probs.clone()
            p_top_other.scatter_(1, y.unsqueeze(1), 0.0)
            p_runner_up = p_top_other.max(dim=-1).values
            margin = (p_true - p_runner_up).clamp_min(0.0)  # [0,1], 1 = confident correct
            hardness = (ent + (1.0 - margin)).cpu()  # [0, 2]
            for j in range(x.size(0)):
                rank[str(global_idx + j)] = float(hardness[j].item())
            global_idx += x.size(0)

    ensure_dir(os.path.dirname(out_path) or ".")
    with open(out_path, "w") as f:
        json.dump(rank, f)
    vals = list(rank.values())
    vals.sort()
    n = len(vals)
    print(f"[rank] {n} samples; hardness min={vals[0]:.4f} median={vals[n//2]:.4f} "
          f"p90={vals[int(n*0.9)]:.4f} max={vals[-1]:.4f}")
    print(f"[rank] saved {out_path}")


if __name__ == "__main__":
    main()
