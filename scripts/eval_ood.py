"""Evaluate a student checkpoint on CIFAR-100 clean + CIFAR-100-C (19 corruptions × 5 severities).

Usage:
  python scripts/eval_ood.py +student_ckpt=<path> +c100c_root=<dir>

Writes `outputs/ood_eval/<student_dir>/eval.json` with clean top-1 and mean corruption accuracy.
"""
import json
import os
import sys
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.cifar100c import CORRUPTIONS, build_cifar100c_loader
from src.models.student import build_student
from src.training.utils import (amp_dtype, ensure_dir, enable_fast_training_flags,
                                 get_device, set_seed)

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@torch.no_grad()
def _eval(model, loader, device, dtype):
    model.eval()
    correct, total = 0, 0
    use_amp = dtype is not None and device.type == "cuda"
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=dtype):
                pred = model(x).argmax(-1)
        else:
            pred = model(x).argmax(-1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    student_ckpt = cfg.get("student_ckpt")
    c100c_root = cfg.get("c100c_root", "data/CIFAR-100-C")
    if not student_ckpt:
        raise SystemExit("student_ckpt=<path> required")

    set_seed(cfg.seed)
    perf = cfg.get("perf", {})
    if perf.get("cudnn_benchmark", False):
        enable_fast_training_flags()
    device = get_device(cfg.device)
    dtype = amp_dtype(perf.get("amp", "none")) if device.type == "cuda" else None

    sd = torch.load(student_ckpt, map_location=device, weights_only=False)
    inner_cfg = sd["cfg"]
    model = build_student(inner_cfg["model"]["name"], inner_cfg["model"]["num_classes"]).to(device)
    state = sd.get("student", sd.get("model"))
    model.load_state_dict(state)
    model.eval()

    # Clean
    _, test_loader = instantiate(cfg.data, augmentation="light", sampler_weights=None)
    clean_acc = _eval(model, test_loader, device, dtype)
    print(f"[eval] clean top1={clean_acc:.4f}")

    # OOD
    per_corruption = {}
    grand_correct, grand_total = 0.0, 0
    for c in CORRUPTIONS:
        sev_accs = []
        for sev in (1, 2, 3, 4, 5):
            try:
                loader = build_cifar100c_loader(c100c_root, c, sev,
                                                batch_size=256, num_workers=0)
            except FileNotFoundError as e:
                print(f"[warn] {e}")
                per_corruption = {}
                grand_total = 0
                break
            acc = _eval(model, loader, device, dtype)
            sev_accs.append(acc)
            grand_correct += acc * 10000
            grand_total += 10000
        if sev_accs:
            per_corruption[c] = {"mean": sum(sev_accs) / len(sev_accs),
                                 "by_severity": sev_accs}
            print(f"[eval] {c:20s} mean={per_corruption[c]['mean']:.4f}")
        else:
            break

    report = {
        "student_ckpt": str(student_ckpt),
        "clean_top1": clean_acc,
        "per_corruption": per_corruption,
        "mean_corruption_acc": (grand_correct / grand_total) if grand_total else None,
    }
    out_dir = ensure_dir(f"outputs/ood_eval/{Path(student_ckpt).parent.name}")
    with open(os.path.join(out_dir, "eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    # Also write a copy alongside the student.pt with the canonical key name `mCA`
    # so cross-run aggregation tools (scripts/compare_runs.py) can pick it up.
    run_dir = Path(student_ckpt).parent
    side_report = {
        "student_ckpt": str(student_ckpt),
        "clean_top1": clean_acc,
        "mCA": report["mean_corruption_acc"],
        "per_corruption": per_corruption,
    }
    with open(run_dir / "ood_eval.json", "w") as f:
        json.dump(side_report, f, indent=2)
    print(f"[eval] clean={clean_acc:.4f}  mCA={report['mean_corruption_acc']}  saved {out_dir}/eval.json + {run_dir}/ood_eval.json")


if __name__ == "__main__":
    main()
