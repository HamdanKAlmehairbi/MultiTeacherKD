import json
import os
import sys
from pathlib import Path

import hydra
import timm
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.calibration import compute_ece, compute_nll, fit_temperature
from src.training.utils import ensure_dir, get_device, set_seed

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="teacher_config")
def main(cfg: DictConfig):
    teacher_ckpt = cfg.get("teacher_ckpt")
    if not teacher_ckpt:
        raise SystemExit("teacher_ckpt=<path> required")

    set_seed(cfg.seed)
    device = get_device(cfg.device)

    sd = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    inner_cfg = sd["cfg"]
    model = timm.create_model(inner_cfg["teacher"]["name"], pretrained=False,
                              num_classes=inner_cfg["teacher"]["num_classes"]).to(device)
    model.load_state_dict(sd["model"])
    model.eval()

    _, test_loader = instantiate(cfg.data, augmentation="light", sampler_weights=None)
    all_logits, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            all_logits.append(model(x))
            all_labels.append(y)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    pre_nll = compute_nll(logits, labels)
    pre_ece = compute_ece(logits, labels)
    tau = fit_temperature(logits.detach(), labels)
    post_nll = compute_nll(logits / tau, labels)
    post_ece = compute_ece(logits / tau, labels)

    report = {
        "teacher_ckpt": str(teacher_ckpt),
        "tau_eval": tau,
        "pre_nll": pre_nll,
        "post_nll": post_nll,
        "pre_ece": pre_ece,
        "post_ece": post_ece,
    }
    out_dir = ensure_dir(cfg.output_dir)
    with open(os.path.join(out_dir, "calibration.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"[calib] tau_eval={tau:.4f}  NLL: {pre_nll:.4f} -> {post_nll:.4f}  ECE: {pre_ece:.4f} -> {post_ece:.4f}")
    print(f"[calib] saved {os.path.join(out_dir, 'calibration.json')}")


if __name__ == "__main__":
    main()
