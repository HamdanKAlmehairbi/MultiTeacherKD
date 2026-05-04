import json
import os
import statistics
import sys
from pathlib import Path

import hydra
import timm
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.caching.probe_buffer import build_probe_buffer
from src.evaluation.calibration import linear_cka
from src.training.utils import ensure_dir, get_device, set_seed

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@torch.no_grad()
def _extract_features(model, dataset, indices, device, batch_size=256):
    sub = Subset(dataset, indices)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=0)
    feats = []
    for x, _ in loader:
        x = x.to(device)
        f = model.forward_features(x)
        if f.dim() == 4:
            f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        elif f.dim() == 3:
            f = f.mean(dim=1)
        feats.append(f.float().cpu())
    return torch.cat(feats, dim=0)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="teacher_config")
def main(cfg: DictConfig):
    teacher_ckpt = cfg.get("teacher_ckpt")
    n = int(cfg.get("n", 4096))
    seeds = list(cfg.get("probe_seeds", [1, 2, 3, 4, 5]))
    student_name = cfg.get("student_name", "mobilenetv3_small_075")
    if not teacher_ckpt:
        raise SystemExit("teacher_ckpt=<path> required")

    set_seed(cfg.seed)
    device = get_device(cfg.device)

    sd = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    inner_cfg = sd["cfg"]
    teacher = timm.create_model(inner_cfg["teacher"]["name"], pretrained=False,
                                num_classes=inner_cfg["teacher"]["num_classes"]).to(device)
    teacher.load_state_dict(sd["model"])
    teacher.eval()

    # Fresh-init student to measure CKA noise floor (representative pre-training student state).
    student = timm.create_model(student_name, pretrained=False,
                                num_classes=inner_cfg["teacher"]["num_classes"]).to(device)
    student.eval()

    train_loader, _ = instantiate(cfg.data, augmentation="light", sampler_weights=None)
    train_set = train_loader.dataset

    cka_values = []
    for s in seeds:
        idx = build_probe_buffer(train_set, seed=s, n=n,
                                 num_classes=inner_cfg["teacher"]["num_classes"])
        T_feat = _extract_features(teacher, train_set, idx, device)
        S_feat = _extract_features(student, train_set, idx, device)
        v = linear_cka(S_feat, T_feat)
        cka_values.append(v)
        print(f"[noise-floor] seed={s} cka={v:.6f}")

    mean = sum(cka_values) / len(cka_values)
    std = statistics.stdev(cka_values) if len(cka_values) > 1 else 0.0
    eps = 3 * std
    print(f"[noise-floor] mean={mean:.6f}  std={std:.6f}  epsilon_sat_recommended={eps:.6f}")

    out_dir = ensure_dir(cfg.output_dir)
    out_path = os.path.join(out_dir, "cka_noise_floor.json")
    with open(out_path, "w") as f:
        json.dump({
            "teacher_ckpt": str(teacher_ckpt),
            "student_name": student_name,
            "seeds": seeds,
            "cka_values": cka_values,
            "mean": mean,
            "std": std,
            "epsilon_sat_recommended": eps,
        }, f, indent=2)
    print(f"[noise-floor] saved {out_path}")


if __name__ == "__main__":
    main()
