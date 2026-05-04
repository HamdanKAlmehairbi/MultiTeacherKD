import os
import sys
from pathlib import Path

import hydra
import timm
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.train_teacher import evaluate, train_teacher_one_epoch
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device,
                                maybe_compile, set_seed)

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


def _build_loaders(cfg):
    sampler_weights = None
    if cfg.teacher.mining.get("enabled", False) and cfg.teacher.mining.get("rank_path"):
        # Real V1 path: load per-sample hardness ranking and oversample top fraction.
        # In smoke mode this branch is skipped (rank_path is null).
        import json
        with open(cfg.teacher.mining.rank_path) as f:
            rank = json.load(f)  # {idx: hardness_score}
        n = 50000
        weights = [1.0] * n
        scores = sorted(rank.items(), key=lambda kv: -kv[1])
        cutoff = int(cfg.teacher.mining.top_fraction * n)
        for i, _ in scores[:cutoff]:
            weights[int(i)] = float(cfg.teacher.mining.oversample_factor)
        sampler_weights = weights
    return instantiate(cfg.data, augmentation=cfg.teacher.augmentation,
                       sampler_weights=sampler_weights)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="teacher_config")
def main(cfg: DictConfig):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    perf = cfg.get("perf", {})
    if perf.get("cudnn_benchmark", False) or perf.get("tf32", False):
        enable_fast_training_flags()
    dtype = amp_dtype(perf.get("amp", "none")) if device.type == "cuda" else None
    output_dir = ensure_dir(cfg.output_dir)
    print(f"[run] output_dir={output_dir} device={device} role={cfg.teacher.role} "
          f"amp={perf.get('amp','none')} compile={perf.get('compile', False)}")
    print(OmegaConf.to_yaml(cfg))

    train_loader, test_loader = _build_loaders(cfg)
    model = timm.create_model(cfg.teacher.name, pretrained=cfg.teacher.pretrained,
                              num_classes=cfg.teacher.num_classes).to(device)
    if cfg.teacher.init_from:
        sd = torch.load(cfg.teacher.init_from, map_location=device, weights_only=False)
        model.load_state_dict(sd["model"] if "model" in sd else sd, strict=False)
        print(f"[init] loaded weights from {cfg.teacher.init_from}")
    if perf.get("compile", False):
        model = maybe_compile(model)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.teacher_train.lr,
        momentum=cfg.teacher_train.momentum,
        weight_decay=cfg.teacher_train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.teacher_train.epochs, 1)
    )

    logger = JsonlLogger(os.path.join(output_dir, "train.jsonl"))
    try:
        for epoch in range(cfg.teacher_train.epochs):
            stats = train_teacher_one_epoch(
                model, train_loader, optimizer, scheduler, device, logger,
                epoch=epoch, label_smoothing=cfg.teacher_train.label_smoothing,
                amp_dtype=dtype,
            )
            print(f"[epoch {epoch}] {stats}")
    finally:
        logger.close()

    acc = evaluate(model, test_loader, device, amp_dtype=dtype)
    print(f"[eval] full-test top1={acc:.4f}")

    ckpt_path = os.path.join(output_dir, "teacher.pt")
    torch.save({"model": model.state_dict(), "cfg": OmegaConf.to_container(cfg),
                "test_top1": acc}, ckpt_path)
    print(f"[run] saved {ckpt_path}")


if __name__ == "__main__":
    main()
