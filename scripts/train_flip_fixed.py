import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.cached_logits import CifarWithCachedLogits
from src.datasets.cifar100 import build_cifar100_loaders
from src.losses.smcg import SmcgGate
from src.models.student import build_student
from src.training.train_flip_fixed import flip_fixed_train
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device,
                                maybe_compile, set_seed)
from src.training.checkpoint import load_checkpoint

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


def _require(cfg, key):
    v = cfg.get(key)
    if not v:
        raise SystemExit(f"{key}=<path> required")
    return v


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="student_flip_fixed_config")
def main(cfg: DictConfig):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    perf = cfg.get("perf", {})
    if perf.get("cudnn_benchmark", False) or perf.get("tf32", False):
        enable_fast_training_flags()
    dtype = amp_dtype(perf.get("amp", "none")) if device.type == "cuda" else None
    output_dir = ensure_dir(cfg.output_dir)
    print(OmegaConf.to_yaml(cfg))

    cache_g = _require(cfg, "cache_g")
    cache_s = _require(cfg, "cache_s")

    train_plain, test_loader = build_cifar100_loaders(
        root=cfg.data.root, batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory,
        augmentation="light",
    )
    base_train = train_plain.dataset
    dataset = CifarWithCachedLogits(base_train, cache_g, cache_s)
    train_loader = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=True,
                              num_workers=cfg.data.num_workers,
                              pin_memory=cfg.data.pin_memory, drop_last=True,
                              persistent_workers=cfg.data.num_workers > 0)

    student = build_student(cfg.model.name, cfg.model.num_classes).to(device)
    if perf.get("compile", False):
        student = maybe_compile(student)
    gate = SmcgGate(init_alpha=cfg.base_alpha_s).to(device)

    optimizer = torch.optim.SGD(student.parameters(), lr=cfg.optim.lr,
                                momentum=cfg.optim.momentum,
                                weight_decay=cfg.optim.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.optim.epochs, 1))

    start_epoch = 0
    resume_state = None
    resume_from = cfg.get("resume_from", None)
    if resume_from:
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer,
                                 scheduler=scheduler, gate=gate)
        start_epoch = bundle.get("epoch", 0)
        resume_state = bundle.get("fixed_state")
        print(f"[resume] from {resume_from} at epoch {start_epoch}")

    ckpt_path_periodic = os.path.join(output_dir, "student.pt.ckpt")
    logger = JsonlLogger(os.path.join(output_dir, "train.jsonl"))
    try:
        flip_fixed_train(
            student=student, gate=gate, optimizer=optimizer, scheduler=scheduler,
            loader=train_loader,
            flip_epochs=list(cfg.flip_epochs),
            initial_mode=cfg.initial_mode,
            base_alpha_s=float(cfg.base_alpha_s),
            num_classes=cfg.model.num_classes,
            lambda_kd=cfg.distill.lambda_kd, tau_kd=cfg.distill.tau_kd,
            ema_beta=0.99, total_epochs=cfg.optim.epochs,
            device=device, logger=logger, amp_dtype=dtype,
            start_epoch=start_epoch, ckpt_path=ckpt_path_periodic,
            checkpoint_every_epochs=int(cfg.get("train", {}).get("checkpoint_every_epochs", 20)),
            extra_for_ckpt={"cfg": OmegaConf.to_container(cfg)},
            resume_state=resume_state,
        )
    finally:
        logger.close()

    student.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (student(x).argmax(-1) == y).sum().item()
            total += y.size(0)
    acc = correct / total
    print(f"[eval] full-test top1={acc:.4f}")

    torch.save({
        "student": student.state_dict(),
        "gate": gate.state_dict(),
        "cfg": OmegaConf.to_container(cfg),
        "test_top1": acc,
    }, os.path.join(output_dir, "student.pt"))


if __name__ == "__main__":
    main()
