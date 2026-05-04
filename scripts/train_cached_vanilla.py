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
from src.evaluation.metrics import topk_accuracy
from src.models.student import build_student
from src.training.train_cached_kd import vanilla_kd_cached_train_one_epoch
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device,
                                maybe_compile, set_seed)

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="student_cached_kd_config")
def main(cfg: DictConfig):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    perf = cfg.get("perf", {})
    if perf.get("cudnn_benchmark", False) or perf.get("tf32", False):
        enable_fast_training_flags()
    dtype = amp_dtype(perf.get("amp", "none")) if device.type == "cuda" else None
    output_dir = ensure_dir(cfg.output_dir)
    ckpt_path_periodic = os.path.join(output_dir, "student.pt.ckpt")
    print(f"[run] output_dir={output_dir} device={device} which={cfg.distill.which_teacher} amp={perf.get('amp','none')}")
    print(OmegaConf.to_yaml(cfg))

    cache_g = cfg.get("cache_g")
    cache_s = cfg.get("cache_s")
    if not cache_g or not cache_s:
        raise SystemExit("cache_g=<path> cache_s=<path> required")

    train_plain, test_loader = build_cifar100_loaders(
        root=cfg.data.root, batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory,
        augmentation="light",
    )
    dataset = CifarWithCachedLogits(train_plain.dataset, cache_g, cache_s)
    train_loader = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=True,
                              num_workers=cfg.data.num_workers,
                              pin_memory=cfg.data.pin_memory, drop_last=True,
                              persistent_workers=cfg.data.num_workers > 0)

    student = build_student(cfg.model.name, cfg.model.num_classes).to(device)
    if perf.get("compile", False):
        student = maybe_compile(student)
    optimizer = torch.optim.SGD(student.parameters(), lr=cfg.optim.lr,
                                momentum=cfg.optim.momentum,
                                weight_decay=cfg.optim.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.optim.epochs, 1))

    start_epoch = 0
    resume_from = cfg.get("resume_from", None)
    if resume_from:
        from src.training.checkpoint import load_checkpoint
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer, scheduler=scheduler)
        start_epoch = bundle.get("epoch", 0)
        print(f"[resume] from {resume_from} at epoch {start_epoch}")

    logger = JsonlLogger(os.path.join(output_dir, "train.jsonl"))
    try:
        for epoch in range(start_epoch, cfg.optim.epochs):
            stats = vanilla_kd_cached_train_one_epoch(
                student, train_loader, optimizer, scheduler,
                lambda_kd=cfg.distill.lambda_kd, tau_kd=cfg.distill.tau_kd,
                device=device, logger=logger, epoch=epoch,
                which_teacher=cfg.distill.which_teacher, amp_dtype=dtype,
            )
            print(f"[epoch {epoch}] {stats}")
            if (epoch + 1) % int(cfg.get("train", {}).get("checkpoint_every_epochs", 20)) == 0:
                from src.training.checkpoint import save_checkpoint
                save_checkpoint(
                    ckpt_path_periodic,
                    model=student, optimizer=optimizer, scheduler=scheduler,
                    epoch=epoch + 1,
                    cfg=OmegaConf.to_container(cfg),
                )
                print(f"[ckpt] saved at epoch {epoch+1}")
    finally:
        logger.close()

    from src.training.checkpoint import save_checkpoint as _save_periodic
    _save_periodic(
        ckpt_path_periodic,
        model=student, optimizer=optimizer, scheduler=scheduler,
        epoch=cfg.optim.epochs,
        cfg=OmegaConf.to_container(cfg),
    )

    student.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (student(x).argmax(-1) == y).sum().item()
            total += y.size(0)
    acc = correct / total
    print(f"[eval] full-test top1={acc:.4f}")

    ckpt_path = os.path.join(output_dir, "student.pt")
    torch.save({"student": student.state_dict(),
                "cfg": OmegaConf.to_container(cfg),
                "test_top1": acc}, ckpt_path)
    print(f"[run] saved {ckpt_path}")


if __name__ == "__main__":
    main()
