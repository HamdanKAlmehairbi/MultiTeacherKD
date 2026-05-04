import os
import sys
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

# Make `src` importable when running as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import topk_accuracy
from src.models.student import build_student
from src.teachers.loader import load_teacher
from src.training.train_student import train_one_epoch
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device,
                                maybe_compile, set_seed)

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    perf = cfg.get("perf", {})
    if perf.get("cudnn_benchmark", False) or perf.get("tf32", False):
        enable_fast_training_flags()
    dtype = amp_dtype(perf.get("amp", "none")) if device.type == "cuda" else None
    output_dir = ensure_dir(cfg.output_dir)
    print(f"[run] output_dir={output_dir} device={device} amp={perf.get('amp','none')} compile={perf.get('compile', False)}")
    print(OmegaConf.to_yaml(cfg))

    train_loader, test_loader = instantiate(cfg.data)
    student = build_student(cfg.model.name, cfg.model.num_classes).to(device)
    teacher = load_teacher(cfg.teacher.name, cfg.teacher.pretrained, cfg.teacher.num_classes).to(device)
    if perf.get("compile", False):
        student = maybe_compile(student)
        teacher = maybe_compile(teacher, mode="reduce-overhead")

    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=cfg.optim.lr,
        momentum=cfg.optim.momentum,
        weight_decay=cfg.optim.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.optim.epochs, 1))

    logger = JsonlLogger(os.path.join(output_dir, "train.jsonl"))
    try:
        for epoch in range(cfg.optim.epochs):
            stats = train_one_epoch(
                student, teacher, train_loader, optimizer, scheduler,
                lambda_kd=cfg.distill.lambda_kd, tau=cfg.distill.tau_kd,
                device=device, logger=logger, epoch=epoch, amp_dtype=dtype,
            )
            print(f"[epoch {epoch}] {stats}")
    finally:
        logger.close()

    # Single-batch test eval (smoke verification only; full eval is Phase 06).
    student.eval()
    with torch.no_grad():
        x, y = next(iter(test_loader))
        x, y = x.to(device), y.to(device)
        logits = student(x)
        acc = topk_accuracy(logits, y, num_classes=cfg.model.num_classes, k=1)
    print(f"[eval] single-batch top1={acc:.4f}")

    ckpt_path = os.path.join(output_dir, "student.pt")
    torch.save({"student": student.state_dict(), "cfg": OmegaConf.to_container(cfg)}, ckpt_path)
    print(f"[run] saved {ckpt_path}")


if __name__ == "__main__":
    main()
