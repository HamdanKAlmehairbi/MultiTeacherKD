import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.controller.probe_hook import ProbeBufferSet
from src.datasets.cached_logits import CifarWithCachedLogits
from src.datasets.cifar100 import build_cifar100_loaders
from src.evaluation.metrics import topk_accuracy
from src.losses.smcg import SmcgGate
from src.models.student import build_student
from src.training.train_smcg import smcg_train
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device,
                                maybe_compile, set_seed)

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


def _require(cfg, key):
    v = cfg.get(key)
    if not v:
        raise SystemExit(f"{key}=<path> required")
    return v


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="student_smcg_config")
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

    cache_g = _require(cfg, "cache_g")
    cache_s = _require(cfg, "cache_s")
    probe_g = _require(cfg, "probe_g")
    probe_s = _require(cfg, "probe_s")

    train_loader_plain, test_loader = build_cifar100_loaders(
        root=cfg.data.root, batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory,
        augmentation="light",
    )
    base_train = train_loader_plain.dataset
    dataset = CifarWithCachedLogits(base_train, cache_g, cache_s)
    train_loader = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=True,
                              num_workers=cfg.data.num_workers,
                              pin_memory=cfg.data.pin_memory, drop_last=True)

    probe_ds = base_train
    student = build_student(cfg.model.name, cfg.model.num_classes).to(device)
    if perf.get("compile", False):
        student = maybe_compile(student)
    gate = SmcgGate(init_alpha=float(cfg.distill.get("init_alpha", 0.2))).to(device)

    gate_lr = cfg.optim.lr * cfg.controller.gate_lr_scale
    optimizer = torch.optim.SGD(
        [{"params": student.parameters(), "lr": cfg.optim.lr},
         {"params": gate.parameters(), "lr": gate_lr}],
        momentum=cfg.optim.momentum, weight_decay=cfg.optim.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.optim.epochs, 1))
    probe_set = ProbeBufferSet(probe_g, probe_s, device=device)

    start_epoch = 0
    resume_state = None
    resume_from = cfg.get("resume_from", None)
    if resume_from:
        from src.training.checkpoint import load_checkpoint
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer, scheduler=scheduler, gate=gate)
        start_epoch = bundle.get("epoch", 0)
        resume_state = bundle.get("smcg_state")
        print(f"[resume] from {resume_from} at epoch {start_epoch}")

    ckpt_path_periodic = os.path.join(output_dir, "student.pt.ckpt")

    logger = JsonlLogger(os.path.join(output_dir, "train.jsonl"))
    try:
        smcg_train(
            student=student, gate=gate, optimizer=optimizer, scheduler=scheduler,
            loader=train_loader, probe_dataset=probe_ds, probe_set=probe_set,
            num_classes=cfg.model.num_classes,
            lambda_kd=cfg.distill.lambda_kd, tau_kd=cfg.distill.tau_kd,
            tau_ctrl=cfg.controller.tau_ctrl,
            check_interval_K=cfg.controller.check_interval_K,
            ema_beta=cfg.controller.ema_beta,
            total_epochs=cfg.optim.epochs, device=device, logger=logger,
            amp_dtype=dtype,
            start_epoch=start_epoch,
            ckpt_path=ckpt_path_periodic,
            checkpoint_every_epochs=int(cfg.get("train", {}).get("checkpoint_every_epochs", 20)),
            extra_for_ckpt={"cfg": OmegaConf.to_container(cfg)},
            resume_state=resume_state,
        )
    finally:
        logger.close()

    student.eval()
    with torch.no_grad():
        x, y = next(iter(test_loader))
        x, y = x.to(device), y.to(device)
        acc = topk_accuracy(student(x), y, num_classes=cfg.model.num_classes, k=1)
    print(f"[eval] single-batch top1={acc:.4f}")

    ckpt_path = os.path.join(output_dir, "student.pt")
    torch.save({
        "student": student.state_dict(),
        "gate": gate.state_dict(),
        "cfg": OmegaConf.to_container(cfg),
    }, ckpt_path)
    print(f"[run] saved {ckpt_path}")


if __name__ == "__main__":
    main()
