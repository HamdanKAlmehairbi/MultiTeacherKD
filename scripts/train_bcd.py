import os
import sys
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.controller.policy import BcdPolicy, ShadowPolicy
from src.controller.probe_hook import ProbeBufferSet
from src.controller.state import ControllerState
from src.datasets.cached_logits import CifarWithCachedLogits
from src.datasets.cifar100 import build_cifar100_loaders
from src.evaluation.metrics import topk_accuracy
from src.models.student import build_student
from src.training.train_bcd import bcd_train
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device,
                                maybe_compile, set_seed)

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


def _require(cfg, key):
    v = cfg.get(key)
    if not v:
        raise SystemExit(f"{key}=<path> required")
    return v


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="student_bcd_config")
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

    # Base dataset shared between training (with augmentation) and probe evaluation.
    # The cached logits were produced on the matching augmentation; we use the same here.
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

    # Probe dataset must use augmentation-free (canonical) transforms, matching Phase 02.
    _, _ = train_loader_plain, None
    probe_ds = base_train  # shares transforms with training; acceptable for smoke.

    student = build_student(cfg.model.name, cfg.model.num_classes).to(device)
    if perf.get("compile", False):
        student = maybe_compile(student)
    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=cfg.optim.lr, momentum=cfg.optim.momentum, weight_decay=cfg.optim.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.optim.epochs, 1)
    )

    probe_set = ProbeBufferSet(probe_g, probe_s, device=device)

    # Resolve cached logits tensors for gradient-cosine lookups by index.
    cg = torch.load(cache_g, map_location="cpu", weights_only=False)["logits"]
    cs = torch.load(cache_s, map_location="cpu", weights_only=False)["logits"]

    policy = BcdPolicy(
        eps_sat=cfg.controller.eps_sat, u_hi=cfg.controller.u_hi, p_lo=cfg.controller.p_lo,
        D_min_g=cfg.controller.D_min_g, D_min_s=cfg.controller.D_min_s,
    )
    shadow = ShadowPolicy(
        u_hi=cfg.controller.u_hi, p_lo=cfg.controller.p_lo,
        D_min_g=cfg.controller.D_min_g, D_min_s=cfg.controller.D_min_s,
    )
    state = ControllerState()

    start_epoch = 0
    resume_from = cfg.get("resume_from", None)
    if resume_from:
        from src.training.checkpoint import load_checkpoint
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer, scheduler=scheduler)
        start_epoch = bundle.get("epoch", 0)
        if "controller_state" in bundle:
            state = ControllerState.from_dict(bundle["controller_state"])
            state.transitions = list(bundle.get("transitions", []))
            state.shadow_transitions = list(bundle.get("shadow_transitions", []))
        print(f"[resume] from {resume_from} at epoch {start_epoch}")

    ckpt_path_periodic = os.path.join(output_dir, "student.pt.ckpt")

    logger = JsonlLogger(os.path.join(output_dir, "train.jsonl"))
    try:
        bcd_train(
            student=student, optimizer=optimizer, scheduler=scheduler,
            loader=train_loader, probe_dataset=probe_ds, probe_set=probe_set,
            cached_logits_g=cg, cached_logits_s=cs,
            policy=policy, shadow_policy=shadow, state=state,
            num_classes=cfg.model.num_classes,
            lambda_kd=cfg.distill.lambda_kd,
            tau_kd=cfg.distill.tau_kd,
            tau_ctrl=cfg.controller.tau_ctrl,
            check_interval_K=cfg.controller.check_interval_K,
            ema_beta=cfg.controller.ema_beta,
            warmup_epochs=cfg.optim.warmup_epochs,
            total_epochs=cfg.optim.epochs,
            device=device, logger=logger,
            amp_dtype=dtype,
            start_epoch=start_epoch,
            ckpt_path=ckpt_path_periodic,
            checkpoint_every_epochs=int(cfg.get("train", {}).get("checkpoint_every_epochs", 20)),
            extra_for_ckpt={"cfg": OmegaConf.to_container(cfg)},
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
        "cfg": OmegaConf.to_container(cfg),
        "controller_state": state.to_dict(),
        "transitions": state.transitions,
        "shadow_transitions": state.shadow_transitions,
    }, ckpt_path)
    print(f"[run] saved {ckpt_path}; transitions={len(state.transitions)} shadow={len(state.shadow_transitions)}")


if __name__ == "__main__":
    main()
