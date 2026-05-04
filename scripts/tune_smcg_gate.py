"""Offline SMCG gate tuning.

Holds out 5000 CIFAR-100 train images as a calibration split. For a small grid
of candidate `init_alpha` values, runs a short SMCG-equivalent training on
the rest of the train set, evaluates calibration-set top-1, and writes the best
gate to outputs/_smcg_tune/gate_init.pt.
"""
import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.datasets.cached_logits import CifarWithCachedLogits
from src.datasets.cifar100 import build_cifar100_loaders
from src.losses.smcg import SmcgGate, smcg_loss
from src.models.student import build_student
from src.training.utils import (JsonlLogger, ensure_dir,
                                enable_fast_training_flags, get_device, set_seed)


def short_smcg_train(student, gate, loader, optimizer, alpha_s_init, *,
                     lambda_kd, tau_kd, device, epochs):
    student.train()
    for _ in range(epochs):
        for x, y, lg, ls in loader:
            x = x.to(device); y = y.to(device); lg = lg.to(device); ls = ls.to(device)
            z = student(x)
            total, *_ = smcg_loss(z, lg, ls, y, torch.tensor(alpha_s_init, device=device),
                                   lambda_kd=lambda_kd, tau_kd=tau_kd)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
    return student


def evaluate(student, loader, device):
    student.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (student(x).argmax(-1) == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-g", default="cache/Tg/logits.pt")
    ap.add_argument("--cache-s", default="cache/V2/logits.pt")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-dir", default="outputs/_smcg_tune")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--alphas", default="0.10,0.20,0.30,0.40,0.50")
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    device = get_device("cuda")
    set_seed(0)
    enable_fast_training_flags()

    train_loader_plain, _ = build_cifar100_loaders(
        root=args.data_root, batch_size=128, num_workers=2, pin_memory=True,
        augmentation="light",
    )
    base_train = train_loader_plain.dataset
    full = CifarWithCachedLogits(base_train, args.cache_g, args.cache_s)
    n = len(full)
    rng = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=rng).tolist()
    cal_idx, train_idx = perm[:5000], perm[5000:]
    cal_ds = Subset(full, cal_idx)
    train_ds = Subset(full, train_idx)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
    cal_eval = DataLoader(
        Subset(base_train, cal_idx), batch_size=256, shuffle=False, num_workers=2)

    best = (None, -1.0)
    log = JsonlLogger(os.path.join(out, "tune.jsonl"))
    for alpha in [float(s) for s in args.alphas.split(",")]:
        student = build_student("mobilenetv3_small_075", 100).to(device)
        gate = SmcgGate(init_alpha=alpha).to(device)
        opt = torch.optim.SGD(student.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
        short_smcg_train(student, gate, train_loader, opt, alpha,
                         lambda_kd=1.0, tau_kd=4.0, device=device, epochs=args.epochs)
        acc = evaluate(student, cal_eval, device)
        log.log(alpha=alpha, cal_top1=acc)
        print(f"[tune] alpha={alpha} cal_top1={acc:.4f}")
        if acc > best[1]:
            best = (alpha, acc)
    log.close()

    best_alpha = best[0]
    final_gate = SmcgGate(init_alpha=best_alpha)
    torch.save({"gate": final_gate.state_dict(), "init_alpha": best_alpha},
               os.path.join(out, "gate_init.pt"))
    print(f"[tune] BEST alpha={best_alpha} cal_top1={best[1]:.4f} -> {out}/gate_init.pt")


if __name__ == "__main__":
    main()
