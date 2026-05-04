"""Generate per-run figures from train.jsonl.

Writes <run_dir>/figs/{loss_curves.png, cka_dynamics.png, gate_alpha.png, lr_schedule.png}.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _series(rows, event, fields, group_by_epoch=True):
    out = defaultdict(list)
    for r in rows:
        if r.get("event") != event:
            continue
        if group_by_epoch:
            out["epoch"].append(r.get("epoch", 0))
        for f in fields:
            out[f].append(r.get(f, None))
    return out


def plot_loss_curves(rows, out_path):
    s = _series(rows, "step", ["loss_total", "loss_ce", "loss_kd_g", "loss_kd_s", "loss_kd"])
    if not s.get("epoch"):
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    if any(v is not None for v in s.get("loss_total", [])):
        ax.plot(s["loss_total"], label="total", alpha=0.7)
    if any(v is not None for v in s.get("loss_ce", [])):
        ax.plot(s["loss_ce"], label="CE", alpha=0.7)
    if any(v is not None for v in s.get("loss_kd_g", [])):
        ax.plot(s["loss_kd_g"], label="KD_g", alpha=0.7)
    if any(v is not None for v in s.get("loss_kd_s", [])):
        ax.plot(s["loss_kd_s"], label="KD_s", alpha=0.7)
    if any(v is not None for v in s.get("loss_kd", [])):
        ax.plot(s["loss_kd"], label="KD", alpha=0.7)
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend(); ax.set_title("Loss curves")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_cka(rows, out_path):
    checks = [r for r in rows if r.get("event") == "check"]
    if not checks:
        return
    cka_g = [r.get("cka_g") for r in checks]
    cka_s = [r.get("cka_s") for r in checks]
    transitions = [i for i, r in enumerate(checks) if r.get("transition")]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(cka_g, label="cka_g")
    ax.plot(cka_s, label="cka_s")
    for i in transitions:
        ax.axvline(i, color="red", alpha=0.3, linewidth=0.7)
    ax.set_xlabel("controller check"); ax.set_ylabel("CKA")
    ax.legend(); ax.set_title("CKA dynamics (red = transition)")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_alpha(rows, out_path):
    checks = [r for r in rows if "alpha_s" in r or "alpha_s_effective" in r]
    if not checks:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    base = [r.get("alpha_s_base", r.get("alpha_s")) for r in checks]
    eff = [r.get("alpha_s_effective", r.get("alpha_s")) for r in checks]
    ax.plot(base, label="alpha_s base", alpha=0.7)
    ax.plot(eff, label="alpha_s effective", alpha=0.9)
    ax.set_xlabel("check"); ax.set_ylabel("alpha_s"); ax.legend()
    ax.set_title("Gate alpha trace")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_lr(rows, out_path):
    s = _series(rows, "step", ["lr"])
    if not s.get("lr"):
        return
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(s["lr"])
    ax.set_xlabel("step"); ax.set_ylabel("lr"); ax.set_title("LR schedule")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="Run output directory containing train.jsonl")
    args = ap.parse_args()
    rd = Path(args.run_dir)
    rows = load_jsonl(rd / "train.jsonl")
    figs = rd / "figs"
    figs.mkdir(exist_ok=True)
    plot_loss_curves(rows, figs / "loss_curves.png")
    plot_cka(rows, figs / "cka_dynamics.png")
    plot_alpha(rows, figs / "gate_alpha.png")
    plot_lr(rows, figs / "lr_schedule.png")
    print(f"[charts] wrote into {figs}")


if __name__ == "__main__":
    main()
