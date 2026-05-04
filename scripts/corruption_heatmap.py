"""Per-corruption heatmap across methods.

For each method, average per-corruption mean accuracy across all available seeds.
Reads from <run_dir>/ood_eval.json (new format) and outputs/ood_eval/<basename>/eval.json (legacy).

Writes:
  outputs/_report/corruption_heatmap.png  — methods × corruption types
  outputs/_report/corruption_table.csv    — same data as CSV
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT_ROOT / "outputs"
REPORT = OUTPUTS / "_report"


def load_per_corruption(run_dir):
    """Return {corruption: mean_acc} or None."""
    new = run_dir / "ood_eval.json"
    if new.exists():
        with open(new) as f:
            d = json.load(f)
        if d.get("per_corruption"):
            return {k: v["mean"] for k, v in d["per_corruption"].items()}
    legacy = OUTPUTS / "ood_eval" / run_dir.name / "eval.json"
    if legacy.exists():
        with open(legacy) as f:
            d = json.load(f)
        if d.get("per_corruption"):
            return {k: v["mean"] for k, v in d["per_corruption"].items()}
    return None


import torch
def find_240ep_seed42(method_dir):
    for ckpt in (PROJECT_ROOT / method_dir).rglob("student.pt"):
        try:
            d = torch.load(ckpt, map_location="cpu", weights_only=False)
            cfg = d.get("cfg", {})
            if isinstance(cfg, dict):
                if cfg.get("optim", {}).get("epochs") == 240 and cfg.get("seed") == 42:
                    return ckpt.parent
        except Exception: pass
    return None


run_sources = []
for method_label, method_dir in [
    ("flip", "outputs/_sprint/flip"),
    ("smcg", "outputs/_sprint/smcg"),
    ("bcd", "outputs/_sprint/bcd"),
    ("tuned_smcg", "outputs/_sprint/tuned_smcg"),
    ("flip_fixed", "outputs/_sprint/flip_fixed"),
]:
    p = PROJECT_ROOT / method_dir
    if p.exists():
        for sub in sorted(p.iterdir()):
            if sub.is_dir() and sub.name.startswith("s"):
                run_sources.append((method_label, sub))

for method_label, method_dir in [
    ("flip", "outputs/flip"),
    ("smcg", "outputs/smcg"),
    ("bcd", "outputs/bcd"),
    ("vanilla", "outputs/cached_kd"),
    ("static", "outputs/static_avg"),
]:
    rd = find_240ep_seed42(method_dir)
    if rd:
        run_sources.append((method_label, rd))

# Aggregate per_corruption per method
per_method_corruption = defaultdict(lambda: defaultdict(list))
for method, run_dir in run_sources:
    pc = load_per_corruption(run_dir)
    if pc is None:
        print(f"[warn] no per_corruption data for {method} at {run_dir}")
        continue
    for corruption, acc in pc.items():
        per_method_corruption[method][corruption].append(acc)

# Method order and corruption order
method_order = ["vanilla", "static", "bcd", "smcg", "flip", "tuned_smcg", "flip_fixed"]
method_order = [m for m in method_order if m in per_method_corruption]

corruption_categories = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "gaussian_blur"],
    "weather": ["snow", "frost", "fog", "brightness", "spatter"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression", "saturate"],
}
corruption_order = sum(corruption_categories.values(), [])

# Build matrix (methods × corruptions) of mean acc across seeds
matrix = np.full((len(method_order), len(corruption_order)), np.nan)
for i, method in enumerate(method_order):
    for j, corruption in enumerate(corruption_order):
        vals = per_method_corruption[method].get(corruption)
        if vals:
            matrix[i, j] = float(np.mean(vals)) * 100

# Write CSV
with open(REPORT / "corruption_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method"] + corruption_order)
    for i, method in enumerate(method_order):
        w.writerow([method] + [f"{matrix[i, j]:.2f}" if not np.isnan(matrix[i, j]) else "" for j in range(len(corruption_order))])

# Plot heatmap
fig, ax = plt.subplots(figsize=(15, 0.85 * len(method_order) + 2.0))
vmin = np.nanmin(matrix); vmax = np.nanmax(matrix)
im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)

# Make room above the heatmap for the category bracket bar
ax.set_xticks(range(len(corruption_order)))
ax.set_xticklabels(corruption_order, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(method_order)))
ax.set_yticklabels(method_order, fontsize=10)

# Annotate cells with values
for i in range(len(method_order)):
    for j in range(len(corruption_order)):
        v = matrix[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=7, color="white" if v < (vmin + vmax) / 2 else "black")

# Category separators (thicker, white) — visually divide the four groups
cat_boundaries = []
running = 0
for cat, items in corruption_categories.items():
    running += len([c for c in items if c in corruption_order])
    cat_boundaries.append(running - 0.5)
for b in cat_boundaries[:-1]:
    ax.axvline(b, color="white", linewidth=3)

# Category bracket bar above the heatmap.
# Use distinct colored horizontal bars + labels well above the heatmap so
# category names cannot run into each other.
cat_palette = {
    "noise":   "#4477AA",   # blue
    "blur":    "#EE7733",   # orange
    "weather": "#228833",   # green
    "digital": "#AA3377",   # plum
}
n_methods = len(method_order)
bar_y_top = -0.55
bar_y_bot = -0.85
running = 0
for cat, items in corruption_categories.items():
    n = len([c for c in items if c in corruption_order])
    if n == 0:
        continue
    x_left = running - 0.4
    x_right = running + n - 1 + 0.4
    # filled colored bracket bar
    ax.fill_between([x_left, x_right], bar_y_top, bar_y_bot,
                    color=cat_palette.get(cat, "gray"),
                    edgecolor="white", linewidth=1.5,
                    clip_on=False)
    # category label centered on the bar (white text on colored bar)
    ax.text((x_left + x_right) / 2, (bar_y_top + bar_y_bot) / 2,
            cat.upper(), ha="center", va="center",
            fontsize=11, fontweight="bold", color="white",
            clip_on=False)
    running += n

# Extend y-axis to make room for the category bar
ax.set_ylim(n_methods - 0.5, -1.1)

ax.set_title("Per-corruption accuracy (%) — averaged over available seeds per method",
             pad=18)
fig.colorbar(im, ax=ax, label="Accuracy (%)", pad=0.02)
fig.tight_layout()
fig.savefig(REPORT / "corruption_heatmap.png", dpi=150, bbox_inches="tight")
print(f"[wrote] {REPORT / 'corruption_heatmap.png'}")
print(f"[wrote] {REPORT / 'corruption_table.csv'}")

# Also identify which corruption types differ most across methods
print("\n=== Highest-variance corruptions (rank methods most differently) ===")
variances = []
for j, corruption in enumerate(corruption_order):
    col = matrix[:, j]
    col = col[~np.isnan(col)]
    if len(col) >= 3:
        variances.append((corruption, float(col.std(ddof=1))))
variances.sort(key=lambda x: -x[1])
for corruption, v in variances[:5]:
    print(f"  {corruption}: std = {v:.2f} pts across methods")
