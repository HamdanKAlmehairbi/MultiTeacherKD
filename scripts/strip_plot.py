"""Strip plot: per-seed mCA values overlaid on a bar chart with mean ± 95% CI.

Highlights the seed-42 dot for each method in red so the Flip seed-42 outlier
is visually obvious as the single point well above the seed 0-3 cluster.

Reads outputs/_report/final_metrics.csv.
Writes outputs/_report/strip_methods.png.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT = PROJECT_ROOT / "outputs" / "_report"


def mean_ci(xs, alpha=0.05):
    xs = np.asarray([x for x in xs if x is not None and not math.isnan(x)], dtype=float)
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    m = float(xs.mean())
    if n < 2:
        return m, m, m, n
    se = float(xs.std(ddof=1) / math.sqrt(n))
    t = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return m, m - t * se, m + t * se, n


by_method_clean = defaultdict(list)
by_method_mca = defaultdict(list)
by_method_seed42 = defaultdict(dict)

with open(REPORT / "final_metrics.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        m = row["method"]
        label = row["label"]
        try:
            clean = float(row["clean_top1"]) if row["clean_top1"] else None
        except ValueError:
            clean = None
        try:
            mca = float(row["mca"]) if row["mca"] else None
        except ValueError:
            mca = None
        if clean is not None:
            by_method_clean[m].append((label, clean))
        if mca is not None:
            by_method_mca[m].append((label, mca))


order = ["vanilla", "static", "bcd", "smcg", "flip", "tuned_smcg", "flip_fixed"]
order = [m for m in order if m in by_method_mca]

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 13,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

fig, axs = plt.subplots(1, 2, figsize=(14, 6))

# Per-axis y-range zoomed to data so per-seed dispersion is visible.
# Uses raw per-seed values, NOT CI extents — so a wide CI on a single n=2
# method does not crush the axis.
def _zoom_range(by_method):
    all_vals = [v * 100 for rows in by_method.values() for _, v in rows]
    if not all_vals:
        return None
    lo = min(all_vals) - 1.5
    hi = max(all_vals) + 3.5
    return lo, hi

for ax, by_method, label in [
    (axs[0], by_method_clean, "Clean top-1 (%)"),
    (axs[1], by_method_mca, "mCA on CIFAR-100-C (%)"),
]:
    rng = np.random.default_rng(0)
    method_top_y = {}
    for i, method in enumerate(order):
        rows = by_method.get(method, [])
        if not rows:
            continue
        vals_pct = np.array([v * 100 for _, v in rows])
        m, lo, hi, n = mean_ci([v for _, v in rows])
        m_pct = m * 100

        # Light bar showing the mean (no CI error bar — the dots ARE the dispersion).
        ax.bar(i, m_pct, alpha=0.22, color="C0", width=0.65,
               edgecolor="C0", linewidth=1.2)
        # Mean line for emphasis
        ax.hlines(m_pct, i - 0.32, i + 0.32, color="C0", linewidth=2.5, zorder=2)

        # Per-seed dots, jittered. Diamond + red = seed 42 (existing reference).
        x_jit = i + rng.uniform(-0.18, 0.18, len(vals_pct))
        for x, (lbl, v) in zip(x_jit, rows):
            is_s42 = (lbl == "s42")
            ax.scatter(x, v * 100,
                       color="red" if is_s42 else "black",
                       marker="D" if is_s42 else "o",
                       s=110 if is_s42 else 50,
                       edgecolors="darkred" if is_s42 else "white",
                       linewidth=0.9, zorder=3,
                       label=("seed 42 (existing)" if is_s42
                              else "new multi-seed run") if i == 0 else None)

        # Label position: just above the highest dot in this method's column
        top_y = max(vals_pct.max(), m_pct)
        ax.text(i, top_y + 0.45, f"n={n}", ha="center",
                fontsize=12, fontweight="bold")
        method_top_y[i] = top_y + 1.0

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=13)
    ax.set_ylabel(label, fontweight="bold")
    ax.set_title(label, fontweight="bold")
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    zr = _zoom_range(by_method)
    if zr is not None:
        ax.set_ylim(*zr)

# Shared legend on left axis
handles, labels = axs[0].get_legend_handles_labels()
seen = set(); h2, l2 = [], []
for h, l in zip(handles, labels):
    if l and l not in seen:
        seen.add(l); h2.append(h); l2.append(l)
if h2:
    axs[0].legend(h2, l2, loc="upper left", fontsize=12, framealpha=0.95)

fig.suptitle("Per-seed dispersion: diamonds = seed 42 (existing reference); "
             "circles = new multi-seed runs.",
             fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(REPORT / "strip_methods.png", dpi=150, bbox_inches="tight")
print(f"[wrote] {REPORT / 'strip_methods.png'}")
