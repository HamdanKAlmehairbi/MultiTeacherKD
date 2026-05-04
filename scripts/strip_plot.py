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

fig, axs = plt.subplots(1, 2, figsize=(12, 5))

for ax, by_method, label in [
    (axs[0], by_method_clean, "Clean top-1 (%)"),
    (axs[1], by_method_mca, "mCA on CIFAR-100-C (%)"),
]:
    rng = np.random.default_rng(0)
    for i, method in enumerate(order):
        rows = by_method.get(method, [])
        if not rows:
            continue
        vals_pct = np.array([v * 100 for _, v in rows])
        m, lo, hi, n = mean_ci([v for _, v in rows])
        m_pct = m * 100
        err = (m - lo) * 100

        # Bar with CI
        ax.bar(i, m_pct, yerr=err, capsize=4, alpha=0.3, color="C0", width=0.6)

        # Per-seed dots, jittered, with seed 42 in red
        x_jit = i + rng.uniform(-0.18, 0.18, len(vals_pct))
        for x, (lbl, v) in zip(x_jit, rows):
            color = "red" if lbl == "s42" else "black"
            marker = "D" if lbl == "s42" else "o"
            size = 60 if lbl == "s42" else 28
            edge = "darkred" if lbl == "s42" else "white"
            ax.scatter(x, v * 100, color=color, marker=marker, s=size,
                       edgecolors=edge, linewidth=0.7, zorder=3,
                       label="seed 42" if (lbl == "s42" and i == 0) else None)

        ax.text(i, m_pct + err + 0.4, f"n={n}", ha="center", fontsize=9)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_ylabel(label)
    ax.set_title(label)
    ax.grid(axis="y", alpha=0.3)

# Legend in left axis (clean), shared
handles, labels = axs[0].get_legend_handles_labels()
seen = set(); h2, l2 = [], []
for h, l in zip(handles, labels):
    if l not in seen:
        seen.add(l); h2.append(h); l2.append(l)
if h2:
    axs[0].legend(h2, l2, loc="lower right", fontsize=9)

fig.suptitle("Per-seed dispersion. Diamonds = seed 42 (existing reference). Circles = new multi-seed runs.",
             fontsize=10)
fig.tight_layout()
fig.savefig(REPORT / "strip_methods.png", dpi=150, bbox_inches="tight")
print(f"[wrote] {REPORT / 'strip_methods.png'}")
