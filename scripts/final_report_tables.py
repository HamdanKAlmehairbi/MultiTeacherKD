"""Build final report-ready tables.

Pulls metrics from ALL run sources:
- New multi-seed sprint runs at outputs/_sprint/*/s{0,1,2,3}/
- Existing seed-42 reference runs at outputs/{flip,smcg,bcd,cached_kd,static_avg}/...
  (240-ep paths discovered automatically by epoch field in cfg)

For each run, prefers ood_eval.json's clean_top1 (full-test) over student.pt
(which is missing for SMCG/BCD scripts).

Writes:
  outputs/_report/final_summary.csv     mean ± 95% CI per method
  outputs/_report/final_metrics.csv     per-run rows
  outputs/_report/final_paired.csv      paired t-test + Wilcoxon
  outputs/_report/final_methods_bar.png mean ± CI bars
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT_ROOT / "outputs"
REPORT = OUTPUTS / "_report"
REPORT.mkdir(parents=True, exist_ok=True)


def mean_ci(xs, alpha=0.05):
    xs = np.asarray(xs, dtype=float)
    xs = xs[~np.isnan(xs)]
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 3 + (0,)
    m = float(xs.mean())
    if n < 2:
        return m, m, m, n
    se = float(xs.std(ddof=1) / math.sqrt(n))
    t = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return m, m - t * se, m + t * se, n


def paired_stats(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = int(min(len(a), len(b)))
    if n < 2:
        return {"n": n, "t_p": float("nan"), "wilcoxon_p": float("nan"),
                "mean_diff": float("nan")}
    t = stats.ttest_rel(a[:n], b[:n])
    try:
        w = stats.wilcoxon(a[:n], b[:n], zero_method="wilcox")
        wp = float(w.pvalue)
    except ValueError:
        wp = float("nan")
    return {"n": n, "t_p": float(t.pvalue), "wilcoxon_p": wp,
            "mean_diff": float((a[:n] - b[:n]).mean())}


def metrics_from_run(run_dir, label):
    """Return {method, label, run_dir, clean, mca}, prefer ood_eval.json for both."""
    out = {"method": label[0], "label": label[1], "run_dir": str(run_dir),
           "clean": None, "mca": None}
    ood = run_dir / "ood_eval.json"
    if ood.exists():
        with open(ood) as f:
            d = json.load(f)
        out["clean"] = float(d.get("clean_top1") or float("nan"))
        out["mca"] = float(d.get("mCA") or float("nan"))
    # Legacy fallback: outputs/ood_eval/<run_basename>/eval.json with key
    # "mean_corruption_acc" (was the format before this sprint)
    if out["mca"] is None:
        legacy = OUTPUTS / "ood_eval" / run_dir.name / "eval.json"
        if legacy.exists():
            with open(legacy) as f:
                d = json.load(f)
            if out["clean"] is None and d.get("clean_top1") is not None:
                out["clean"] = float(d["clean_top1"])
            mca_legacy = d.get("mean_corruption_acc")
            if mca_legacy is not None:
                out["mca"] = float(mca_legacy)
    if out["clean"] is None:
        # Fallback to student.pt
        ckpt = run_dir / "student.pt"
        if ckpt.exists():
            try:
                d = torch.load(ckpt, map_location="cpu", weights_only=False)
                if "test_top1" in d:
                    out["clean"] = float(d["test_top1"])
            except Exception:
                pass
    return out


def find_240ep_seed42(method_dir):
    """Walk method_dir and return the unique 240-ep seed-42 student.pt's parent."""
    cands = []
    for ckpt in (PROJECT_ROOT / method_dir).rglob("student.pt"):
        try:
            d = torch.load(ckpt, map_location="cpu", weights_only=False)
            cfg = d.get("cfg", {})
            if not isinstance(cfg, dict):
                continue
            ep = cfg.get("optim", {}).get("epochs", -1)
            sd = cfg.get("seed", -1)
            if ep == 240 and sd == 42:
                cands.append(ckpt.parent)
        except Exception:
            pass
    return cands[0] if cands else None


# Discover all run dirs
runs = []

# New multi-seed sprint runs
for method_label, method_dir in [
    ("flip", "outputs/_sprint/flip"),
    ("smcg", "outputs/_sprint/smcg"),
    ("bcd", "outputs/_sprint/bcd"),
    ("tuned_smcg", "outputs/_sprint/tuned_smcg"),
    ("flip_fixed", "outputs/_sprint/flip_fixed"),
]:
    for sub in sorted((PROJECT_ROOT / method_dir).iterdir()) if (PROJECT_ROOT / method_dir).exists() else []:
        if sub.is_dir() and sub.name.startswith("s"):
            runs.append(metrics_from_run(sub, (method_label, sub.name)))

# Existing seed-42 reference runs
for method_label, method_dir in [
    ("flip", "outputs/flip"),
    ("smcg", "outputs/smcg"),
    ("bcd", "outputs/bcd"),
    ("vanilla", "outputs/cached_kd"),
    ("static", "outputs/static_avg"),
]:
    rd = find_240ep_seed42(method_dir)
    if rd is None:
        print(f"[warn] no 240-ep seed-42 run found for {method_label}")
        continue
    runs.append(metrics_from_run(rd, (method_label, "s42")))

# Print per-run table
print(f"\n{'method':12s} {'label':6s}  clean    mCA      run_dir")
print("-" * 90)
for r in sorted(runs, key=lambda x: (x["method"], x["label"])):
    c = "%.4f" % r["clean"] if r["clean"] is not None else "  -   "
    m = "%.4f" % r["mca"] if r["mca"] is not None else "  -   "
    print(f"{r['method']:12s} {r['label']:6s}  {c}  {m}  {Path(r['run_dir']).name}")

# Group by method
by_method = defaultdict(list)
for r in runs:
    by_method[r["method"]].append(r)

# Write per-run CSV
with open(REPORT / "final_metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "label", "clean_top1", "mca", "run_dir"])
    for r in sorted(runs, key=lambda x: (x["method"], x["label"])):
        w.writerow([r["method"], r["label"], r["clean"], r["mca"], r["run_dir"]])

# Per-method summary CSV
with open(REPORT / "final_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "n", "clean_mean", "clean_lo", "clean_hi",
                "mca_mean", "mca_lo", "mca_hi"])
    for method in ["vanilla", "static", "bcd", "smcg", "flip", "tuned_smcg", "flip_fixed"]:
        if method not in by_method:
            continue
        cleans = [r["clean"] for r in by_method[method]]
        mcas = [r["mca"] for r in by_method[method]]
        cm, cl, ch, n_c = mean_ci(cleans)
        mm, ml, mh, n_m = mean_ci(mcas)
        w.writerow([method, max(n_c, n_m), cm, cl, ch, mm, ml, mh])

# Print summary
print(f"\n\n{'method':12s} n  clean (95% CI)              mCA (95% CI)")
print("-" * 80)
for method in ["vanilla", "static", "bcd", "smcg", "flip", "tuned_smcg", "flip_fixed"]:
    if method not in by_method:
        continue
    cleans = [r["clean"] for r in by_method[method]]
    mcas = [r["mca"] for r in by_method[method]]
    cm, cl, ch, n_c = mean_ci(cleans)
    mm, ml, mh, n_m = mean_ci(mcas)
    print(f"{method:12s} {max(n_c,n_m):2d}  "
          f"{cm*100:5.2f}% [{cl*100:5.2f}, {ch*100:5.2f}]   "
          f"{mm*100:5.2f}% [{ml*100:5.2f}, {mh*100:5.2f}]")

# Paired stats — all method pairs, mCA + clean
methods = list(by_method.keys())
with open(REPORT / "final_paired.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["a", "b", "metric", "n", "mean_diff", "t_p", "wilcoxon_p"])
    for i, A in enumerate(methods):
        for B in methods[i + 1:]:
            for metric in ("clean", "mca"):
                a_xs = [r[metric] for r in by_method[A] if r[metric] is not None and not math.isnan(r[metric])]
                b_xs = [r[metric] for r in by_method[B] if r[metric] is not None and not math.isnan(r[metric])]
                n = min(len(a_xs), len(b_xs))
                if n < 2:
                    continue
                s = paired_stats(a_xs[:n], b_xs[:n])
                w.writerow([A, B, metric, s["n"], s["mean_diff"],
                            s["t_p"], s["wilcoxon_p"]])

# Bar chart with mean ± CI for both metrics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
})
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
order = ["vanilla", "static", "bcd", "smcg", "flip", "tuned_smcg", "flip_fixed"]
for ax, metric, label in [(axs[0], "clean", "Clean top-1 (%)"),
                          (axs[1], "mca", "mCA on CIFAR-100-C (%)")]:
    ms, means, errs, ns = [], [], [], []
    for method in order:
        if method not in by_method:
            continue
        xs = [r[metric] for r in by_method[method]]
        m, lo, hi, n = mean_ci(xs)
        if math.isnan(m):
            continue
        ms.append(method)
        means.append(m * 100)
        errs.append((m - lo) * 100)
        ns.append(n)
    bars = ax.bar(ms, means, yerr=errs, capsize=6, color=plt.cm.tab10.colors[:len(ms)],
                  edgecolor="black", linewidth=0.9)
    ax.set_ylabel(label, fontweight="bold")
    ax.set_title(label, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    # Zoom y-axis to the range of the data so per-method differences are visible
    if means:
        lo = max(0, min(means) - max(errs) - 4)
        hi = max(means) + max(errs) + 4
        ax.set_ylim(lo, hi)
    for bar, n_, m_, e_ in zip(bars, ns, means, errs):
        ax.text(bar.get_x() + bar.get_width() / 2, m_ + e_ + 0.35,
                f"n={n_}", ha="center", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(REPORT / "final_methods_bar.png", dpi=150, bbox_inches="tight")

print(f"\n\n[wrote] {REPORT}/final_summary.csv")
print(f"[wrote] {REPORT}/final_metrics.csv")
print(f"[wrote] {REPORT}/final_paired.csv")
print(f"[wrote] {REPORT}/final_methods_bar.png")
