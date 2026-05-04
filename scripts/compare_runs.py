"""Aggregate finished runs into per-method tables, charts, and paired-stats CSVs.

Usage:
    python scripts/compare_runs.py --runs outputs/flip/2026-05-04/seed_0:flip ...
    or
    python scripts/compare_runs.py --manifest manifests/tier1_multiseed.yaml \
        --metrics-csv outputs/_report/tier1_metrics.csv
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy import stats


def mean_ci(xs, alpha=0.05):
    xs = np.asarray(xs, dtype=float)
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 3
    m = float(xs.mean())
    if n < 2:
        return m, m, m
    se = float(xs.std(ddof=1) / math.sqrt(n))
    t = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return m, m - t * se, m + t * se


def paired_stats(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = {"n": int(min(len(a), len(b)))}
    if out["n"] < 2:
        return {**out, "t_p": float("nan"), "wilcoxon_p": float("nan")}
    t = stats.ttest_rel(a, b)
    try:
        w = stats.wilcoxon(a, b, zero_method="wilcox")
        out["wilcoxon_p"] = float(w.pvalue)
    except ValueError:
        out["wilcoxon_p"] = float("nan")
    out["t_p"] = float(t.pvalue)
    out["mean_diff"] = float((a - b).mean())
    return out


def load_run_metrics(run_dir):
    """Read student.pt + ood_eval.json and return per-run metrics."""
    run_dir = Path(run_dir)
    metrics = {"run_dir": str(run_dir)}
    ckpt = run_dir / "student.pt"
    if ckpt.exists():
        try:
            import torch
            d = torch.load(ckpt, map_location="cpu", weights_only=False)
            if "test_top1" in d:
                metrics["clean_top1"] = float(d["test_top1"])
        except Exception:
            pass
    ood = run_dir / "ood_eval.json"
    if ood.exists():
        with open(ood) as f:
            d = json.load(f)
        metrics["mca"] = float(d.get("mCA", float("nan")))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[],
                    help="Pairs of run_dir:method_name")
    ap.add_argument("--manifest", default=None,
                    help="Manifest path; method name is parsed from job 'method' field")
    ap.add_argument("--metrics-csv", default="outputs/_report/metrics.csv")
    ap.add_argument("--paired-csv", default="outputs/_report/paired_stats.csv")
    ap.add_argument("--summary-csv", default="outputs/_report/summary.csv")
    ap.add_argument("--bar-png", default="outputs/_report/cmp_methods.png")
    args = ap.parse_args()

    Path(args.metrics_csv).parent.mkdir(parents=True, exist_ok=True)

    by_method = defaultdict(list)
    if args.manifest:
        with open(args.manifest) as f:
            m = yaml.safe_load(f)
        for j in m["jobs"]:
            method = j.get("method", j["name"].split("-")[0])
            by_method[method].append(load_run_metrics(j["output_dir"]))
    for s in args.runs:
        rd, method = s.split(":")
        by_method[method].append(load_run_metrics(rd))

    with open(args.metrics_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "run_dir", "clean_top1", "mca"])
        for method, runs in by_method.items():
            for r in runs:
                w.writerow([method, r.get("run_dir", ""),
                            r.get("clean_top1", ""), r.get("mca", "")])

    with open(args.summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n", "clean_mean", "clean_lo", "clean_hi",
                    "mca_mean", "mca_lo", "mca_hi"])
        for method, runs in by_method.items():
            cleans = [r["clean_top1"] for r in runs if "clean_top1" in r]
            mcas = [r["mca"] for r in runs if "mca" in r]
            cm, cl, ch = mean_ci(cleans)
            mm, ml, mh = mean_ci(mcas)
            w.writerow([method, len(runs), cm, cl, ch, mm, ml, mh])

    methods = list(by_method.keys())
    with open(args.paired_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "metric", "n", "mean_diff", "t_p", "wilcoxon_p"])
        for i, A in enumerate(methods):
            for B in methods[i + 1:]:
                for metric in ("clean_top1", "mca"):
                    a_xs = [r.get(metric) for r in by_method[A] if metric in r]
                    b_xs = [r.get(metric) for r in by_method[B] if metric in r]
                    n = min(len(a_xs), len(b_xs))
                    if n < 2:
                        continue
                    s = paired_stats(a_xs[:n], b_xs[:n])
                    w.writerow([A, B, metric, s["n"], s.get("mean_diff", ""),
                                s.get("t_p", ""), s.get("wilcoxon_p", "")])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, label in [(axs[0], "clean_top1", "Clean top-1 (%)"),
                                   (axs[1], "mca", "mCA (%)")]:
            ms, means, errs = [], [], []
            for method, runs in by_method.items():
                xs = [r[metric] for r in runs if metric in r]
                if not xs:
                    continue
                m, lo, hi = mean_ci(xs)
                ms.append(method); means.append(m * 100 if m < 1 else m)
                errs.append(((m - lo) * 100 if m < 1 else (m - lo)))
            ax.bar(ms, means, yerr=errs, capsize=4)
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(args.bar_png, dpi=150)
        print(f"[charts] wrote {args.bar_png}")
    except Exception as e:
        print(f"[charts] skipped ({e})")

    print(f"[csv] {args.metrics_csv} {args.summary_csv} {args.paired_csv}")


if __name__ == "__main__":
    main()
