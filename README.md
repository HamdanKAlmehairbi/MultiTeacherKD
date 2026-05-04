# Hard-Switched and Soft-Switched Multi-Teacher Knowledge Distillation with CKA-Saturation Triggers for TinyML Students

> **Hamdan Almehairbi** · **Majid Ibrahim** — MBZUAI · TinyML final project · May 2026

A multi-seed comparison of five multi-teacher knowledge-distillation regimes
on a 1.12 M-parameter MobileNetV3-Small student, evaluated on CIFAR-100
clean and the 19-corruption × 5-severity CIFAR-100-C benchmark. The project's
central methodological finding is that the original single-seed Flip headline
**did not reproduce** at multi-seed verification — a result the
pre-registered statistical protocol was specifically designed to surface.

📄 **Full report:** [`report/final_report.tex`](report/final_report.tex) (IEEE conference format)

---

## TL;DR

We compared **Vanilla KD, Static averaging, BCD (hard switch), SMCG (smooth gating),
and Flip (soft switch)** at 240 epochs each, with up to **n = 5 seeds per method**.
The single-seed pilot had positioned Flip as the OOD winner at 40.44 % mCA.
At n = 5, Flip averages **37.92 % ± 1.89** — statistically indistinguishable
from SMCG (38.54 % ± 1.46, paired-*t* p = 0.41) and slightly below BCD
(38.33 % ± 1.72, p = 0.06). Two pre-registered audit-fix experiments
further reveal that **(i)** tuning the SMCG gate's `init_alpha` from 0.2 to 0.3
*hurts* OOD by ≈1.3 mCA, and **(ii)** replacing the CKA controller with a
predetermined-epoch flip schedule produces statistically identical results
(p = 0.98 at n = 2) — the regime-flipping idea, not the CKA controller, is
doing the work.

The honest negative result is the most defensible contribution of the project.

---

## Headline figures

![Method-level mean clean top-1 and mCA with 95% CI](outputs/_report/final_methods_bar.png)

*Mean clean top-1 (left) and mCA on CIFAR-100-C (right) with 95 % confidence
intervals. n labelled above each bar. The `tuned_smcg` and `flip_fixed` CIs
are wide because they were Tier-2 audit-fix runs at n = 2.*

![Per-seed dispersion with seed-42 highlighted](outputs/_report/strip_methods.png)

*Per-seed dispersion. Diamonds = the existing seed-42 reference run, circles =
new multi-seed runs from the sprint. The Flip seed-42 diamond at ≈ 40.4 %
mCA is the visible outlier above the cluster of seeds 0–3 (36.6–38.2 %) — this
is the visual statement of why multi-seed verification was load-bearing.*

---

## Headline results table

| Method                | n | Clean (%)        | mCA on CIFAR-100-C (%) |
|-----------------------|---|------------------|-------------------------|
| Vanilla KD            | 1 | 52.52            | 36.47                   |
| Static averaging      | 1 | 53.55            | 37.52                   |
| **BCD**               | 3 | **54.23 ± 1.55** | 38.33 ± 1.72            |
| **SMCG**              | 5 | 52.76 ± 1.25     | **38.54 ± 1.46**        |
| Flip                  | 5 | 52.89 ± 0.92     | 37.92 ± 1.89            |
| Tuned SMCG (α = 0.3)  | 2 | 54.30            | 37.24                   |
| Fixed-schedule Flip   | 2 | 53.84            | 37.79                   |

CIs are 95 % via Student-*t*. mCA is averaged across 19 corruption types ×
5 severities (95 conditions). Per-method standard deviations: BCD 0.69,
SMCG 1.18, Flip 1.52.

The full pairwise paired-*t* and Wilcoxon table is in the report (§3.4) and
in [`outputs/_report/final_paired.csv`](outputs/_report/final_paired.csv).

---

## The methods, briefly

All five methods share the same student, same teacher pair, same FKD-style
cached teacher logits, same augmentation, same compute budget. The only
thing varying is the loss formulation.

- **Vanilla KD** — single-teacher Hinton baseline using only the generalist
  teacher *T<sub>g</sub>* (ResNet-50, 63.15 % top-1).
- **Static averaging** — fixed 50/50 blend of *T<sub>g</sub>* and the
  specialist *T<sub>s</sub>* (DenseNet-121 with RandAugment-M9-N2, 63.74 % top-1).
- **BCD (hard switch)** — at every step, exactly one teacher contributes
  gradient. Mode flips when the CKA between student and active teacher's
  penultimate features plateaus below ε<sub>sat</sub> = 0.0068 (3 × CKA
  noise-floor std).
- **SMCG (smooth gating)** — both teachers always active, with a frozen
  sigmoid gate over (Δ-CKA<sub>g</sub>, Δ-CKA<sub>s</sub>, entropy, plateau)
  signals.
- **Flip (regime-gated soft switch, ours)** — both teachers always active at
  α<sub>s</sub> = 0.2 (generalist-dominant 80/20). On a CKA-saturation trigger
  the dominance inverts to 0.8 (specialist-dominant 20/80) and back. The
  non-dominant teacher always contributes ≥ 20 % gradient.

The CKA controller fires every K = 200 training steps on a fixed
4096-image class-stratified probe buffer (deterministic indices). Three
temperature scalars are kept distinct per pre-registration: τ<sub>KD</sub> = 4.0
(training loss), τ<sub>ctrl</sub> = 1.0 (raw softmax for controller), τ<sub>eval</sub>
fit per teacher (reporting only).

---

## What's in this repo

```
src/                       reusable code
├── controller/            CKA-saturation state machine
├── losses/                BCD, SMCG, Flip, vanilla, static-avg loss functions
├── datasets/              CIFAR-100, cached-logit wrapper, CIFAR-100-C
├── models/                MobileNetV3-Small student (timm)
├── teachers/              ResNet-50 / DenseNet-121 loaders
├── training/              checkpoint, train_{bcd, smcg, flip, flip_fixed, ...}
├── evaluation/            CKA, ECE, calibration, metrics
└── edge/                  ONNX export, PTQ int8, profile, benchmark

scripts/                   Hydra entrypoints + sprint orchestration
├── train_{bcd, flip, smcg, cached_vanilla, static_avg, flip_fixed}.py
├── run_manifest.py        sequential experiment orchestrator
├── run_sprint.sh          end-to-end pipeline (Tier-1 → SMCG tuning → Tier-2 → OOD eval → charts)
├── tune_smcg_gate.py      offline SMCG init_alpha tuner
├── eval_ood.py            CIFAR-100-C OOD evaluator
├── make_charts.py         per-run charts from train.jsonl
├── compare_runs.py        cross-run aggregation + paired stats
├── final_report_tables.py final report tables and bar chart
├── strip_plot.py          Figure 2 (per-seed dispersion)
├── corruption_heatmap.py  Figure 3 (per-corruption × method heatmap)
└── {profile,export,benchmark}_*.py  edge-deployment pipeline

configs/                   Hydra config tree
manifests/                 YAML experiment manifests for the orchestrator
tests/                     pytest tests (checkpoint round-trip, manifest, stats)

report/
└── final_report.tex       IEEE conference report (the primary deliverable)

outputs/_report/           aggregated figures + CSVs (Fig 1, 2, 3 + paired stats)
outputs/edge/s0/           deployable ONNX artifacts (fp32 + int8) + JSON metrics
outputs/_sprint/flip/s0/   one representative run's per-step figures
outputs/manifest_runs.log  per-run wall-clock timings
outputs/sprint_master.log  pipeline phase log
PROJECT.md                 pre-registration document (the values the sprint honored)
```

---

## Quick start

### Install

```bash
git clone https://github.com/HamdanKAlmehairbi/MultiTeacherKD
cd MultiTeacherKD
pip install -e ".[dev]"
pytest -q tests/
```

### Smoke test (4-epoch BCD run)

```bash
python scripts/train_bcd.py \
  cache_g=cache/Tg/logits.pt cache_s=cache/V2/logits.pt \
  probe_g=cache/Tg/probe.pt probe_s=cache/V2/probe.pt \
  optim.epochs=4 optim.warmup_epochs=1 \
  +train.checkpoint_every_epochs=2 \
  output_dir=outputs/_smoke/bcd_test
```

### Full sprint (~50 GPU-hours on a single 4070)

The pipeline is **idempotent** — re-running picks up from any partial
state (skips finished runs, auto-resumes partial runs from the
`student.pt.ckpt` files written every 20 epochs).

```bash
bash scripts/run_sprint.sh
```

This runs Tier-1 (Flip ×4, SMCG ×4, BCD ×2 at 240 epochs), then SMCG
offline tuning, then Tier-2 (tuned-SMCG ×2, fixed-Flip ×2), then OOD eval
on every finished run, then per-run charts and aggregate tables.

### Just regenerate the report figures

```bash
python scripts/final_report_tables.py
python scripts/strip_plot.py
python scripts/corruption_heatmap.py
```

### Edge export the best student

```bash
python scripts/profile_model.py +student_ckpt=outputs/_sprint/bcd/s0/student.pt
python scripts/export_onnx.py    +student_ckpt=outputs/_sprint/bcd/s0/student.pt
python scripts/benchmark_edge.py +student_onnx=outputs/edge/s0/student.onnx
```

---

## Reproducing the report

| Figure / table          | File                                            | Generator                                         |
|-------------------------|-------------------------------------------------|---------------------------------------------------|
| Figure 1 (bar chart)    | `outputs/_report/final_methods_bar.png`         | `scripts/final_report_tables.py`                  |
| Figure 2 (strip plot)   | `outputs/_report/strip_methods.png`             | `scripts/strip_plot.py`                           |
| Figure 3 (heatmap)      | `outputs/_report/corruption_heatmap.png`        | `scripts/corruption_heatmap.py`                   |
| Figures 4–6 (training)  | `outputs/_sprint/flip/s0/figs/*.png`            | `scripts/make_charts.py` (mid-training)           |
| Per-method summary CSV  | `outputs/_report/final_summary.csv`             | `scripts/final_report_tables.py`                  |
| Per-run metrics CSV     | `outputs/_report/final_metrics.csv`             | `scripts/final_report_tables.py`                  |
| Paired stats CSV        | `outputs/_report/final_paired.csv`              | `scripts/final_report_tables.py`                  |
| Edge metrics            | `outputs/edge/s0/{profile,benchmark,export}.json` | edge pipeline scripts                           |

Every numeric claim in `report/final_report.tex` can be cross-checked
against the CSVs / JSON files above.

---

## Edge deployment artifact

The best multi-seed student (BCD seed 0) exports cleanly to ONNX:

| Metric                                       | Value     |
|----------------------------------------------|-----------|
| Parameters (total = trainable)               | 1,119,372 |
| MACs per forward pass                        | 1,571,600 |
| ONNX fp32 size                               | 4.49 MB   |
| ONNX int8 size (PTQ dynamic)                 | **1.28 MB** |
| Compression ratio                            | **3.51×** |
| ONNX ↔ PyTorch parity (max abs diff)         | 6.79 × 10⁻⁶ |

Files: [`outputs/edge/s0/student.onnx`](outputs/edge/s0/student.onnx) (fp32),
[`outputs/edge/s0/student.int8.onnx`](outputs/edge/s0/student.int8.onnx) (int8).

Static-PTQ-with-calibration (and ARM Cortex-A latency benchmarks) are
left as future work — the int8 binary fits microcontroller flash budgets,
but its dynamic-PTQ fidelity (35.94 % top-1 agreement on a 128-image
probe) is not yet a deployable accuracy claim.

---

## Authors

- **Hamdan Almehairbi** — `Hamdan.Almehairbi@mbzuai.ac.ae`
- **Majid Ibrahim** — `Majid.Ibrahim@mbzuai.ac.ae`

MBZUAI · TinyML course · May 2026.

---

## Citation

```bibtex
@misc{almehairbi2026multikd,
  title  = {Hard-Switched and Soft-Switched Multi-Teacher Knowledge Distillation
            with CKA-Saturation Triggers for TinyML Students},
  author = {Almehairbi, Hamdan and Ibrahim, Majid},
  year   = {2026},
  note   = {MBZUAI TinyML class project},
  url    = {https://github.com/HamdanKAlmehairbi/MultiTeacherKD}
}
```

---

## Acknowledgments

We thank the MBZUAI TinyML course staff for HPC access during the
earlier project phases, and Prof. Zhiqiang Shen for the course.
