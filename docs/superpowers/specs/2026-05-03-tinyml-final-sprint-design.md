# TinyML Final Sprint — 5-Day Design Spec

**Date:** 2026-05-03
**Deadline:** 2026-05-08 (project report due, 60% of grade)
**Compute:** Single ASUS TUF laptop, RTX 4070 mobile (no HPC)
**Author:** Hamdan + Claude (brainstormed and audited)

---

## 1. Context

This project (TinyML Teacher Alternation) compares 5 multi-teacher knowledge-distillation methods on a MobileNetV3-Small 0.75× student. The 240-epoch headline result — **Flip** at 40.44% mCA — is currently single-seed and therefore statistically fragile. HPC access has been lost; remaining work runs on a 4070 laptop. The professor will grade the report on whether "enough work was done," which sets the bar at "convincing demonstration of work + understanding," not "publishable result."

Full project context: `PROJECT.md`, `CONTEXT.md`.

---

## 2. Goals

In priority order:

1. **Promote the Flip headline from single-seed to multi-seed** with confidence intervals and paired statistical tests, on a 4070 laptop, in 5 calendar days.
2. **Fix two audit-critical methodology gaps** (un-tuned SMCG; absence of a fixed-schedule ablation isolating the CKA controller's contribution to Flip).
3. **Produce report-grade artifacts** — charts auto-generated from existing `train.jsonl` logs, multi-seed comparison tables, and a critical re-examination section.
4. **Make training resumable** so a laptop sleep/crash mid-run does not destroy hours of work.

---

## 3. Audit Findings (the *why* behind this plan)

The plan addresses these specific weaknesses identified during methodology audit:

| # | Finding | Fix in this sprint |
|---|---------|--------------------|
| A1 | Flip 40.44% mCA at 240-ep is single-seed; run-to-run noise is ~1pt | Tier-1 multi-seed Flip + SMCG + BCD + Vanilla + Static |
| A2 | Pre-registration says SMCG is tuned on held-out IID split; reality is α≈0.22 frozen at init → comparison may unfairly favor Flip | Tier-2 tuned-SMCG runs (offline tuning + 3 seeds) |
| A3 | No fixed-schedule ablation isolating CKA contribution to Flip — possible the regime-flip idea alone explains the gain | Tier-2 fixed-schedule 80/20 Flip ablation (3 seeds) |
| A4 | All training scripts save only at the end of training → laptop crash = total loss | Day-1 mid-epoch checkpointing across all 5 loops |
| A5 | Pre-registration promised paired t-test + Wilcoxon; current results have neither | Day-1 chart pipeline includes paired-stats table generator |
| A6 | Teacher T_g is 63.15% (ImageNet-stem on 32×32 CIFAR is suboptimal) | **Acknowledged in limitations**, not fixed (would blow budget) |
| A7 | Single dataset (CIFAR-100), no ImageNet-100 / Tiny-ImageNet | **Acknowledged in limitations**, not fixed |
| A8 | No Phase-03 competitor reproductions (TA, AMTML-KD, MTKD-RL, BOMD) | **Acknowledged in limitations**, deferred to future work |

---

## 4. Day-by-Day Plan

### Day 1 — Infrastructure (no GPU experiments yet)

**1.1 Mid-epoch checkpointing**
- Modify all 5 training loops in `src/training/`: `train_bcd.py`, `train_flip.py`, `train_smcg.py`, `train_cached_kd.py`, `train_static_avg.py` to checkpoint every `cfg.train.checkpoint_every_epochs` (default 20) and on `KeyboardInterrupt` / SIGTERM.
- Checkpoint schema: `{ student, optimizer, scheduler, gate, controller_state, epoch, step, rng_torch, rng_numpy, rng_python, cfg_hash }`.
- Atomic write: write to `student.pt.tmp`, then `os.rename` → `student.pt.ckpt`. Final-epoch save still writes `student.pt` to keep current consumer scripts working.
- New `+resume_from=<path>` Hydra override on every script. Resume restores all RNG and controller state.

**1.2 Experiment orchestrator** (`scripts/run_manifest.py`)
- Reads a YAML manifest describing the queue (method, seed, schedule_epochs, specialist, output_dir, extra overrides).
- Runs jobs sequentially (single GPU). For each job:
  - If `output_dir/student.pt` exists → skip (done).
  - Else if `output_dir/student.pt.ckpt` exists → invoke training script with `+resume_from=<ckpt>`.
  - Else start fresh.
- Master log at `outputs/manifest_runs.log` with per-job start time, duration, exit code, final acc.

**1.3 Chart pipeline** (`scripts/make_charts.py`, `scripts/compare_runs.py`)
- `make_charts.py <run_dir>`: reads `train.jsonl`, emits PNGs into `<run_dir>/figs/`:
  - `loss_curves.png` — total/CE/KD-g/KD-s loss vs. epoch
  - `cka_dynamics.png` — cka_g and cka_s over time, with mode transitions overlaid
  - `gate_alpha.png` (SMCG/Flip only) — base α and effective α
  - `lr_schedule.png`
- `compare_runs.py <manifest_or_dirs>`: reads multiple runs, emits:
  - `cmp_clean_acc.png` — bar chart with 95% CI per method
  - `cmp_mca.png` — same for mCA
  - `cmp_paired_stats.csv` — paired t-test + Wilcoxon p-values per method pair
  - `cmp_summary.csv` — mean ± std per metric per method, ready to drop into the report

**1.4 SMCG offline tuning** (`scripts/tune_smcg_gate.py`)
- Holds out 5,000 CIFAR-100 train images as IID validation split. Trains the SMCG gate (or a calibration mask over its initial output) on cached signals collected from a single short SMCG run, optimizing for mCA proxy via a small grid search over (init_alpha ∈ {0.1, 0.2, 0.3, 0.4, 0.5}, gate temperature). Emits a tuned `gate_init.pt` consumed by Tier-2 SMCG runs.

**Day-1 success criterion:** I can submit a manifest, kill it mid-run, restart it, and the run resumes within ≤5 minutes of where it crashed. Charts render from any run dir.

### Days 2–4 — Experiments

**Tier 1 — Multi-seed core (~40h GPU)**

20 runs at 240-ep, V2 specialist, seeds {0, 1, 2, 3} (existing seed 42 is the 5th seed). Run order:

| # | Method | Seeds | Reason for ordering |
|---|--------|-------|---------------------|
| 1 | Flip | 0,1,2,3 | Headline — confirm 40.44% first |
| 2 | SMCG | 0,1,2,3 | Decisive head-to-head against Flip |
| 3 | BCD | 0,1,2,3 | Confirms BCD's clean-accuracy win |
| 4 | Vanilla KD | 0,1,2,3 | Baseline floor |
| 5 | Static Avg | 0,1,2,3 | Naive multi-teacher floor |

Estimated wall: 20 × ~2h = 40h GPU. Calendar: ~2.5 days at 16h/day uptime.

**Tier 2 — Audit-fix experiments (~12h GPU)**

| # | Experiment | Seeds | Wall | Audit gap closed |
|---|------------|-------|------|-------------------|
| T2a | Tuned-SMCG @ 240-ep | {0,1,2} | ~6h | A2 |
| T2b | Fixed-schedule Flip 80/20 (flip at ep 80, 160), no CKA trigger | {0,1,2} | ~6h | A3 |

T2b implementation: copy `train_flip.py` to `train_flip_fixed.py`, replace controller invocation with a deterministic schedule that toggles `state.mode` at fixed epochs. No CKA computation. Logs the same fields so existing chart pipeline works.

**Tier 3 — Stretch (skip if behind schedule)**

- V1-specialist multi-seed for H4 robustness check
- One Phase-03 competitor (Teacher Assistant is cheapest)
- 30-ep ablation: dwell-time sweep at multiple seeds

### Day 5 — Report

Single document, target 8–15 pages.

**Sections:**
1. Introduction & motivation (1pg)
2. Method (Flip + SMCG + BCD, with the three-temperature design and the controller spec) (2pg)
3. Experimental setup (datasets, teachers, student, caching, statistical protocol) (1.5pg)
4. Results
   - Multi-seed clean and mCA tables with 95% CI (Tier 1)
   - Paired t-test + Wilcoxon significance table
   - Audit-fix ablations (Tier 2): tuned-SMCG vs Flip, fixed-schedule vs CKA-triggered Flip
   - Charts (loss curves for representative runs; method-vs-method CI bar chart; per-method CKA dynamics with transitions)
5. **Critical re-examination** (the maturity-signaling section; ~1.5pg)
   - Teacher quality (T_g 63.15% on CIFAR-100 due to ImageNet-stem; effect on absolute numbers but not rankings)
   - Single-dataset scope (no ImageNet-100/Tiny-ImageNet generalization)
   - No Phase-03 competitor reproductions; cite published numbers as a sanity check
   - Specialist construction (V2 mining-free is primary; V1 only used in 30-ep pilot for H4)
6. Limitations & future work
7. Conclusion

---

## 5. Risk Register & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Laptop crash / sleep wipes a run | High | Medium | Mid-epoch checkpointing (Day 1) |
| GPU uptime < 12h/day | Medium | Medium | Tier-1 prioritized so Flip multi-seed lands first; Tier-2 is the cut line |
| Per-run wall-clock exceeds 2h | Medium | Medium | bf16 AMP + TF32 already enabled (D-011); if slower, drop Static Avg multi-seed (least informative) |
| Multi-seed Flip drops below SMCG | Medium | High **but valuable** | Honest reporting; reframe: "BCD wins clean, SMCG/Flip tie OOD." This is a real finding, not a failure. |
| Tuned SMCG beats Flip | Medium | Medium **but valuable** | Honest reporting; reframe: "CKA-informed regime switching is one effective way to combine teachers; smooth gating with proper tuning matches it." |
| Day-1 infrastructure overruns into Day 2 | Medium | Low | Start Tier-1 Flip seed 0 in background as soon as checkpointing is verified; chart pipeline can be finished while runs go. |

---

## 6. Out of Scope (Honestly Acknowledged)

- Retraining teachers with CIFAR-adapted stems
- ImageNet-100 / Tiny-ImageNet
- Phase-03 competitor reproductions (AMTML-KD, MTKD-RL, BOMD, Teacher Assistant)
- A third specialist architecture
- Per-layer CKA analysis (signals are logged but not visualized in the report)
- QAT (PTQ-only is pre-registered; D-008)

The Limitations section will mention each.

---

## 7. Success Criteria

The sprint is successful if, on Day 5:

- [ ] `outputs/manifest_runs.log` shows ≥4 of 5 Tier-1 methods at 5 seeds each
- [ ] Tier-2 includes at least one of {tuned-SMCG, fixed-schedule Flip} at ≥3 seeds
- [ ] `compare_runs.py` produces a paired-stats CSV that the report references
- [ ] The report has the "Critical re-examination" section with concrete claims about what the new experiments resolved
- [ ] Mid-run checkpoint resume has actually been used at least once (i.e., infrastructure is real, not theoretical)

If ≥4 of 5 boxes are checked, the project is in good shape. Three or fewer means we slipped.

---

## 8. Hand-off

After spec approval, this design hands off to `superpowers:writing-plans` to produce a phase-by-phase implementation plan with concrete file edits and exact commands.
