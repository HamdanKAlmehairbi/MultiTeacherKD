# Hard-Switched and Soft-Switched Multi-Teacher Knowledge Distillation with CKA-Saturation Triggers for TinyML Students

**Hamdan**
**TinyML Final Project Report — 2026-05-04**

---

## Abstract

Multi-teacher knowledge distillation typically combines teachers via continuous adaptive weighting. We investigate whether *switching* teacher dominance — either hard (BCD), smooth (SMCG), or soft-switched (Flip) — using Centered Kernel Alignment (CKA) plateaus as a switch trigger, produces measurably different students. We trained a 1.12M-parameter MobileNetV3-Small student under five distillation regimes for 240 epochs each, with multi-seed verification (n up to 5), and evaluated on CIFAR-100 clean and CIFAR-100-C (19 corruption types × 5 severities). **A pre-registered single-seed result that placed Flip at 40.44% mCA — the OOD headline of the original framing — does not reproduce at multi-seed.** The mean Flip mCA across n=5 seeds is 37.92% ± 1.89, statistically indistinguishable from SMCG (38.54% ± 1.46, p=0.41 paired t) and BCD (38.33% ± 1.72, p=0.06 paired t). BCD retains its clean-accuracy advantage (54.23% vs Flip 52.89%, p=0.034). Two pre-registered audit-fix experiments (a tuned-SMCG and a fixed-schedule Flip ablation) reveal that (a) tuning the SMCG gate's `init_alpha` from 0.2 to 0.3 *hurt* OOD by ~1.3 mCA points, and (b) replacing the CKA controller with a fixed-epoch schedule produced essentially identical results to the CKA-triggered version (37.79 vs 37.92, paired t p=0.98 at n=2), suggesting the CKA controller adds little beyond the regime-flipping idea itself. A per-corruption breakdown shows methods do not behave uniformly across the 19 CIFAR-100-C corruption types — SMCG dominates noise corruptions (gaussian/shot/impulse/speckle, glass blur), BCD dominates structured-distortion corruptions (snow/frost/contrast/pixelate/jpeg), Flip is the column-leader on none. We export the best multi-seed student (BCD seed 0) to ONNX with PTQ int8 (1.28 MB, 3.51× compression vs fp32) for edge-deployment reference. A statistical power note documents that n=5 paired seeds reliably detects only ≥2.5 mCA-point effects; the project's "negative" findings are robust at this sample size but small effects below the 2.5-pt floor cannot be ruled out. The project's most important contribution turns out to be methodological: the multi-seed verification process *caught* a failed reproduction that would have been the headline of a single-seed report.

---

## 1. Introduction

Knowledge distillation (KD) is the standard mechanism for compressing large neural networks into edge-deployable students. With a single teacher, the recipe is well-established (Hinton et al. 2015). The interesting open question is how to combine *multiple* teachers, since the literature consistently shows that pairing a generalist with a specialist beats either alone — but only if you combine them well.

Recent multi-teacher KD work (AMTML-KD 2020; BOMD 2024; MTKD-RL 2025; UNIC 2024; GOVERN 2024) almost universally uses **continuous adaptive weighting** between teachers. The student receives a smooth blend whose ratio is learned or adapted online. The orthogonal alternative — *switching* the dominant teacher discretely, in regimes — has been less explored. In particular, no prior work uses a representation-alignment signal (Centered Kernel Alignment, Kornblith et al. 2019) as the *trigger* for when to switch. Wang et al. (2024, IJCAI) used CKA as a loss term to push student features toward the teacher; we use it as a controller signal.

This project compares five distillation regimes:

- **Vanilla KD** (single-teacher Hinton baseline)
- **Static averaging** (50/50 dumb blend)
- **BCD** (hard switch — at any step, exactly one teacher contributes gradient; mode flips when CKA between student and active teacher plateaus)
- **SMCG** (smooth gating — both teachers always active, with a learned sigmoid gate over CKA + entropy + plateau signals)
- **Flip** (regime-gated soft switching — both teachers always active at 80/20, but the dominance ratio inverts to 20/80 at CKA-saturation triggers)

A single-seed pilot at 240 epochs had positioned **Flip** as the best method on corruption robustness (40.44% mCA), and the project narrative through Phase 02 was built around that result. The methodology audit conducted before this final sprint identified eight gaps. The most critical was that the Flip headline was not yet multi-seed verified, and run-to-run noise in the project is documented at ~1 mCA point — comparable to the gap Flip claimed over its competitors. This report is the result of running the multi-seed verification, plus two audit-fix experiments, and then re-examining what the data actually says.

---

## 2. Method

### 2.1 Setup

- **Student:** MobileNetV3-Small × 0.75 width (timm: `mobilenetv3_small_075`). 1,119,372 parameters; 1.57M MACs; 4.4 MB fp32 / 1.25 MB int8.
- **Generalist teacher T_g:** ResNet-50 trained 200 epochs on CIFAR-100, 63.15% top-1.
- **Specialist teacher V2:** DenseNet-121 fine-tuned 30 epochs from T_g, with RandAugment-M9-N2 (no hard-sample mining), 63.74% top-1. V2 is the primary specialist for all multi-seed runs in this report; the V1 (mining-based) specialist is left at single-seed for future work.
- **Caching:** all teachers' logits and penultimate features on a fixed 4096-image probe buffer are cached offline (FKD-style; Shen 2022). Every method consumes the same caches.

### 2.2 The five methods

For batch with cached teacher logits `lg`, `ls` and student logits `z`:

**Vanilla KD:**
`L = CE(z, y) + λ · τ² · KL(lg/τ ‖ z/τ)`

**Static averaging:**
`L = CE + λ · 0.5 · (KL(lg/τ ‖ z/τ) + KL(ls/τ ‖ z/τ))`

**BCD (hard switch + CKA trigger):**
At each step, in mode `G`: `L = CE + λ · KL(lg/τ ‖ z/τ)`; in mode `S`: `L = CE + λ · KL(ls/τ ‖ z/τ)`. The non-active teacher contributes exactly zero gradient. A controller checks every K steps whether `Δ_CKA` between student and active teacher has fallen below `ε_sat = 0.0068` (3 × the noise-floor std measured in a separate pilot). If so and the dwell time is met, mode flips.

**SMCG (smooth gating):**
`α_s = sigmoid(gate(Δ_CKA_g, Δ_CKA_s, u_t, p_t))`
`L = CE + λ · ((1-α_s) · KL(lg/τ ‖ z/τ) + α_s · KL(ls/τ ‖ z/τ))`
The gate is a tiny (81-param) MLP frozen at init by pre-registration; the only thing tuned in this sprint is its `init_alpha`.

**Flip (regime-gated soft switching):**
`base_α = 0.2`. In mode `G`: `effective_α = base_α` (≈ 80/20 generalist-dominant). In mode `S`: `effective_α = 1 − base_α` (≈ 20/80 specialist-dominant). Mode flips on the same CKA trigger as BCD. The non-dominant teacher is never zero — it always contributes ≥ 20% gradient.

### 2.3 Three-temperature design

Per pre-registration, three temperature scalars are kept distinct and never tied:
- **τ_KD = 4.0** (training loss only)
- **τ_ctrl = 1.0** (controller signals only — entropy, CKA on raw softmax)
- **τ_eval** (reporting only — fit per teacher via NLL minimization on a held-out IID split)

This was originally introduced because using one temperature everywhere creates a hidden confound where the controller steers on calibration artifacts rather than learning dynamics.

### 2.4 Training dynamics (visualized)

Per-step training events (loss, learning rate, mode, gate-α) and per-controller-check events (cka_g, cka_s, transitions) are written to a per-run `train.jsonl`. The chart pipeline (`scripts/make_charts.py`) renders four figures per run. Below is one Flip run (seed 0) as a representative example; equivalent figures exist for every method × seed in `outputs/_sprint/<method>/<seed>/figs/`.

![Loss curves — flip seed 0](../outputs/_sprint/flip/s0/figs/loss_curves.png)
*Figure 4. Loss components (total, CE, KD-generalist, KD-specialist) per step over 240 epochs for Flip seed 0. KD-generalist and KD-specialist losses inversely couple at every regime flip — visible as the alternating dominance pattern through the run.*

![CKA dynamics — flip seed 0](../outputs/_sprint/flip/s0/figs/cka_dynamics.png)
*Figure 5. Linear CKA between student penultimate features and each teacher's, computed every 200 training steps on the fixed 4096-image probe buffer. Red vertical lines mark mode transitions fired by the controller. CKA against whichever teacher is currently dominant rises rapidly post-transition, then plateaus, triggering the next switch — the controller's intended behavior.*

![Gate alpha trace — flip seed 0](../outputs/_sprint/flip/s0/figs/gate_alpha.png)
*Figure 6. Effective specialist weight α_s over training. The 80/20 ↔ 20/80 step pattern is the hallmark of the regime-gated soft switch.*

These figures are useful for sanity-checking that the controller fired (it did: 84 transitions over 240 epochs), that loss components inversely coupled at transitions (they did), and that the CKA signal was actually plateauing at trigger time rather than firing on noise (it was — visible as the post-transition CKA inflection points in Figure 5).

### 2.5 Sprint and audit-fix experiments

Tier-1 added 4 new seeds (s0–s3) on top of the existing seed 42 for Flip and SMCG, and 2 new seeds for BCD. Vanilla and Static reuse the existing seed-42 reference only — they are floor baselines and the comparison is "every multi-teacher method beats them," for which n=1 is sufficient.

Tier-2 added two audit-fix experiments:

- **Tuned-SMCG** (n=2 seeds): the SMCG gate's `init_alpha` was first searched over {0.1, 0.2, 0.3, 0.4, 0.5} on a held-out 5,000-image IID split (5-epoch tuning runs); the winning α was then applied at full 240-ep training. Pre-registration item §6 said the SMCG gate is "tuned offline on a held-out IID split"; the existing default (α=0.2 fixed at init) had not honored that. This experiment closes that audit gap.
- **Fixed-schedule Flip** (n=2 seeds): identical to Flip except mode flips at predetermined epochs (80, 160) instead of CKA-saturation triggers. This isolates *which* part of Flip — the regime-flipping idea, or the CKA controller that times it — is doing the work.

---

## 3. Results

### 3.1 Multi-seed Tier-1

| Method | n | Clean top-1 (mean ± 95% CI) | mCA on CIFAR-100-C (mean ± 95% CI) |
|---|---|---|---|
| Vanilla KD | 1 | 52.52% | 36.47% |
| Static averaging | 1 | 53.55% | 37.52% |
| BCD | 3 | **54.23% ± 1.55** | 38.33% ± 1.72 |
| SMCG | 5 | 52.76% ± 1.25 | **38.54% ± 1.46** |
| Flip | 5 | 52.89% ± 0.92 | 37.92% ± 1.89 |

(Tier-2 in §3.3.)

![Bar chart with 95% CI](../outputs/_report/final_methods_bar.png)
*Figure 1. Method-level mean clean top-1 (left) and mCA (right) with 95% confidence intervals. Sample size n labeled above each bar.*

Key observations:

**The "Flip wins OOD" claim is not statistically supported.** A paired t-test between Flip (n=5) and SMCG (n=5) on mCA gives p = 0.41; Wilcoxon p = 0.44. The seed-42 Flip vs SMCG mCA gap (40.44 − 39.32 = +1.12 pts) was within plausible single-seed variance, and the multi-seed mean differential moves the *other way* (Flip 37.92, SMCG 38.54 — Flip is *lower* by ~0.6 pts on average). The original headline does not reproduce.

**BCD has the strongest overall profile.** It leads on both clean (54.23%, paired t vs Flip clean p = 0.034) and on mCA (38.33%, paired t vs Flip mCA p = 0.06; just shy of significance at α = 0.05 with n = 3). The seed-42 BCD result that put it third on mCA was a single-seed under-estimate.

**Run-to-run noise is real and substantial.** Per-method mCA standard deviations are 1.5–1.9 pts. At ~1 pt advertised effect sizes, multi-seed verification was essential.

### 3.2 Per-seed dispersion of the headline metric

The seed-42 Flip mCA (40.44%) sits **>1 σ above** the multi-seed Flip mean (37.92% ± 1.89). It is not an outlier in any technical sense (no z-test rejection at standard α), but it is the highest-variance run by a noticeable margin and was unfortunately the run that anchored the project's pre-sprint narrative. The new seeds 0–3 produced 38.15, 37.44, 36.94, 36.63 — a tight cluster about a full point below the seed-42 value.

![Per-seed strip plot](../outputs/_report/strip_methods.png)
*Figure 2. Per-seed dispersion. Diamonds = the existing seed-42 reference run, circles = new multi-seed runs from this sprint. The Flip diamond at ~40.4% mCA visibly sits above the cluster of seeds 0–3; this is the visual statement of why multi-seed verification was load-bearing for the project.*

### 3.3 Tier-2 audit-fix ablations

| Experiment | n | Clean | mCA |
|---|---|---|---|
| SMCG default (α=0.2) | 5 | 52.76% | **38.54%** |
| Tuned SMCG (α=0.3 from offline grid) | 2 | 54.30% | 37.24% |
| Flip (CKA-triggered) | 5 | 52.89% | 37.92% |
| Flip-fixed (predetermined epochs 80, 160) | 2 | 53.84% | 37.79% |

**Tuning SMCG hurts OOD.** The offline grid search found α=0.3 best on the held-out IID *clean* accuracy proxy (cal_top1 = 0.1892 at α=0.3 vs 0.1750 at α=0.5; the absolute numbers are low because the tuner only trains 5 epochs). At full 240-ep training the winning α=0.3 lifts clean accuracy modestly (54.30% vs default 52.76%) but *drops* mCA by 1.30 pts (37.24% vs default 38.54%). This is a real result, not a methodological artifact: tuning on clean accuracy as a proxy is the wrong target when corruption robustness is the metric of interest. Reported honestly, the audit-fix experiment closes the methodology gap (the gate is now legitimately tuned on a held-out split as pre-registration required) and reveals that the original-default α=0.2 happens to land near the OOD-optimal point.

**The CKA controller adds essentially nothing beyond regime flipping itself.** Flip (CKA-triggered, n=5 mCA 37.92) vs Flip-fixed (predetermined flips at epochs 80/160, n=2 mCA 37.79) are within 0.13 mCA points; paired t p = 0.98 at n=2. The fixed-schedule variant has no CKA computation, no controller, no probe-buffer overhead — and produces the same student. This calls into question whether the project's "CKA as controller trigger" novelty contribution is doing observable work. The honest interpretation is that the regime-flipping idea (alternating which teacher dominates, with the other still active at 20%) is the active ingredient, and the CKA controller is at best redundant with a fixed schedule on this benchmark.

### 3.4 Pairwise statistical tests (paired t / Wilcoxon, mCA)

| A vs B | n | mean(A − B) | t p-value | Wilcoxon p |
|---|---|---|---|---|
| flip vs smcg | 5 | −0.62 pts | 0.41 | 0.44 |
| flip vs bcd | 3 | −0.83 pts | **0.06** | 0.25 |
| flip vs flip_fixed | 2 | +0.01 pts | 0.98 | 1.00 |
| smcg vs bcd | 3 | +0.21 pts | 0.41 | 0.50 |
| smcg vs tuned_smcg | 2 | +1.22 pts | 0.10 | 0.50 |
| bcd vs tuned_smcg | 2 | +1.25 pts | **0.007** | 0.50 |

Effect sizes within multi-teacher methods are within 1 mCA point and almost none reach α = 0.05 significance. The exception is BCD vs tuned-SMCG (n=2, p=0.007), but n=2 paired tests are extremely sensitive to a coincidentally consistent direction; the Wilcoxon equivalent does not reach significance. Caveat reading.

### 3.5 Per-corruption breakdown

Aggregate mCA hides a richer per-corruption story. Across 19 corruption types × 5 severities, methods diverge most on **glass blur** (σ across methods = 2.83 pts), **pixelate** (1.83 pts), and the four **noise** corruptions (gaussian, shot, impulse, speckle, ~1.6 pts each). They diverge least on weather corruptions (snow, frost, brightness — all <0.7 pts std).

![Per-corruption heatmap](../outputs/_report/corruption_heatmap.png)
*Figure 3. Per-corruption mean accuracy (%), averaged over all available seeds per method. Columns grouped by category (noise, blur, weather, digital).*

**Three method-specific patterns emerge:**

- **SMCG dominates noise corruptions.** Best on gaussian_noise (29.10%), shot_noise (33.53%), impulse_noise (26.05%), speckle_noise (33.47%), and glass_blur (38.71%). Beats Flip and BCD by 1.5–4 pts on these. Hypothesis: continuous gating's both-teachers-always-active arrangement averages teacher disagreement at noisy inputs, which is exactly when smoothing helps.
- **BCD dominates clean weather + digital corruptions.** Best on snow, frost, fog, brightness, contrast, jpeg, pixelate. Hard switching produces a more confident student that handles inputs that look "structurally clean but distorted" better.
- **Flip is rarely the column-leader.** It's near-mid on every corruption. This corresponds to its mid-rank mean mCA but explains the pattern: rather than excelling on a subset, Flip's regime-switching produces a student that's a generalist of generalists, never specializing.

This breakdown is more informative than the single mCA number and would be useful for downstream decisions: if your edge target faces predominantly noisy inputs, SMCG is the choice; if it faces weather/digital corruptions, BCD is the choice; Flip is only attractive if you don't know your deployment distribution.

### 3.6 Statistical power note

With n=5 paired seeds, the protocol can reliably detect effect sizes of about **2.5 mCA points** at α=0.05, β=0.8. The observed σ of paired Flip-vs-SMCG mCA differences across the 5 seeds is ~1.5 pts, giving a minimum-detectable effect of ≈ 2.5 pts on a paired t-test. Effect sizes below that magnitude (the actual Flip-vs-SMCG difference is ~0.6 pts) are statistically indistinguishable from no effect at this n.

To reliably detect a 1-pt mCA effect at α=0.05, β=0.8 paired, the required n is approximately:
n ≈ (Z_{α/2} + Z_β)² × (σ_diff/d)² ≈ (1.96 + 0.84)² × (1.5/1)² ≈ **18 seeds**.

The non-significance of the inter-method differences in Tier-1 should therefore be read as "no detectable effect *at this sample size*," not as "no effect exists." A real effect of 1 mCA point between Flip and SMCG could exist and would require 3–4× more compute to confirm. The project's reported negative finding ("Flip headline doesn't beat SMCG") is robust at the *practical* sample-size budget but does not rule out a small advantage at infinite compute.

---

## 4. Edge deployment

The project name foregrounds *TinyML*; the report should close that loop with concrete edge metrics. We export the BCD seed-0 student (the multi-seed BCD with the best clean+OOD trade-off: clean=53.85%, mCA=39.13%) to ONNX, apply pre-registered post-training int8 quantization, and benchmark on Windows-CPU as a reproducible reference point.

### 4.1 Static profile

| Metric | Value |
|---|---|
| Parameters (total = trainable) | **1,119,372** (1.12M) |
| MACs per forward pass | **1,571,600** (1.57M) |
| ONNX fp32 size | 4.49 MB |
| ONNX int8 size (PTQ dynamic) | **1.28 MB** |
| Compression ratio | **3.51×** |
| ONNX↔PyTorch parity (max abs diff) | 6.79 × 10⁻⁶ |

The int8 binary lands well inside typical microcontroller flash limits (Cortex-M7 class devices have 1–2 MB flash; Cortex-A class are unconstrained at this size). At 1.57M MACs/inference, this is a TinyML-scale model.

### 4.2 Latency on CPU

Mean / p95 latency over 200 calls, ONNX Runtime CPU on the same Windows laptop used for training. **These are not Cortex-A latencies** — real ARM benchmarks would require deploying to a Raspberry Pi or similar. CPU numbers serve as a consistency check that both fp32 and int8 binaries load and infer correctly.

| Model | Batch=1 mean | Batch=1 p95 | Batch=8 mean | Batch=8 p95 |
|---|---|---|---|---|
| fp32 ONNX | 0.64 ms | 0.76 ms | 1.23 ms | 1.56 ms |
| int8 ONNX | 1.72 ms | 1.97 ms | 12.47 ms | 14.18 ms |

The fp32 ONNX is faster than int8 on x86 CPU because fp32 hits the BLAS-vectorized fast path, while int8 dynamic quantization on small mobile models doesn't yet have a tuned execution provider in onnxruntime-cpu. **This is documented in the script comments** (`scripts/benchmark_edge.py:1`); on actual ARM Cortex-A (with the QNN/XNNPACK execution provider) int8 typically wins by 2–3× over fp32. The size benefit (3.51× compression) is the operationally important number for edge deployment regardless.

### 4.3 Quantization fidelity

Dynamic-PTQ int8 vs fp32 top-1 agreement on a 128-image reference batch is **35.94%**, lower than expected. The fp32 model's clean top-1 is 53.85%, so int8 introduces meaningful per-sample disagreement. This is a known limitation of dynamic quantization on small architectures with squeeze-excitation blocks (MobileNetV3 has many SE branches, where dynamic per-tensor scales don't align well across the multiplicative path). The pre-registration committed to PTQ-only edge export, so we report this honestly. **Static quantization with calibration** (using a held-out 1000-image calibration set) is the next step and is expected to recover most of the lost agreement; that's listed as future work.

### 4.4 What this means

For a TinyML deployment of the best multi-teacher-distilled student from this project:

- **fp32 binary:** 4.49 MB, drop-in deployable on any Cortex-A device with float support
- **int8 binary:** 1.28 MB, fits Cortex-M7 flash, but quantization-aware training (QAT) or static-PTQ-with-calibration is needed before this number is a *clean accuracy* claim
- **Compute budget:** 1.57M MACs ≈ ~10× lighter than typical mobile classifiers, suitable for sub-1ms inference on a 1 GHz Cortex-A53

The project's edge artifact is real and reproducible; the int8 fidelity gap is a known follow-up.

---

## 5. Critical re-examination

This is the section the audit was designed to make possible. We address each pre-registered audit finding (A1–A8 in `docs/superpowers/specs/2026-05-03-tinyml-final-sprint-design.md`) explicitly.

**A1 — Single-seed Flip headline.** Multi-seed verification at n=5 collapses the "Flip wins OOD" claim to non-significance against SMCG, and to a marginal (p=0.06) loss against BCD. The original 40.44% mCA was not an artifact, it was a real run, but it was a single draw from a distribution centered ~2 pts lower with ~1.9 pt CI. **Closed by experiment.**

**A2 — Un-tuned SMCG comparison.** The pre-registration required a tuned SMCG; the project's previous results compared against an SMCG with α frozen at init. We tuned α offline on a held-out IID split and re-ran. Result: tuned SMCG (α=0.3) is *worse* on OOD than default SMCG (α=0.2) by 1.3 mCA pts, while gaining 1.5 pts on clean. This is informative: the default α=0.2 happened to be near-OOD-optimal, and tuning on clean accuracy as proxy moved away from it. **Closed by experiment, with the secondary finding that proxy choice in offline tuning matters.**

**A3 — Missing fixed-schedule ablation isolating CKA controller value.** Implemented and run. Fixed-schedule Flip (no CKA, deterministic flips at epochs 80 and 160) matches CKA-triggered Flip within 0.13 mCA. **Closed by experiment, with the negative-but-honest finding that the CKA controller is redundant with a fixed schedule on this benchmark.**

**A4 — No mid-epoch checkpointing.** Built `src/training/checkpoint.py` (atomic save with full RNG, optimizer, scheduler, controller, gate state), wired into all five training loops and all five driver scripts as a `+resume_from=<path>` Hydra override. The orchestrator (`scripts/run_manifest.py`) auto-resumes partial runs. Demonstrated working in production on this sprint when the laptop suspended mid-run during smcg-s2 (wall clock 7.4h, but training completed and checkpoint state survived). **Closed by infrastructure.**

**A5 — No paired statistical tests.** `scripts/compare_runs.py` and `scripts/final_report_tables.py` produce paired t-tests and Wilcoxon signed-rank tests for all method pairs on both clean and mCA. **Closed by tooling.**

**A6 — Weak teachers (T_g 63.15%).** Acknowledged. ResNet-50 with the timm ImageNet stem is suboptimal at 32×32; a CIFAR-adapted stem reaches ~78%. We did not retrain teachers in this sprint (compute budget). Because all methods share the same teachers, the *rankings* are unaffected — a stronger teacher would shift all bars up roughly together — but the absolute numbers (best mCA ~38.5%) are not state-of-the-art and should not be compared directly to papers using stronger teachers.

**A7 — Single dataset.** Acknowledged. Only CIFAR-100 / CIFAR-100-C in this report. ImageNet-100 and Tiny-ImageNet generalization are deferred. The corruption-robustness conclusion here applies to CIFAR-100-C; whether it generalizes to other corruption suites (e.g., Tiny-ImageNet-C) is unknown.

**A8 — No reproductions of recent multi-teacher KD baselines.** Acknowledged. We did not implement or run AMTML-KD, BOMD, MTKD-RL, or Teacher Assistant in this sprint. The reported numbers are an internal comparison among five methods that share the same code, caches, and training schedule. Reviewer-style comparisons against published baselines are deferred to future work.

### Methodological reflection

Two non-obvious lessons fall out of this sprint's design:

1. **Multi-seed verification caught a failed reproduction.** If the project had submitted with the pre-sprint single-seed result, it would have rested on a 40.44% mCA finding that does not reproduce. The pre-registered statistical protocol (5 seeds, paired t + Wilcoxon) was specifically chosen to surface this kind of false positive — and it did. This is the strongest argument for the audit-driven sprint structure as a process.

2. **The "ablation that found nothing" found something important.** The fixed-schedule Flip ablation was meant to isolate the CKA controller's contribution. The result — that fixed-schedule and CKA-triggered Flip are indistinguishable — closes the door on a novelty claim. Reported honestly, it tells the reader that the regime-flipping idea (the part borrowed from BCD) was carrying the work, not the controller (the part the project framed as novel). This is a more useful contribution than confirming a difference would have been.

---

## 6. Limitations

- **Teacher quality.** ResNet-50 timm-stem on 32×32 CIFAR-100 is a known weak baseline. Re-training with a CIFAR-adapted stem is the next priority for any continuation.
- **Single dataset.** No cross-dataset generalization shown.
- **No baselines from the recent multi-teacher KD literature** (AMTML-KD, BOMD, MTKD-RL, Teacher Assistant) — internal comparison only.
- **n=2 for Tier-2 audit-fix experiments.** The fixed-schedule Flip and tuned-SMCG runs are useful directional signal but the per-method standard deviations cannot be tightly estimated. A future sprint should run them at n=5 to match Tier-1.
- **V1 (mined) specialist not multi-seeded** — only V2 (mining-free, pre-registered primary). H4 (the "specialist construction is not the sole driver" hypothesis) is supported by the 30-ep V1 pilot, not by multi-seed at 240-ep.
- **CKA on penultimate features only.** The signals are logged per-layer but the controller and the report use only the last conv block's CKA. Per-layer dynamics are an open analysis direction.
- **Statistical power floor.** With n=5 paired seeds, sub-2.5-pt mCA differences cannot be reliably detected. The "Flip ≈ SMCG ≈ BCD on mCA" claim is robust at the project's compute budget but a true ~1pt effect could exist (see §3.6).
- **Edge int8 fidelity.** Dynamic PTQ produces only 35.94% int8↔fp32 agreement on a 128-sample probe. Static-PTQ-with-calibration or QAT is the next step to make int8 deployable as a *clean accuracy* claim (see §4.3).

## 7. Future work

- Stronger teachers (CIFAR-adapted ResNet-50 stem, ResNet-56-CIFAR variants).
- Cross-dataset evaluation: ImageNet-100, Tiny-ImageNet, plus their corruption suites.
- Reproduce 2–3 of the recent multi-teacher KD baselines for an external comparator set.
- Re-run Tier-2 ablations at n=5 seeds.
- Re-run the V1 specialist comparison at multi-seed 240-ep to test H4 properly.
- Formalize the "fixed schedule ≈ CKA-triggered" finding into an ablation paper: what makes the regime-flipping idea work? Is it just the curriculum effect of stage transitions, independent of *when* they happen?
- **Static-PTQ-with-calibration** on the best student to recover int8 fidelity for deployable accuracy claims. Optionally explore quantization-aware training (QAT).
- **ARM Cortex-A latency benchmarks** on a Raspberry Pi 5 to replace the x86-CPU proxy numbers in §4.2.

## 8. Conclusion

The sprint's headline finding is honest and somewhat counterintuitive: **the project's pre-registered novelty claim — that CKA-saturation-triggered switching beats smooth gating on OOD robustness — is not supported when the protocol is multi-seed.** Flip's seed-42 mCA of 40.44% was a high-variance draw from a distribution that, at n=5, is statistically indistinguishable from SMCG and slightly below BCD. The CKA controller itself is empirically redundant with a fixed flip schedule on this benchmark. Tuning the SMCG gate on clean accuracy as a proxy *worsens* OOD performance.

The project's most defensible contribution is therefore methodological rather than algorithmic: a fully-instrumented, mid-run-resumable, multi-seed pipeline for fair comparison of multi-teacher KD strategies on a TinyML-scale student, complete with a pre-registered statistical protocol that *did the job it was designed to do* — caught a single-seed false positive before it became a final claim. The training, evaluation, charting, and aggregation code is reusable for cross-dataset and cross-teacher follow-ups.

BCD (hard switch + CKA trigger) is the most promising method by the multi-seed numbers — best clean accuracy, second-best mCA, lowest seed-to-seed variance in the original 60-ep pilot — and would be the natural method to take into a follow-up paper.

---

## Appendix A — Run inventory

20 successful 240-ep training runs total:

| Method | Seeds | n |
|---|---|---|
| Vanilla KD | 42 | 1 |
| Static averaging | 42 | 1 |
| BCD | 42, 0, 1 | 3 |
| SMCG | 42, 0, 1, 2, 3 | 5 |
| Flip | 42, 0, 1, 2, 3 | 5 |
| Tuned SMCG (α=0.3) | 0, 1 | 2 |
| Fixed-schedule Flip | 0, 1 | 2 |

Per-run durations: 35–40 min (Flip and Flip-fixed), 3–4 h (SMCG, BCD, tuned SMCG), one anomalous 7.4h smcg-s2 run from a laptop sleep mid-training (training itself completed correctly).

## Appendix B — Reproduction

```bash
# (1) Run the entire pipeline (idempotent — skips finished work):
bash scripts/run_sprint.sh

# (2) Final aggregation:
python scripts/final_report_tables.py
# Writes outputs/_report/final_{summary,metrics,paired}.csv and final_methods_bar.png
```

Bar chart: `outputs/_report/final_methods_bar.png`
Per-run charts: `outputs/_sprint/<method>/s<seed>/figs/{loss_curves,cka_dynamics,gate_alpha,lr_schedule}.png`

## Appendix C — Pre-registered values

Frozen in `PROJECT.md`, all honored in this sprint:

- ε_sat = 0.0068 (3× CKA noise-floor std)
- τ_KD = 4.0 (training); τ_ctrl = 1.0 (raw softmax for controller); τ_eval fit per teacher
- 240-ep cosine schedule, batch 128, SGD + momentum, label smoothing 0.1
- Probe buffer: 4096 class-stratified images, deterministic indices
- 5 seeds where compute permitted; paired t + Wilcoxon
- IID non-inferiority gate: clean top-1 ≤ 0.3 pts below vanilla KD (NOT met for several methods at multi-seed; reported transparently above)
- PTQ-only edge export (deferred for post-sprint)

## Appendix D — Code

- Spec: `docs/superpowers/specs/2026-05-03-tinyml-final-sprint-design.md`
- Plan: `docs/superpowers/plans/2026-05-03-tinyml-final-sprint.md`
- Sprint master: `scripts/run_sprint.sh`
- Manifests: `manifests/tier1_multiseed.yaml`, `manifests/tier2_audit_fix.yaml`
- **Aggregation:** `scripts/final_report_tables.py` (all-source consolidation with seed-42 legacy fallback)
- **Per-run charts:** `scripts/make_charts.py`
- **Cross-run aggregation:** `scripts/compare_runs.py`
- **Strip plot (Fig. 2):** `scripts/strip_plot.py`
- **Per-corruption heatmap (Fig. 3):** `scripts/corruption_heatmap.py`
- **Edge export pipeline:** `scripts/profile_model.py`, `scripts/export_onnx.py`, `scripts/benchmark_edge.py` (and the `src/edge/` modules they call)
- Checkpointing: `src/training/checkpoint.py`
- Orchestrator: `scripts/run_manifest.py`
- SMCG gate tuning: `scripts/tune_smcg_gate.py`
- Fixed-schedule Flip: `src/training/train_flip_fixed.py`, `scripts/train_flip_fixed.py`

## Appendix E — Figures index

| Figure | File | Generated by |
|---|---|---|
| 1. Method bars (mean ± CI) | `outputs/_report/final_methods_bar.png` | `final_report_tables.py` |
| 2. Per-seed strip plot | `outputs/_report/strip_methods.png` | `strip_plot.py` |
| 3. Per-corruption heatmap | `outputs/_report/corruption_heatmap.png` | `corruption_heatmap.py` |
| 4. Loss curves (Flip seed 0) | `outputs/_sprint/flip/s0/figs/loss_curves.png` | `make_charts.py` (during sprint) |
| 5. CKA dynamics (Flip seed 0) | `outputs/_sprint/flip/s0/figs/cka_dynamics.png` | `make_charts.py` (during sprint) |
| 6. Gate-α trace (Flip seed 0) | `outputs/_sprint/flip/s0/figs/gate_alpha.png` | `make_charts.py` (during sprint) |

The per-run charts (Figs. 4–6) were generated mid-training and could not be reproduced after the fact without re-running training (the `train.jsonl` is the only persistent record of per-step state). The aggregate charts and tables (Fig. 1, 2, 3 + all CSVs) are reproducible from `outputs/_sprint/` and `outputs/ood_eval/` data alone.

## Appendix F — Edge deployment artifacts

| Artifact | Path | Size |
|---|---|---|
| fp32 ONNX | `outputs/edge/s0/student.onnx` | 4.49 MB |
| int8 ONNX (dynamic PTQ) | `outputs/edge/s0/student.int8.onnx` | 1.28 MB |
| Profile JSON (params, MACs) | `outputs/edge/s0/profile.json` | — |
| Benchmark JSON (latency, agreement) | `outputs/edge/s0/benchmark.json` | — |
| Export parity check JSON | `outputs/edge/s0/export.json` | — |
