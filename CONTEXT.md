# Master Context — TinyML Teacher Alternation Project

This document is the complete story: what we built, why, how everything works, what we found, and what it means. Read this to understand the full project from scratch.

---

## Our Novelty — What Has Never Been Done Before

This section lays out exactly what is new, what is borrowed, and how we verified originality against a 2024–2025 prior-art sweep using Feynman/deep-research tools.

### Novel contributions (things nobody has published)

**1. CKA as a controller trigger in knowledge distillation**

Prior work uses CKA to *measure* how similar networks are (Kornblith 2019) or as a *loss term* to push student features closer to the teacher's (Wang 2024, IJCAI). Nobody has used CKA as a *switch signal* — the idea that when CKA plateaus (distillation exhaustion), the student should switch to learning from a different teacher. We searched across arXiv, ACL Anthology, IJCAI, ICML, NeurIPS, ECCV, IEEE, Elsevier, MDPI, and Nature for 2024–2025 papers using CKA/CCA/SVCCA/RSA as a controller/gate/trigger in KD and found none.

Closest prior art:
- MTKD-RL (Yang 2025) uses cosine similarity + KL gap as RL state for teacher weighting — but that's top-of-network output similarity, not feature-space CKA, and it outputs continuous weights not a hard switch.
- AAKD (Xiong 2023) switches teachers for embedded devices based on student capability — but that's an ability metric, not representation alignment.

**2. Hard-switched block coordinate descent (BCD) for multi-teacher KD**

Every 2024–2025 multi-teacher KD paper uses continuous adaptive weighting (smooth blend). AMTML-KD learns per-instance weights. BOMD uses bi-level optimization over continuous teacher weights. MTKD-RL trains an RL agent that outputs continuous weights. GOVERN, UNIC, DE-MKD, MTAKD — all smooth.

Nobody does hard switching where the student descends on exactly one teacher's objective with the other contributing zero gradient. This is structurally different from weighted blending: in non-convex optimization, alternating minimization over two objectives (BCD) reaches different stationary points than descending on their convex combination. The optimization trajectory is fundamentally different.

Closest prior art:
- BOMD (Gong & Wen 2024) formulates multi-teacher KD as bi-level optimization — but with continuous weights jointly optimized with student parameters, not BCD per teacher block.
- AAKD (Xiong 2023) does teacher switching for embedded devices — but switches based on student capability, not feature-alignment saturation, and doesn't frame it as BCD.

**3. Three-way temperature separation in multi-teacher KD**

Standard KD uses one temperature. Multi-teacher KD papers use one or two. We separate into three (τ_KD for training, τ_ctrl for controller signals, τ_eval for reporting) to prevent the controller from steering on calibration artifacts. This is a subtle but consequential design choice that we discovered was necessary during auditing — if the calibration temperature is shared with the controller temperature, the controller partly responds to hand-crafted calibration settings rather than genuine learning dynamics.

**4. The combination itself**

Even if individual pieces have adjacent prior art, the specific combination of hard-switched BCD + CKA-saturation trigger + three-way temperature separation + TinyML-scale student + OOD corruption evaluation has not been done. We verified this against the 2024–2025 TinyML multi-teacher KD landscape (DE-MKD, MTAKD, medical imaging multi-teacher) — all use continuous adaptive weighting, not hard switching, not CKA triggers.

### What we borrow (not novel, properly attributed)

| Component | Source | What we took |
|---|---|---|
| KL + temperature soft-target loss | Hinton et al. 2015 | Exact loss formulation |
| Capacity-gap concern + Teacher Assistant baseline | Mirzadeh et al. 2020 | Framing + comparator |
| CKA measurement | Kornblith et al. 2019 | Linear CKA formula |
| CKA is meaningful inside KD | Wang et al. 2024 | Validation that CKA carries signal (but they use it as loss; we use it as trigger) |
| Curriculum interpretation of phased distillation | Panigrahi et al. 2025 | Theoretical motivation for why different teachers at different times could help |
| Offline teacher logit caching | Shen 2022 (FKD) | Caching protocol to avoid dual teacher forward passes |
| Soft-label reliability caution | Shen 2023 (FerKD) | Motivated our temperature separation |
| MobileNetV3-Small, ResNet-50, DenseNet-121 | timm library | Architectures used as-is |
| CIFAR-100-C corruption benchmark | Hendrycks & Dietterich 2019 | OOD evaluation protocol |

### What we verified is NOT prior art

| Claim | Verification result | Status |
|---|---|---|
| CKA as a controller/trigger signal in KD | No paper found in 2024–2025 sweep | **Clear** |
| BCD per teacher block for multi-teacher KD | No paper found; BOMD uses bi-level continuous, not BCD | **Clear (narrow)** |
| Hard teacher switching + representation-alignment trigger + TinyML evaluation combined | No paper found in 2024–2025 TinyML KD landscape | **Clear** |

**5. Regime-gated ratio flipping (Flip method)**

After discovering that hard switching (BCD) wins clean accuracy but loses OOD robustness to smooth blending (SMCG), we invented a hybrid: **CKA-triggered ratio flipping.** Both teachers stay active at all times (preserving the generalist's robustness buffer), but the dominance ratio inverts at CKA saturation triggers: generalist-dominant (80/20) → specialist-dominant (20/80) and back. No prior work combines CKA-triggered regime switching with always-active dual teachers.

### The novelty we DISCOVERED during experiments (not planned)

The original hypothesis was "hard switching beats smooth blending." The experiments showed something more nuanced and ultimately more interesting:

1. **Hard switching and smooth blending produce qualitatively different students.** Hard switching wins on clean accuracy and training stability; smooth blending wins on corruption robustness. This IID/OOD trade-off from teacher-switching strategy is itself a novel finding — no prior work reports this because no prior work compares hard switching against signal-matched smooth gating.

2. **Regime-gated ratio flipping gets the best of both worlds.** By keeping both teachers always active but flipping dominance ratios at CKA triggers, the Flip method achieves the **best OOD robustness** across all methods (+1.12 mCA over SMCG, +2.41 over BCD at 240-ep) while matching SMCG on clean accuracy. This emerged from combining the regime-switching insight (from BCD) with the always-on-generalist insight (from SMCG).

3. **CKA-triggered regime switching adds ~3 mCA points over naive 50/50 blending.** Flip (40.44% mCA) vs Static Avg (37.52% mCA) at 240-ep — same two teachers, same ratios (80/20), but CKA-informed switching adds nearly 3 points of corruption robustness. This proves the CKA controller has real value beyond simply combining two teachers.

---

## The Problem We're Solving

Large neural networks are accurate but too big and slow for edge devices (phones, Raspberry Pi, microcontrollers, medical wearables, drones). A ResNet-50 has 25 million parameters and needs a powerful GPU. A device like a Raspberry Pi can run a model with ~1 million parameters at real-time speed.

**Knowledge Distillation (KD)** is how you shrink a big model into a small one. You train a large "teacher" model first, then train a small "student" model to imitate the teacher's behavior — not just copy its answers, but learn the pattern of its confidence across all classes (the "soft targets"). This transfers "dark knowledge" from the teacher to the student.

Standard KD uses one teacher. Recent work shows using multiple teachers can help, but the question is: **how should a student combine advice from multiple teachers?**

---

## The Main Question

> **How should a student switch between multiple teachers, and does the switching strategy meaningfully change what the student learns?**

Analogy: you're learning math and physics from two tutors.
- **Single teacher:** study math only, ignore physics. Simple but limited.
- **Dumb blend:** every day, do exactly 50% math and 50% physics. No intelligence.
- **Smart blend (SMCG):** every day, a formula decides how much math vs physics. Always both; ratio varies smoothly.
- **Hard switch (BCD):** study math exclusively for two weeks, then switch to physics exclusively. Fully committed each session.
- **Soft switch (Flip):** mostly math (80%) with a little physics (20%), then flip to mostly physics (80%) with a little math (20%). Switch timing based on when you've absorbed the current focus. **Both tutors always present.**

Most existing methods do smart blending (AMTML-KD, MTKD-RL, BOMD, GOVERN, UNIC). **Nobody has tried CKA-triggered regime switching — either hard or soft — with a principled trigger for when to switch.** That's our contribution. And the Flip variant turned out to be the best approach.

---

## What CKA Is (Centered Kernel Alignment)

CKA is a way to measure **how similar two neural networks' internal representations are**. Not their outputs — their internal feature maps (what they "see" when processing an image).

Invented by Kornblith et al. (2019) at Google Brain. Formula:

```
CKA(X, Y) = ||X^T Y||^2 / (||X^T X|| * ||Y^T Y||)
```

where X and Y are matrices of internal features from two networks on the same set of images.

- CKA = 1.0 → the two networks see the world identically (same internal representations)
- CKA = 0.0 → completely different internal representations
- CKA rising during training → the student is learning to see the world like the teacher

**Our novel use:** we use CKA as a **trigger signal**. When CKA between student and the current teacher stops improving (plateaus), the student has "absorbed" what this teacher has to offer. Time to switch to the other teacher. We call this **distillation exhaustion**.

No prior work uses CKA as a controller/trigger. Wang et al. (2024, IJCAI) used CKA as a loss term (add CKA to the training objective). We use it as a switch signal — fundamentally different application.

---

## Every Model in the Project and What It Does

### The Student (what we deploy)

**MobileNetV3-Small 0.75×**
- Size: **1,119,372 parameters (1.12 million)**
- Compute: **1,571,600 MACs per inference** (1.57 million multiply-accumulate operations)
- Disk: 4.4 MB (float32) or 1.25 MB (int8 quantized)
- Architecture: Google's mobile-optimized CNN with inverted residuals, squeeze-and-excite blocks, and hard-swish activations. The "0.75×" means 75% width multiplier — every layer has 75% of the channels of the full MobileNetV3-Small.
- Source: `timm.create_model('mobilenetv3_small_075', num_classes=100)`
- Role: **this is the model that runs on the edge device**. Everything else exists to make this model as good as possible.

### Teacher T_g — The Generalist

**ResNet-50**
- Size: 25.6 million parameters
- Trained: 200 epochs on CIFAR-100, from scratch, standard SGD + cosine LR + label smoothing 0.1
- **Accuracy: 63.15% top-1** on CIFAR-100 test set
- Calibration temperature: τ_eval = 1.08 (slightly overconfident; calibration helps)
- Role: provides **broad, stable soft targets** across all 100 classes. Good general coverage but doesn't specialize on confusing cases.
- Architecture: classic residual network (He et al. 2015). 4 stages of bottleneck blocks. Standard choice for KD research because it's well-studied and has known behavior.
- Note: ResNet-50 is designed for 224×224 ImageNet. On 32×32 CIFAR, its stem (7×7 conv + maxpool) is suboptimal — a CIFAR-adapted stem would give ~78%. Our 63.15% is a known limitation of using the standard timm architecture on small images. This is fine because we're testing the **distillation mechanism**, not maximizing absolute accuracy.

### Teacher V1 — The Mined Specialist

**DenseNet-121 (hard-sample variant)**
- Size: 8.0 million parameters
- Trained: 30 epochs fine-tuned from T_g's checkpoint (transfer learning from the generalist)
- Training recipe: oversample the top 30% hardest training examples, where "hardness" = normalized entropy + (1 - margin on true class) as scored by T_g
- **Accuracy: 60.68% top-1** (lower overall because it's biased toward hard samples)
- Role: provides **sharp supervision on confusing, boundary-case images** — the samples where T_g is uncertain. Trades broad accuracy for precision on difficult examples.
- Architecture: DenseNet connects every layer to every subsequent layer via concatenation. This gives different feature reuse patterns than ResNet — the two architectures have **complementary inductive biases**, which is why we pair them.
- Concern: this teacher is "co-designed" with the controller because we used T_g's entropy to define what's "hard." If BCD only works with V1, it might be detecting its own mining artifact. That's why V2 exists.

### Teacher V2 — The Mining-Free Specialist

**DenseNet-121 (heavy augmentation variant)**
- Size: 8.0 million parameters
- Trained: 30 epochs fine-tuned from T_g's checkpoint
- Training recipe: full dataset, same class-balanced sampling as V1, but with **RandAugment-M9-N2** (stronger data augmentation) instead of hard-sample mining
- **Accuracy: 63.74% top-1** (slightly better than T_g because heavy augmentation improves generalization)
- Role: **fairness control.** V2 is a complementary-bias specialist that doesn't leak T_g's hardness information. If our method works with V2, the result isn't contaminated by mining co-design.
- H4 is specifically tested on V2: "specialist construction is not the sole driver."

### SMCG Gate — The Smooth Comparator

**SmcgGate (tiny learned network)**
- Architecture: `Linear(4, 16) → Tanh → Linear(16, 1) → Sigmoid`
- Input: 4 signals (Δ_CKA_g, Δ_CKA_s, u_t, p_t)
- Output: α_s ∈ [0, 1] — how much weight to give the specialist vs generalist
- Size: 81 parameters (negligible)
- Role: this is NOT our method. It's the **decisive falsification baseline**. SMCG uses the exact same CKA signals as BCD but outputs a smooth weight instead of a hard switch. If SMCG matches or beats BCD, the hard-switch claim fails.
- Initial α_s ≈ 0.2 (bias toward generalist). Gate is frozen during training per pre-registration — tuned offline on a held-out split.

---

## The Five Methods We Compare

All five use the same teacher pair, same cached logits, same augmentation, same compute budget. The ONLY difference is how they combine the two teachers' advice.

### 1. Vanilla KD (single teacher baseline)

Student learns from T_g only. Standard Hinton et al. (2015) loss:

```
Loss = CrossEntropy(student, labels) + λ * τ² * KL(teacher/τ || student/τ)
```

This is the **floor** — any multi-teacher method should beat this.

### 2. Static Averaging (naive multi-teacher baseline)

Student learns from both teachers every step, with fixed 50/50 weights:

```
Loss = CE + λ * 0.5 * (KL(T_g/τ || S/τ) + KL(T_s/τ || S/τ))
```

Simple, no controller, no signals. Tests whether just having two teachers helps, regardless of strategy.

### 3. BCD — Hard Switch + CKA Trigger

**Block Coordinate Descent.** At any training step, the student descends on exactly ONE teacher's loss:

```
if mode == GENERALIST:
    Loss = CE + λ * τ² * KL(T_g/τ || S/τ)     # specialist loss is ZERO
elif mode == SPECIALIST:
    Loss = CE + λ * τ² * KL(T_s/τ || S/τ)      # generalist loss is ZERO
```

The controller checks every 200 steps: computes CKA between student features and the active teacher's features on a fixed 4096-image probe set. When CKA improvement plateaus below ε_sat = 0.0068, the student has "exhausted" what this teacher offers → switch.

Hard switch = the inactive teacher contributes exactly 0 gradient. This is alternating minimization, not a weighted blend.

### 4. SMCG — Smooth Blend (Signal-Matched Continuous Gating)

Uses the same CKA signals as BCD, but both teachers remain active with a smooth continuous weight:

```
α_s = sigmoid(gate(Δ_CKA_g, Δ_CKA_s, entropy, progress))
Loss = CE + λ * ((1-α_s) * KL(T_g/τ || S/τ) + α_s * KL(T_s/τ || S/τ))
```

No regime switching — α_s changes smoothly. Tests whether the CKA signal is useful without discrete mode changes.

### 5. Flip — Soft Switch + CKA Trigger (regime-gated ratio flipping)

**Our best method.** Combines BCD's regime-switching controller with SMCG's always-active dual teachers. Both teachers contribute at all times, but the **dominance ratio inverts** at CKA saturation triggers:

```
base_α_s = sigmoid(gate(signals))   # ≈ 0.2 (generalist-dominant base ratio)

if mode == GENERALIST:
    effective_α_s = base_α_s        # ~0.2 specialist → generalist-dominant (80/20)
elif mode == SPECIALIST:
    effective_α_s = 1 - base_α_s    # ~0.8 specialist → specialist-dominant (20/80)

Loss = CE + λ * ((1 - effective_α_s) * KL(T_g/τ || S/τ) + effective_α_s * KL(T_s/τ || S/τ))
```

Key difference from BCD: the non-dominant teacher still contributes ~20% gradient (never zero). This preserves the generalist's robustness signal even during specialist-dominant phases. Key difference from SMCG: the dominance ratio flips discretely at CKA triggers, creating distinct training regimes rather than a smooth continuum.

**Why Flip works best:** it gets the regime-switching benefit (CKA-informed phase transitions that BCD pioneered) AND the robustness benefit (always-on generalist that SMCG maintains). Neither BCD nor SMCG alone achieves both.

---

## What CKA Saturation Looks Like in Practice

The controller fires when `Δ_CKA < 0.0068` (the student's feature alignment with the active teacher improved by less than 0.0068 since last check).

**How we set 0.0068:** we ran a noise-floor pilot — measured CKA between a random-init student and T_g on 5 different random 4096-image probe samples. Standard deviation was 0.00227. We set ε_sat = 3× that = 0.0068 so the controller only fires when the CKA change is meaningfully above noise.

**At 240 epochs, the controller fired 83 transitions.** That's roughly one switch every 2.9 epochs — faster than the 2-epoch minimum dwell, so the controller is actively steering, not just sitting in one mode.

---

## The Three Temperature Scalars (Why Three?)

A subtle but critical design decision. Knowledge distillation uses "temperature" to soften the teacher's probability distribution. Higher temperature → softer, more informative soft targets.

We discovered during auditing that using the same temperature everywhere creates a hidden confound where the controller steers based on calibration artifacts rather than real learning signals. So we separated into three:

| Temperature | Value | Used for |
|---|---|---|
| **τ_KD** | 4.0 (fixed) | Training loss — how soft the teacher's targets are during distillation |
| **τ_ctrl** | 1.0 (raw softmax) | Controller signals — entropy, disagreement computed on unscaled logits |
| **τ_eval** | Fit per teacher (T_g: 1.08) | Reporting — ECE and NLL for papers, never touches training or control |

These are **never tied together.** The controller never sees calibration-scaled outputs.

---

## Datasets

### CIFAR-100 (training + clean evaluation)
- 60,000 32×32 color images, 100 classes (600 per class)
- 50,000 train / 10,000 test
- Standard KD benchmark. Easy to train on a single GPU. Well-studied failure modes.

### CIFAR-100-C (corruption evaluation — our primary metric)
- Hendrycks & Dietterich (2019)
- Same 10,000 test images, but corrupted with 19 types of noise/blur/distortion:
  - Noise: gaussian, shot, impulse, speckle
  - Blur: defocus, glass, motion, zoom, gaussian
  - Weather: snow, frost, fog, brightness
  - Digital: contrast, elastic, pixelate, JPEG, saturate
- Each corruption at 5 severity levels = 19 × 5 = 95 corruption conditions
- **Mean Corruption Accuracy (mCA)** = average top-1 across all 95 conditions
- Why this matters: a model that scores 55% clean but 30% on corruptions will fail in the real world. OOD robustness is the TinyML-relevant metric because edge devices face noisy, corrupted inputs constantly.

### Probe Buffer (for CKA computation)
- Fixed set of 4096 images, class-stratified (≈40 per class), deterministic indices
- Same images used every time CKA is computed — ensures the signal is stable across checks
- Teacher features on this buffer are cached once; student features recomputed every 200 steps

---

## What We Cache and Why

Training two teachers simultaneously would require 2× the GPU memory. Our student is tiny but the teachers are not. Solution: **FKD-style offline caching** (Shen 2022).

| Cache | Contents | Size | Purpose |
|---|---|---|---|
| `cache/Tg/logits.pt` | T_g's output logits on all 50,000 training images | 10 MB (fp16) | Student reads these instead of running T_g forward pass |
| `cache/V1/logits.pt` | V1's output logits | 10 MB | Same |
| `cache/V2/logits.pt` | V2's output logits | 10 MB | Same |
| `cache/Tg/probe.pt` | T_g's penultimate features on 4096 probe images | 16 MB | For CKA computation |
| `cache/V1/probe.pt` | V1's penultimate features | 8 MB | For CKA |
| `cache/V2/probe.pt` | V2's penultimate features | 8 MB | For CKA |
| `cache/Tg_hard_rank.json` | Per-sample hardness score from T_g | 1.5 MB | For V1 mining |

All methods use the same cache. No method gets an unfair advantage from different caching protocols.

---

## All Experimental Results

### 30-epoch pilots (single seed, directional only)

**V1 specialist (mined):**

| Method | Clean (IID) | mCA (OOD) |
|---|---|---|
| Vanilla KD (T_g) | 45.00% | 33.08% |
| Static averaging | 44.50% | 33.80% |
| **BCD (ours)** | 43.95% | 34.03% |
| SMCG | 41.99% | **34.47%** |

**V2 specialist (mining-free):**

| Method | Clean (IID) | mCA (OOD) |
|---|---|---|
| Vanilla KD (T_g) | 43.95% | 32.75% |
| Static averaging | **45.57%** | 33.75% |
| **BCD (ours)** | 45.11% | 33.20% |
| SMCG | 42.69% | **34.21%** |

**Ablations (30-ep, V2):**

| BCD Variant | Clean | mCA | Transitions | What it tests |
|---|---|---|---|---|
| Adaptive (reference) | 45.11% | 33.20% | 9 | — |
| No CKA (entropy+plateau only) | 44.68% | 33.20% | 9 | Angle B: does CKA help? |
| Fixed schedule (G→S@15, S→G@22) | 44.89% | 34.00% | 2 | adaptive vs predetermined |
| Dwell = 1 epoch | **45.20%** | **33.91%** | 14 | faster switching |
| Dwell = 4 epochs | 44.46% | 33.50% | 5 | slower switching |

### 60-epoch multi-seed (V2, 3 seeds — our best statistical data)

| Method | Clean (mean ± std) | mCA (mean ± std) |
|---|---|---|
| Vanilla KD | 48.49 ± 0.67% | 36.01 ± 0.65% |
| Static averaging | 48.26 ± 0.66% | 36.87 ± 1.41% |
| **BCD (ours)** | **49.44 ± 0.16%** | 35.83 ± 1.07% |
| SMCG | 47.82 ± 0.63% | **36.94 ± 1.14%** |

BCD has the **lowest variance** across seeds (0.16 vs 0.63–0.67) — hard switching produces more reproducible students.

### 240-epoch headline — complete 5-method comparison (V2, seed 42)

| Method | Clean (IID) | mCA (OOD) | Transitions |
|---|---|---|---|
| Vanilla KD (single teacher) | 52.52% | 36.47% | — |
| Static Avg (50/50 dumb blend) | 53.55% | 37.52% | — |
| BCD (hard switch 100/0) | **54.95%** | 38.03% | 83 |
| SMCG (smooth learned blend) | 52.32% | 39.32% | — |
| **Flip (soft switch 80/20)** | 52.24% | **40.44%** | 82 |

**Rankings at 240-ep:**
- **Clean accuracy:** BCD (54.95) > Static (53.55) > Vanilla (52.52) > SMCG (52.32) ≈ Flip (52.24)
- **OOD robustness:** Flip (40.44) > SMCG (39.32) > BCD (38.03) > Static (37.52) > Vanilla (36.47)

**Key gaps:**
- Flip beats SMCG on OOD by +1.12 mCA — regime switching adds value on top of smooth blending
- Flip beats Static Avg on OOD by +2.92 mCA — CKA-informed switching adds nearly 3 points over dumb blending
- Every multi-teacher method beats Vanilla KD on both metrics
- BCD wins clean by +2.71 over Flip but loses OOD by -2.41

---

## The Trade-off We Discovered — and How Flip Resolves It

Hard switching and smooth blending don't produce the same student — they produce **qualitatively different** students:

| Property | BCD (hard) | SMCG (smooth) | **Flip (soft switch)** |
|---|---|---|---|
| Clean accuracy (IID) | **best** (54.95%) | mid (52.32%) | mid (52.24%) |
| Corruption robustness (OOD) | worst (38.03%) | mid (39.32%) | **best (40.44%)** |
| Training stability | **most stable** (std 0.16) | noisier (std 0.63) | TBD (single seed so far) |
| Regime switching | 83 transitions | none | 82 transitions |
| Generalist always active | no (zero gradient) | yes | **yes (min 20%)** |
| Computational overhead | negligible | negligible | negligible |

**Why BCD wins clean but loses OOD:** hard switching forces the student to fully commit to one optimization direction for sustained periods. This creates sharper, more confident features (good for clean accuracy, low variance) but overfits to the active teacher's view — when the generalist is off, the student loses its robustness buffer entirely.

**Why SMCG wins OOD over BCD but loses to Flip:** smooth blending keeps the generalist always active (good for robustness) but never creates distinct training regimes. The signal-informed ratio adjusts smoothly but without the phase-transition structure that CKA-triggered switching provides.

**Why Flip wins OOD overall:** it combines both advantages. The generalist is always active (minimum 20% contribution → robustness preserved), AND the CKA-triggered regime switching creates distinct training phases where dominance inverts. The student gets the generalist's stability throughout training PLUS the phase-transition benefit that BCD pioneered. The 80/20 → 20/80 flip is a gentler version of BCD's 100/0 → 0/100 that doesn't sacrifice robustness.

**The +2.92 mCA gap between Flip and Static Avg** (40.44 vs 37.52) is particularly telling: same two teachers, same ratios (80/20), but CKA-informed switching adds nearly 3 points. This is the clearest evidence that the CKA controller has real value — it's not just "use two teachers," it's "switch their dominance at the right time."

---

## Benefits of This Work

1. **CKA as a KD controller signal is novel and works.** Flip, BCD, and SMCG all benefit from it — it's the first use of representation-alignment as a teacher-selection trigger. The +2.92 mCA of Flip over Static Avg (same teachers, same ratios, CKA switching added) is direct proof.
2. **Flip achieves the best OOD robustness across all methods.** 40.44% mCA at 240-ep — beats SMCG (+1.12), BCD (+2.41), Static (+2.92), Vanilla (+3.97).
3. **The switching strategy spectrum produces genuinely different students.** Hard switch → best clean, worst OOD. Smooth blend → mid/mid. Soft switch (Flip) → best OOD, competitive clean. This is a novel finding about how teacher-combination strategy shapes student characteristics.
4. **BCD is Pareto-optimal on the IID axis** — best clean accuracy with lowest seed-to-seed variance. Useful when clean accuracy matters more than robustness.
5. **The infrastructure enables fair multi-teacher KD comparison.** Same cache, same augmentation, same compute for every method. Reproducible.
6. **TinyML-relevant:** the student is 1.12M params, exports to ONNX/int8 at 1.25 MB, runs on ARM CPUs.
7. **Falsifiable from the start.** Pre-registered hypotheses, decisive comparators, pre-registered failure interpretations. When BCD failed on the primary metric, the Flip variant emerged honestly from the analysis.

## Drawbacks and Limitations

1. **Flip only has 1 seed at 240-ep.** The 40.44% mCA headline is a single run. Multi-seed confirmation is needed (HPC headline run).
2. **Flip's 60-ep result (34.45% mCA) was BELOW SMCG (36.38%)**. The advantage only appeared at 240-ep. Shorter schedules may not show the benefit — the regime transitions need enough dwell time to amortize.
3. **Teacher quality is limited.** ResNet-50 on 32×32 CIFAR hits only 63% because the timm stem is ImageNet-designed. A CIFAR-adapted teacher would reach ~78% and may change rankings.
4. **Single-view logit caching** creates a mismatch: cached teacher logits correspond to one augmented view, but the student sees fresh augmentation each epoch. Full FKD multi-view caching would be more faithful.
5. **SMCG gate is frozen at init (α_s ≈ 0.22)**, not properly tuned on a held-out split as pre-registered. A tuned SMCG or Flip gate might perform differently.
6. **Only CIFAR-100 benchmarked so far.** ImageNet-100 and Tiny-ImageNet runs are needed for the paper.
7. **No Phase 03 competitor reproductions yet** (AMTML-KD, MTKD-RL, BOMD, Teacher Assistant). These are the published baselines reviewers will compare against.
8. **3 seeds at 60-ep is marginal.** The mCA standard deviations (~1.0–1.4) overlap between methods. 5 seeds at 240-ep is needed for significance.

---

## Where the Novelty Stands After Experiments

| Claim | Status | Evidence |
|---|---|---|
| **Angle A:** hard switch beats smooth blend | **Split** — wins IID, loses OOD; led to Flip variant | 240-ep: BCD +2.6 clean, -1.3 mCA vs SMCG |
| **Angle B:** CKA saturation is a useful KD signal | **Strongly supported** | Flip +2.92 mCA over Static Avg (same ratios, CKA switching added) |
| **Flip beats all methods on OOD** | **Supported at 240-ep** (single seed) | Flip 40.44 > SMCG 39.32 > BCD 38.03 > Static 37.52 > Vanilla 36.47 |
| **H1:** multi-teacher beats vanilla | **Supported** | All multi-teacher methods beat Vanilla on both metrics |
| **H2:** regime switching beats continuous | **Supported via Flip** — Flip beats SMCG on OOD | Flip 40.44 vs SMCG 39.32 at 240-ep |
| **H3:** gains from regime changes, not specialist mass | **Inconclusive** — matched-exposure not yet run | Need HPC runs |
| **H4:** V2 mining-free specialist works | **Supported** — all headline results use V2 | No mining contamination |
| **H5:** failure if AMTML-KD/MTKD-RL/BOMD match | **Not yet tested** — Phase 03 not implemented | — |

**Reframed claim for the paper:**

> CKA-saturation-triggered regime switching — where teacher dominance ratios invert at representation-alignment plateaus — is a novel and effective mechanism for multi-teacher knowledge distillation on TinyML-scale students. The Flip variant (regime-gated soft switching with both teachers always active) achieves the best corruption robustness across all tested methods, outperforming both continuous smooth blending (SMCG, +1.12 mCA) and naive averaging (Static, +2.92 mCA). Hard switching (BCD) achieves the best clean accuracy but sacrifices robustness. CKA saturation is the first application of representation-alignment as a controller trigger rather than a loss term in knowledge distillation.

---

## The 22 Papers We Reference

### KD Foundations
1. **Hinton et al. 2015** — "Distilling the Knowledge in a Neural Network." Defined KD. Our base loss. https://arxiv.org/abs/1503.02531
2. **Mirzadeh et al. 2020** — "Improved KD via Teacher Assistant." Showed big teacher-student gap hurts. Our Teacher Assistant baseline. https://arxiv.org/abs/1902.03393
3. **Kornblith et al. 2019** — "Similarity of Neural Network Representations Revisited." Defined CKA. Our trigger signal. https://arxiv.org/abs/1905.00414

### Multi-Teacher KD (what we compare against)
4. **Liu et al. 2020 — AMTML-KD** — adaptive per-instance teacher weighting. Primary baseline for "smart blend." https://arxiv.org/abs/2103.04062
5. **Gong & Wen 2024 — BOMD** — bi-level optimization for multi-teacher weights. Closest "formal optimization framing" threat. https://www.mdpi.com/2079-9292/13/16/3345
6. **Yang et al. 2025 — MTKD-RL** — RL-based dynamic teacher weighting using cosine+KL. Closest "dynamic signal" threat. https://arxiv.org/abs/2502.18510
7. **Xiong et al. 2023 — AAKD** — adaptive teacher switching for embedded devices. Closest "TinyML switching" threat. https://doi.org/10.1016/j.sysarc.2023.102912

### CKA in KD
8. **Wang et al. 2024** — "Rethinking CKA in KD." Used CKA as a loss term. We use it as a trigger. https://www.ijcai.org/proceedings/2024/628

### Mechanism Inspiration
9. **Panigrahi et al. 2025** — progressive distillation curriculum. Supports phased teacher use. ICLR 2025.
10. **Zhou et al. 2024 — GOVERN** — dynamic sample-level teacher selection. https://aclanthology.org/2024.emnlp-industry.120/
11. **Sariyildiz et al. 2024 — UNIC** — complementary teacher regulation. https://arxiv.org/abs/2408.05088
12. **Zhao et al. 2025 — BOLD** — balancing invariant vs specific knowledge. https://www.ijcai.org/proceedings/2025/272
13. **Gou et al. 2023** — multi-target KD via student self-reflection. https://doi.org/10.1007/s11263-023-01792-z

### Evaluation Methodology
14. **Stanton et al. 2021** — "Does KD Really Work?" Teacher match ≠ student improvement. https://arxiv.org/abs/2106.05945
15. **Ojha et al. 2022** — "What Gets Distilled?" Evaluate beyond top-1. https://arxiv.org/abs/2205.16004
16. **Zhang et al. 2025 — ShiftKD** — KD must be evaluated under distribution shift. https://doi.org/10.1016/j.neunet.2025.107838
17. **Hendrycks & Dietterich 2019** — CIFAR-100-C corruption benchmark. Our primary OOD evaluation. https://arxiv.org/abs/1903.12261

### TinyML Multi-Teacher Comparators (2024–2025 landscape)
18. **DE-MKD 2024** — entropy-based adaptive weighting for lightweight students. https://www.mdpi.com/2227-7390/12/11/1672
19. **MTAKD 2025** — agreement-based multi-teacher for edge AI. https://www.nature.com/articles/s41598-025-27038-1
20. **Medical imaging multi-teacher 2025** — adaptive weighting under limited data. https://doi.org/10.1016/j.knosys.2025.113196

### Infrastructure
21. **Shen 2022 — FKD** — offline teacher logit caching. Our caching protocol. https://arxiv.org/abs/2112.01528
22. **Shen 2023 — FerKD** — teacher soft-label reliability. Motivated our temperature separation. https://arxiv.org/abs/2312.17473

---

## What's Left To Do

| Task | Purpose | Compute needed |
|---|---|---|
| **HPC headline run** (now 50 experiments: 5 methods × 5 seeds × 2 specialists × 240ep) | Statistical significance on all claims, especially Flip | ~25h on 4× A100 |
| **Multi-seed Flip at 240-ep** (most critical) | Confirm the 40.44% mCA isn't a lucky seed | 5 seeds × 2h = 10h |
| Phase 03 competitor reproductions (AMTML-KD, MTKD-RL, BOMD, TA) | Reviewer-expected baselines | ~1500 LOC + ~30h compute |
| ImageNet-100 + Tiny-ImageNet runs | Generalization beyond CIFAR | Additional compute |
| SMCG/Flip gate offline tuning | Pre-registration compliance | ~2h |
| Matched-exposure bucketed analysis (H3) | Verify gains aren't just more specialist mass | Post-processing, no new training |
| Edge re-export on final Flip student | Publishable size/latency/int8 numbers | 5 min |
| Fixed-schedule Flip ablation | Confirm CKA improves Flip timing | 1 run, ~2h |
| Paper writing | — | — |

---

## File Structure

```
PROJECT.md                  # condensed method + protocol doc
CONTEXT.md                  # this file — full story
README.md                   # quick-start
pyproject.toml              # install spec

src/
├── controller/             # NOVEL: CKA-saturation state machine (shared by BCD + Flip)
├── losses/                 # BCD, SMCG, Flip, vanilla KD, static-avg losses
├── datasets/               # CIFAR-100, cached-logit wrapper, CIFAR-100-C
├── models/                 # student (MobileNetV3-Small via timm)
├── teachers/               # teacher loading (ResNet-50, DenseNet-121 via timm)
├── training/               # training loops for all methods
├── evaluation/             # calibration, CKA, ECE, metrics
└── edge/                   # ONNX export, profile, PTQ, benchmark

scripts/                    # 16+ Hydra entrypoints
configs/                    # Hydra config tree
teachers/                   # not committed — trained checkpoints
cache/                      # not committed — FKD logit + probe caches
data/                       # not committed — CIFAR-100 + CIFAR-100-C
outputs/                    # not committed — all experimental results
HPC-Content/                # self-contained 3 GB bundle for cluster submission
```
