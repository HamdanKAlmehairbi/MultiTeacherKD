# TinyML Teacher Alternation — Project Master Document

## What This Is

Hard-switched block coordinate descent (BCD) multi-teacher knowledge distillation with Centered Kernel Alignment (CKA) saturation triggers for TinyML-scale students, evaluated under corruption shift.

**One-sentence claim:** a tiny student generalizes better when it alternates between a generalist and specialist teacher via hard switches triggered by feature-alignment saturation, rather than smooth-blending both teachers continuously.

---

## Novelty (Two Angles)

**Angle A — Hard-switched BCD.** Student descends on exactly one teacher's objective at a time. No convex mixture outside warmup. Closest prior art uses continuous adaptive weights (AMTML-KD 2020, BOMD 2024, MTKD-RL 2025). None performs BCD per teacher block.

**Angle B — CKA saturation as switch trigger.** Controller fires when linear CKA between student and active-teacher penultimate features stops improving (distillation exhaustion). No prior work uses CKA as a controller trigger; Wang 2024 (IJCAI) uses it as a loss term; MTKD-RL uses cosine+KL; AAKD 2023 uses student capability.

Both are necessary together. Angle A alone is a framing claim; Angle B alone is a signal claim.

---

## Hypotheses (Pre-Registered, Frozen)

- **H1:** Hard-switched BCD beats vanilla KD and static averaging on OOD accuracy and calibration at equal student size and compute.
- **H2:** Hard switching with CKA triggers beats signal-matched continuous gating (SMCG). **Decisive test for Angle A.**
- **H3:** Gains come from regime changes, not total specialist weight mass. Matched-exposure controls must still win.
- **H4:** V2 (mining-free) specialist must also yield gains; otherwise the controller detects its own mining artifact.
- **H5:** If AMTML-KD/MTKD-RL/BOMD match us at controlled conditions, the contribution is an engineering variant. Pre-registered failure criterion.

---

## Controller Specification

**Primary trigger:** linear CKA on penultimate features, computed on a fixed 4096-image class-stratified probe buffer.

**Corroborating signals:** batch normalized entropy (`u_t`), EMA CE improvement (`p_t`).

**Temperature separation (three distinct scalars, never tied):**
- `τ_KD = 4.0` — training loss (fixed)
- `τ_ctrl = 1.0` — controller signals (raw softmax)
- `τ_eval` — reporting only (fit per teacher via NLL minimization)

**Switch logic:** Switch G→S when: `Δ_CKA_g < ε_sat` AND (`u_t > 0.45` OR `p_t < 0.005`) AND dwell ≥ 2 epochs. Switch S→G when: `Δ_CKA_s < ε_sat` AND dwell ≥ 2 epochs. Joint warmup (not generalist-only) for first N epochs.

**Frozen threshold:** `ε_sat = 0.0068` (from noise-floor pilot: mean 0.0606, std 0.00227, 3× std).

---

## Architecture

- **Student:** MobileNetV3-Small 0.75× (1.12M params, 1.57M MACs, 4.4 MB fp32 / 1.25 MB int8)
- **Generalist T_g:** ResNet-50 (25.6M params, trained 200ep on CIFAR-100, 63.15% top-1)
- **Specialist V1:** DenseNet-121, 30ep from T_g init, hard-sample mined (60.68%)
- **Specialist V2:** DenseNet-121, 30ep from T_g init, heavy-aug mining-free (63.74%)

---

## Benchmarking Protocol

**Datasets:** CIFAR-100 → CIFAR-100-C (19 corruptions × 5 severities). ImageNet-100 promoted to primary for paper; Tiny-ImageNet as secondary.

**Baselines (all share same teacher pair, cache, augmentation, compute):**
1. Vanilla KD (T_g only, cached logits)
2. Static averaging (fixed 50/50)
3. **SMCG** — signal-matched continuous gating, same CKA/entropy/plateau signals but smooth learned sigmoid. Decisive comparator for H2.

**Metrics:** clean top-1, mean corruption accuracy (mCA), ECE, NLL, training stability (loss/grad variance, transition count), edge metrics (params, MACs, ARM latency).

**Pre-registered primary metric:** mCA on CIFAR-100-C, 5 seeds, MobileNetV3-Small 0.75× with V2 specialist.

**IID non-inferiority gate:** clean top-1 must not drop > 0.3 pts vs vanilla KD.

**Statistical protocol:** 5 seeds everywhere. Paired t-test; Wilcoxon backup.

**Headline experiment:** 4 methods × 5 seeds × 2 specialists × 240 epochs = 40 runs. HPC-Content/ bundle ready for MBZUAI CSCC/CIAI A100 cluster.

---

## Pilot Results (30-ep, single seed, directional only)

| Specialist | Method | Clean | mCA (OOD) |
|---|---|---|---|
| V1 (mined) | **BCD (ours)** | 43.95% | 34.03% |
| V1 | SMCG | 41.99% | **34.47%** |
| V1 | Static avg | 44.50% | 33.80% |
| V1 | Vanilla KD | 45.00% | 33.08% |
| V2 (mining-free) | **BCD (ours)** | 45.11% | 33.20% |
| V2 | SMCG | 42.69% | **34.21%** |
| V2 | Static avg | **45.57%** | 33.75% |
| V2 | Vanilla KD | 43.95% | 32.75% |

**Run-to-run noise:** ~1 pt (vanilla KD T_g reproduced at 43.95% and 45.00% on identical config).

**Signal:** SMCG narrowly wins OOD across both specialists. BCD wins clean over vanilla KD. Gap at V1 (0.44 mCA) approaches noise floor. Full-schedule multi-seed needed to resolve.

**Controller behavior:** 9 transitions with hysteresis intact, 0 hard-switch invariant violations in 11,700 steps. Shadow entropy/plateau trigger agrees poorly with CKA trigger (1 shadow vs 9 real transitions).

---

## Resolved Audit Concerns

| Concern | Resolution |
|---|---|
| Soft 0.8/0.2 mix defeats "hard switch" claim | Removed. `α ∈ {0,1}` outside warmup. |
| No signal-matched comparator tests Angle A | SMCG is first-class baseline with learned sigmoid. |
| Specialist co-designed with controller (mining bias) | V1 (mined) + V2 (mining-free) both required; H4 on V2. |
| Calibration temp biasing controller | Three-way temp separation enforced. |
| Generalist-only warmup bakes curriculum | Joint warmup. |
| ImageNet-100 as stretch only | Promoted to primary. |
| 3 seeds on Tiny-ImageNet | 5 seeds everywhere. |
| No IID non-inferiority gate | 0.3 pt gate pre-registered. |

**Single most dangerous assumption:** CKA saturation is a sharp signal on the probe buffer. Validated by noise-floor pilot (ε_sat = 3× probe std = 0.0068).

**Residual risks (accepted, monitored):** hard switch may cause grad-norm shocks at transitions; CKA and entropy triggers may produce similar patterns (shadow-mode comparison); MTKD-RL/BOMD reproductions may underperform their papers.

---

## Decision Log

| ID | Decision | Why |
|---|---|---|
| D-001 | Hard switch α ∈ {0,1} | Preserves Angle A |
| D-002 | Three-way temperature separation | Prevents calibration-bias in controller |
| D-003 | V1 + V2 specialists required | Fairness (H4) |
| D-004 | SMCG is first-class baseline | Decisive Angle A test |
| D-005 | 5 seeds + 0.3 pt IID gate | Statistical rigor |
| D-006 | Joint warmup | Removes curriculum confound |
| D-007 | ImageNet-100 primary | Reviewer expectation |
| D-008 | PTQ only; QAT deferred | Scope management |
| D-009 | FKD region-level caching, identical across methods | Fair comparison |
| D-010 | Reuse-first code; build only controller | Efficiency |
| D-011 | bf16 AMP + TF32 by default; torch.compile off on Windows | 1.59× measured speedup |
| D-012 | Real teachers: T_g 63.15%, V1 60.68%, V2 63.74% | Trained on 4070 |
| D-013 | ε_sat = 0.0068 frozen from noise-floor pilot | 3× probe std |

---

## Pre-Registration (Frozen Values)

1. **H1–H5** — see §Hypotheses above (FROZEN)
2. **ε_sat = 0.0068** — noise-floor pilot (FROZEN). Other thresholds (u_hi, p_lo, D_min) pending IID sweep.
3. **Matched-exposure** — bucketed post-hoc analysis on specialist weight mass (FROZEN)
4. **Primary metric** — mCA on CIFAR-100-C, 5 seeds, V2 specialist (FROZEN)
5. **IID gate** — clean top-1 ≤ 0.3 pts below vanilla KD (FROZEN)
6. **SMCG gate** — learned sigmoid, tuned on held-out IID split (FROZEN)
7. **Cache strategy** — FKD region-level, identical protocol (FROZEN)
8. **PTQ only for edge export** (FROZEN)
9. **Per-layer CKA + shadow entropy trigger logged** (FROZEN)
10. **Gradient cosine on probe buffer only** (FROZEN)
11. **5 seeds everywhere; paired t-test + Wilcoxon** (FROZEN)

---

## Code Layout

```
src/
├── controller/          # NOVEL: BCD state machine + CKA-saturation trigger
│   ├── state.py         # ControllerState dataclass
│   ├── signals.py       # CKA, entropy, EMA, progress
│   ├── policy.py        # BcdPolicy (hard switch) + ShadowPolicy
│   └── probe_hook.py    # ProbeBufferSet + student feature extraction
├── losses/
│   ├── bcd_kd.py        # NOVEL: hard-switched BCD loss
│   ├── smcg.py          # SmcgGate (learned sigmoid) + smooth loss
│   ├── vanilla_kd.py    # standard KD
│   └── cached_vanilla_kd.py  # cached-logit vanilla + static avg
├── datasets/            # CIFAR-100, cached-logit wrapper, CIFAR-100-C
├── models/student.py    # timm MobileNetV3
├── teachers/loader.py   # timm teacher loading
├── training/            # train loops for BCD, SMCG, vanilla, teacher
├── evaluation/          # calibration, CKA, ECE, metrics
└── edge/                # ONNX export, profile, PTQ, benchmark

scripts/                 # Hydra entrypoints (16 scripts)
configs/                 # Hydra config tree
HPC-Content/             # Self-contained HPC bundle (3 GB, ready to rsync)
```

---

## What's Left

| Task | Status | Estimate |
|---|---|---|
| **Headline run (40 experiments)** | Ready — `HPC-Content/` bundled | ~20h on 4× A100 |
| OOD eval all 40 students | Script ready (`slurm/eval_ood.sh`) | ~1.5h |
| Phase 03 competitors (TA, AMTML-KD, MTKD-RL, BOMD) | Code not written | ~1500 LOC + compute |
| Threshold sweep (u_hi, p_lo, D_min) | Needs headline data first | ~10 runs |
| Edge re-export on final BCD student | Toolchain ready | ~5 min |
| Final paper / report | After results | — |

---

## Papers (22 references)

### Baselines
1. Hinton et al. 2015 — KD loss. https://arxiv.org/abs/1503.02531
2. Mirzadeh et al. 2020 — Teacher Assistant. https://arxiv.org/abs/1902.03393
3. Liu et al. 2020 — AMTML-KD. https://arxiv.org/abs/2103.04062
4. Gou et al. 2023 — Multi-target KD. https://doi.org/10.1007/s11263-023-01792-z

### Novelty threats
5. Gong & Wen 2024 — BOMD (bi-level). https://www.mdpi.com/2079-9292/13/16/3345
6. Yang et al. 2025 — MTKD-RL. https://arxiv.org/abs/2502.18510
7. Xiong et al. 2023 — AAKD (embedded switching). https://doi.org/10.1016/j.sysarc.2023.102912

### Foundations
8. Kornblith et al. 2019 — CKA. https://arxiv.org/abs/1905.00414
9. Wang et al. 2024 — Rethinking CKA in KD. https://www.ijcai.org/proceedings/2024/628

### Mechanism inspiration
10. Panigrahi et al. 2025 — Progressive distillation curriculum. ICLR 2025.
11. Zhou et al. 2024 — GOVERN. https://aclanthology.org/2024.emnlp-industry.120/
12. Sariyildiz et al. 2024 — UNIC. https://arxiv.org/abs/2408.05088
13. Zhao et al. 2025 — BOLD. https://www.ijcai.org/proceedings/2025/272

### Benchmark methodology
14. Stanton et al. 2021 — Does KD work? https://arxiv.org/abs/2106.05945
15. Ojha et al. 2022 — What gets distilled? https://arxiv.org/abs/2205.16004
16. Zhang et al. 2025 — ShiftKD. https://doi.org/10.1016/j.neunet.2025.107838
17. Hendrycks & Dietterich 2019 — Corruption benchmarks. https://arxiv.org/abs/1903.12261

### TinyML comparators (2024–2025)
18. DE-MKD 2024. https://www.mdpi.com/2227-7390/12/11/1672
19. MTAKD 2025. https://www.nature.com/articles/s41598-025-27038-1
20. Medical imaging multi-teacher 2025. https://doi.org/10.1016/j.knosys.2025.113196

### Audit references
21. Shen & Xing 2022 — FKD. https://arxiv.org/abs/2112.01528
22. Shen 2023 — FerKD. https://arxiv.org/abs/2312.17473
