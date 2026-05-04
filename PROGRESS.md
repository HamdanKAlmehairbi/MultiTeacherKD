# Sprint Progress

## Autonomous run launched 2026-05-03 04:10:46

The full pipeline is running in `bash scripts/run_sprint.sh` (background, master log at `outputs/sprint_master.log`).

## What's running, in order

1. **Tier-1 manifest** (`manifests/tier1_multiseed.yaml`) — 10 runs at 240-epochs each on V2 specialist:
   - Flip × 4 seeds (0, 1, 2, 3) — headline
   - SMCG × 4 seeds — head-to-head comparator
   - BCD × 2 seeds — clean-accuracy claim
   - Vanilla and Static reuse existing seed=42 only
   - **Estimated wall:** 10 × ~6h = ~60h

2. **SMCG offline tuning** (`scripts/tune_smcg_gate.py`)
   - Grid-searches init_alpha ∈ {0.10, 0.20, 0.30, 0.40, 0.50}
   - Writes `outputs/_smcg_tune/gate_init.pt` and `tune.jsonl`
   - **Wall:** ~30 min

3. **Tier-2 manifest** (`manifests/tier2_audit_fix.yaml`) — 4 runs at 240-epochs:
   - Tuned-SMCG × 2 seeds (with the alpha from step 2)
   - Fixed-schedule Flip × 2 seeds (no CKA trigger, flips at epochs 80 and 160)
   - **Wall:** 4 × ~6h = ~24h

4. **OOD eval** on every completed run (CIFAR-100-C, 19 corruptions × 5 severities) — writes `<run_dir>/ood_eval.json`. **Wall:** ~3h total.

5. **Per-run charts** — loss curves, CKA dynamics, gate-α traces — into each run's `figs/` subdir.

6. **Aggregate tables/charts** — `outputs/_report/{tier1,tier2}_{metrics,paired,summary}.csv` and bar charts.

**Total ETA:** ~90h (roughly 3.5–4 days). Sprint should finish around **2026-05-06 evening to 2026-05-07 morning**, leaving Day 5 for report.

## What to do if you check on it

- **See current job:** `tail -20 outputs/manifest_runs.log`
- **See sprint phases:** `tail -40 outputs/sprint_master.log`
- **Watch a run live:** `tail -f outputs/_sprint/flip/s0/train.jsonl | grep loss_total`
- **Check GPU is being used:** `nvidia-smi` (or check Task Manager)

## What to do if the laptop reboots

Re-launch the sprint:

```bash
cd "C:/Users/Hamda/OneDrive/Documents/4 - TinyML"
bash scripts/run_sprint.sh
```

The orchestrator skips finished jobs (those with `student.pt`) and auto-resumes partial jobs (those with `student.pt.ckpt` but no `student.pt`). Mid-epoch state is lost but at most 20 epochs (~30min) of work — checkpointing fires every 20 epochs.

## What if a single run fails

The orchestrator continues to the next job (no `--stop-on-fail`). The failed job leaves no `student.pt`. To retry, re-run `bash scripts/run_sprint.sh` after fixing whatever caused the failure.

## What's complete (built today, before launch)

- Mid-epoch checkpointing in all 5 training loops + 5 driver scripts (Phase 1)
- Experiment orchestrator (Phase 2)
- Per-run + cross-run chart pipelines (Phase 3)
- SMCG offline tuner (Phase 4)
- Fixed-schedule Flip variant (Phase 6.1)
- All tested with smoke runs

## Methodology audit summary (already addressed in spec)

Critical gaps identified and how the sprint addresses each:

- **A1 — Single-seed Flip headline:** fixed by Tier-1 (4 new Flip seeds at 240-ep)
- **A2 — Un-tuned SMCG comparison:** fixed by Tier-2 tuned-SMCG runs after offline gate tuning
- **A3 — Missing fixed-schedule ablation isolating CKA value:** fixed by Tier-2 fixed-schedule Flip
- **A4 — No mid-epoch checkpointing:** fixed by Phase 1 infrastructure
- **A5 — No paired statistical tests:** fixed by `scripts/compare_runs.py` paired-stats CSVs
- **A6 — Weak teachers (T_g 63.15%):** acknowledged in report Limitations
- **A7 — Single dataset:** acknowledged in report Limitations
- **A8 — No Phase-03 competitor reproductions:** acknowledged in report Limitations

## Reports & spec

- Spec: `docs/superpowers/specs/2026-05-03-tinyml-final-sprint-design.md`
- Plan: `docs/superpowers/plans/2026-05-03-tinyml-final-sprint.md`
- Report skeleton (to be populated Day 5): `report/draft.md` (will be created when sprint completes)

## Backlog (decide after sprint finishes)

- **Multi-seed vanilla and static** at 240-ep — currently both have n=1 (seed 42 only); the existing seed-42 OOD eval already covers them. Adding 2 new seeds each (~2.4h compute total) would give n=3 for table symmetry. Cost is small but only worth it if the report's reader specifically expects CI bars on the floor baselines. Decide after sprint completes.
