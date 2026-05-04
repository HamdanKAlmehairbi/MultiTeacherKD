#!/usr/bin/env bash
# Local overnight chain for 4070. Runs priorities 1-3 sequentially.
# Expected total: ~13 hours. Launch and walk away.
#
# Usage: bash scripts/local_overnight.sh 2>&1 | tee outputs/local_overnight.log

set -u
cd "C:/Users/Hamda/OneDrive/Documents/4 - TinyML"

TG=outputs/teacher/generalist/2026-04-16/00-59-55/teacher.pt
V1=outputs/teacher/specialist_v1/2026-04-16/02-29-46/teacher.pt
V2=outputs/teacher/specialist_v2/2026-04-16/02-04-44/teacher.pt
CG=cache/Tg/logits.pt
CV1=cache/V1/logits.pt
CV2=cache/V2/logits.pt
PG=cache/Tg/probe.pt
PV1=cache/V1/probe.pt
PV2=cache/V2/probe.pt

mkdir -p outputs

echo "============================================"
echo "LOCAL OVERNIGHT — start: $(date)"
echo "============================================"

# ──────────────────────────────────────────────────
# PRIORITY 1: Finish 3-seed x 60-ep V2 set (~6.5h)
# Seed 42 already done for all 4 methods.
# Seed 43: BCD done. Need SMCG, vanilla, static.
# Seed 44: need all 4.
# ──────────────────────────────────────────────────

echo ""
echo "=== P1: 3-seed x 60-ep V2 set ==="

# seed 43 remaining
echo "[P1] SMCG V2 seed=43 60ep — $(date)"
python scripts/train_smcg.py +experiment=real_pilot_60 \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
  +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
  seed=43 2>&1 | tail -2

echo "[P1] Vanilla KD seed=43 60ep — $(date)"
python scripts/train_cached_vanilla.py +experiment=real_pilot_60 \
  +cache_g=$CG +cache_s=$CV2 distill.which_teacher=g \
  seed=43 2>&1 | tail -2

echo "[P1] Static-avg V2 seed=43 60ep — $(date)"
python scripts/train_static_avg.py +experiment=real_pilot_60 \
  +cache_g=$CG +cache_s=$CV2 \
  seed=43 2>&1 | tail -2

# seed 44 all 4 methods
for SEED in 44; do
  echo "[P1] BCD V2 seed=$SEED 60ep — $(date)"
  python scripts/train_bcd.py +experiment=real_pilot_60 \
    +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
    +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
    seed=$SEED 2>&1 | tail -2

  echo "[P1] SMCG V2 seed=$SEED 60ep — $(date)"
  python scripts/train_smcg.py +experiment=real_pilot_60 \
    +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
    +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
    seed=$SEED 2>&1 | tail -2

  echo "[P1] Vanilla KD seed=$SEED 60ep — $(date)"
  python scripts/train_cached_vanilla.py +experiment=real_pilot_60 \
    +cache_g=$CG +cache_s=$CV2 distill.which_teacher=g \
    seed=$SEED 2>&1 | tail -2

  echo "[P1] Static-avg V2 seed=$SEED 60ep — $(date)"
  python scripts/train_static_avg.py +experiment=real_pilot_60 \
    +cache_g=$CG +cache_s=$CV2 \
    seed=$SEED 2>&1 | tail -2
done

echo "[P1] DONE — $(date)"

# ──────────────────────────────────────────────────
# PRIORITY 2: 240-ep BCD vs SMCG head-to-head (~4h)
# Full schedule, single seed, V2 specialist.
# ──────────────────────────────────────────────────

echo ""
echo "=== P2: 240-ep headline BCD vs SMCG ==="

echo "[P2] BCD V2 seed=42 240ep — $(date)"
python scripts/train_bcd.py +experiment=headline \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
  +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
  seed=42 2>&1 | tail -3

echo "[P2] SMCG V2 seed=42 240ep — $(date)"
python scripts/train_smcg.py +experiment=headline \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
  +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
  seed=42 2>&1 | tail -3

echo "[P2] DONE — $(date)"

# ──────────────────────────────────────────────────
# PRIORITY 3: Ablations at 30-ep pilot (~2h)
# ──────────────────────────────────────────────────

echo ""
echo "=== P3: Controller ablations ==="

# Ablation 1: No CKA (entropy+plateau only) — eps_sat=999 makes CKA never trigger;
# switch fires on u_t/p_t thresholds only.
echo "[P3] Ablation: no-CKA (eps_sat=999) — $(date)"
python scripts/train_bcd.py +experiment=real_pilot \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
  +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
  controller.eps_sat=999.0 seed=42 2>&1 | tail -2

# Ablation 2: Fixed schedule — hardcode switch at epoch 15 back at 22.
# Approximate via: very loose thresholds + dwell exactly matching the schedule.
# Actually cleaner: set eps_sat=0.0 (always triggers) + D_min_g=10 D_min_s=7
# so it switches G->S at epoch 15 (10 active + 5 warmup) and S->G at epoch 22.
echo "[P3] Ablation: fixed-schedule (G->S@15, S->G@22) — $(date)"
python scripts/train_bcd.py +experiment=real_pilot \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
  +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
  controller.eps_sat=0.0 controller.u_hi=0.0 controller.p_lo=999.0 \
  controller.D_min_g=10.0 controller.D_min_s=7.0 \
  seed=42 2>&1 | tail -2

# Ablation 3: Dwell = 1 epoch (faster switching)
echo "[P3] Ablation: dwell=1ep — $(date)"
python scripts/train_bcd.py +experiment=real_pilot \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
  +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
  controller.D_min_g=1.0 controller.D_min_s=1.0 \
  seed=42 2>&1 | tail -2

# Ablation 4: Dwell = 4 epochs (slower switching)
echo "[P3] Ablation: dwell=4ep — $(date)"
python scripts/train_bcd.py +experiment=real_pilot \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
  +cache_g=$CG +cache_s=$CV2 +probe_g=$PG +probe_s=$PV2 \
  controller.D_min_g=4.0 controller.D_min_s=4.0 \
  seed=42 2>&1 | tail -2

echo "[P3] DONE — $(date)"

# ──────────────────────────────────────────────────
# OOD EVAL: everything new
# ──────────────────────────────────────────────────

echo ""
echo "=== OOD EVAL ==="

for D in outputs/bcd/*/*/ outputs/smcg/*/*/ outputs/cached_kd/*/*/ outputs/static_avg/*/*/; do
  [ -f "${D}student.pt" ] || continue

  # Skip smoke runs
  CACHE=$(python -c "import torch; d=torch.load('${D}student.pt', map_location='cpu', weights_only=False); print(d.get('cfg',{}).get('cache_s','none'))" 2>/dev/null)
  case "$CACHE" in *smoke*) continue;; esac

  RUN_ID=$(basename "${D%/}")
  EVAL_OUT="outputs/ood_eval/${RUN_ID}"
  [ -f "$EVAL_OUT/eval.json" ] && continue

  echo "[eval] $D — $(date)"
  python scripts/eval_ood.py +student_ckpt="${D}student.pt" +c100c_root=data/CIFAR-100-C 2>&1 | tail -1
done

echo ""
echo "============================================"
echo "LOCAL OVERNIGHT — done: $(date)"
echo "============================================"
