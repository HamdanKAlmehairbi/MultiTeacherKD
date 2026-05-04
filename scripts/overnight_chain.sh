#!/usr/bin/env bash
# Overnight autonomous chain. Picks up after BCD V1 (which is in another bash task).
# Runs sequentially; on a 4070 with bf16 expected total wall-clock ~12 hours.

set -u  # treat unset vars as errors; do NOT set -e because one failure shouldn't kill the chain

cd "C:/Users/Hamda/OneDrive/Documents/4 - TinyML"

TG=outputs/teacher/generalist/2026-04-16/00-59-55/teacher.pt
V1=outputs/teacher/specialist_v1/2026-04-16/02-29-46/teacher.pt
V2=outputs/teacher/specialist_v2/2026-04-16/02-04-44/teacher.pt
LOG=outputs/overnight_chain.log
mkdir -p outputs
echo "=== overnight chain start: $(date) ===" | tee -a "$LOG"

# Step A: Complete the V1 pilot (SMCG V1, Static V1; BCD V1 runs in another task)
echo "[A1] SMCG V1" | tee -a "$LOG"
python scripts/train_smcg.py +experiment=real_pilot \
  +teacher_g_ckpt=$TG +teacher_s_ckpt=$V1 \
  +cache_g=cache/Tg/logits.pt +cache_s=cache/V1/logits.pt \
  +probe_g=cache/Tg/probe.pt +probe_s=cache/V1/probe.pt 2>&1 | tail -3 | tee -a "$LOG"

echo "[A2] Static-avg V1" | tee -a "$LOG"
python scripts/train_static_avg.py +experiment=real_pilot \
  +cache_g=cache/Tg/logits.pt +cache_s=cache/V1/logits.pt 2>&1 | tail -3 | tee -a "$LOG"

echo "[A3] Vanilla KD V1 (T_g only, same cache pair)" | tee -a "$LOG"
python scripts/train_cached_vanilla.py +experiment=real_pilot \
  +cache_g=cache/Tg/logits.pt +cache_s=cache/V1/logits.pt distill.which_teacher=g 2>&1 | tail -3 | tee -a "$LOG"

# Step B: 3-seed × 60-ep V2 set (4 methods × 3 seeds = 12 runs)
for SEED in 42 43 44; do
  echo "[B-bcd seed=$SEED] BCD T_g+V2" | tee -a "$LOG"
  python scripts/train_bcd.py +experiment=real_pilot_60 \
    +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt \
    +probe_g=cache/Tg/probe.pt +probe_s=cache/V2/probe.pt \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"

  echo "[B-smcg seed=$SEED] SMCG T_g+V2" | tee -a "$LOG"
  python scripts/train_smcg.py +experiment=real_pilot_60 \
    +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt \
    +probe_g=cache/Tg/probe.pt +probe_s=cache/V2/probe.pt \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"

  echo "[B-vkd seed=$SEED] Vanilla KD T_g (cached)" | tee -a "$LOG"
  python scripts/train_cached_vanilla.py +experiment=real_pilot_60 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt distill.which_teacher=g \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"

  echo "[B-static seed=$SEED] Static-avg T_g+V2" | tee -a "$LOG"
  python scripts/train_static_avg.py +experiment=real_pilot_60 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"
done

# Step C: OOD eval everything produced this session
echo "[C] OOD eval all student checkpoints from today" | tee -a "$LOG"
for D in outputs/bcd/2026-04-16/*/ outputs/smcg/2026-04-16/*/ \
         outputs/cached_kd/2026-04-16/*/ outputs/static_avg/2026-04-16/*/; do
  if [ -f "${D}student.pt" ]; then
    EVAL_OUT="outputs/ood_eval/$(basename "${D%/}")"
    if [ -f "$EVAL_OUT/eval.json" ]; then
      echo "[skip] $D already evaluated" | tee -a "$LOG"
      continue
    fi
    echo "[eval] $D" | tee -a "$LOG"
    python scripts/eval_ood.py +student_ckpt="${D}student.pt" +c100c_root=data/CIFAR-100-C 2>&1 | tail -1 | tee -a "$LOG"
  fi
done

echo "=== overnight chain done: $(date) ===" | tee -a "$LOG"
