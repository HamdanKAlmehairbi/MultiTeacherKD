#!/usr/bin/env bash
# Resume after power-off. Skips A-section (already done).
# Does: V1 pilot OOD evals, then the 3-seed x 60-ep V2 set, then OOD evals.

set -u
cd "C:/Users/Hamda/OneDrive/Documents/4 - TinyML"

TG=outputs/teacher/generalist/2026-04-16/00-59-55/teacher.pt
V2=outputs/teacher/specialist_v2/2026-04-16/02-04-44/teacher.pt
LOG=outputs/overnight_chain.log
echo "=== resume start: $(date) ===" | tee -a "$LOG"

# Step C1: OOD eval everything produced so far that doesn't have an eval yet
echo "[C1] OOD eval existing students (skip already-evaluated)" | tee -a "$LOG"
for D in outputs/bcd/2026-04-16/*/ outputs/smcg/2026-04-16/*/ \
         outputs/cached_kd/2026-04-16/*/ outputs/static_avg/2026-04-16/*/; do
  if [ -f "${D}student.pt" ]; then
    # Skip smoke runs (identified by cache_s pointing to smoke_V1)
    CACHE=$(python -c "import torch; d=torch.load('${D}student.pt', map_location='cpu', weights_only=False); print(d.get('cfg',{}).get('cache_s','none'))" 2>/dev/null)
    case "$CACHE" in *smoke*) echo "[skip-smoke] $D" | tee -a "$LOG"; continue;; esac

    RUN_ID=$(basename "${D%/}")
    EVAL_OUT="outputs/ood_eval/${RUN_ID}"
    if [ -f "$EVAL_OUT/eval.json" ]; then
      echo "[skip-done] $D" | tee -a "$LOG"
      continue
    fi
    echo "[eval] $D" | tee -a "$LOG"
    python scripts/eval_ood.py +student_ckpt="${D}student.pt" +c100c_root=data/CIFAR-100-C 2>&1 | tail -1 | tee -a "$LOG"
  fi
done

# Step B: 3-seed × 60-ep V2 set (12 runs)
for SEED in 42 43 44; do
  echo "[B-bcd seed=$SEED] BCD T_g+V2 60ep" | tee -a "$LOG"
  python scripts/train_bcd.py +experiment=real_pilot_60 \
    +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt \
    +probe_g=cache/Tg/probe.pt +probe_s=cache/V2/probe.pt \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"

  echo "[B-smcg seed=$SEED] SMCG T_g+V2 60ep" | tee -a "$LOG"
  python scripts/train_smcg.py +experiment=real_pilot_60 \
    +teacher_g_ckpt=$TG +teacher_s_ckpt=$V2 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt \
    +probe_g=cache/Tg/probe.pt +probe_s=cache/V2/probe.pt \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"

  echo "[B-vkd seed=$SEED] Vanilla KD T_g 60ep" | tee -a "$LOG"
  python scripts/train_cached_vanilla.py +experiment=real_pilot_60 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt distill.which_teacher=g \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"

  echo "[B-static seed=$SEED] Static-avg T_g+V2 60ep" | tee -a "$LOG"
  python scripts/train_static_avg.py +experiment=real_pilot_60 \
    +cache_g=cache/Tg/logits.pt +cache_s=cache/V2/logits.pt \
    seed=$SEED 2>&1 | tail -3 | tee -a "$LOG"
done

# Step C2: OOD eval all NEW students from Step B
echo "[C2] OOD eval 60-ep students" | tee -a "$LOG"
for D in outputs/bcd/2026-04-16/*/ outputs/smcg/2026-04-16/*/ \
         outputs/cached_kd/2026-04-16/*/ outputs/static_avg/2026-04-16/*/; do
  if [ -f "${D}student.pt" ]; then
    RUN_ID=$(basename "${D%/}")
    EVAL_OUT="outputs/ood_eval/${RUN_ID}"
    if [ -f "$EVAL_OUT/eval.json" ]; then
      continue
    fi
    echo "[eval] $D" | tee -a "$LOG"
    python scripts/eval_ood.py +student_ckpt="${D}student.pt" +c100c_root=data/CIFAR-100-C 2>&1 | tail -1 | tee -a "$LOG"
  fi
done

echo "=== resume done: $(date) ===" | tee -a "$LOG"
