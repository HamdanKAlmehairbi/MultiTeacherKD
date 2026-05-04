#!/usr/bin/env bash
# Master autonomous sprint runner.
#
# Runs the full pipeline:
#   1. Tier-1 multi-seed manifest (10 runs at 240-ep, ~60h)
#   2. SMCG offline tuning (~30 min, picks best init_alpha)
#   3. Tier-2 manifest (4 runs at 240-ep, ~24h) with tuned alpha patched in
#   4. OOD eval on every finished run
#   5. Per-run charts
#   6. Cross-run aggregate tables + charts
#
# Idempotent: re-running this script after a crash skips finished work.
# Logs progress to outputs/sprint_master.log.

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG="$ROOT/outputs/sprint_master.log"
mkdir -p "$ROOT/outputs"

stamp() { date +"%F %T"; }
log() { echo "[$(stamp)] $*" | tee -a "$LOG"; }

log "===== SPRINT START ====="
log "Working directory: $ROOT"

# ---- Phase 1: Tier-1 multi-seed runs ----
log "Phase 1: Tier-1 manifest"
python scripts/run_manifest.py manifests/tier1_multiseed.yaml \
  --log "$ROOT/outputs/manifest_runs.log" 2>&1 | tee -a "$LOG"

# ---- Phase 2: SMCG offline tuning ----
log "Phase 2: SMCG offline tuning"
if [ ! -f "$ROOT/outputs/_smcg_tune/gate_init.pt" ]; then
  python scripts/tune_smcg_gate.py --epochs 5 2>&1 | tee -a "$LOG"
else
  log "SMCG tuner output already exists, skipping"
fi

# Extract best alpha from the last line of tune.jsonl
TUNED_ALPHA=$(python -c "
import json, sys
best = (None, -1.0)
try:
  with open('outputs/_smcg_tune/tune.jsonl') as f:
    for line in f:
      d = json.loads(line)
      if d.get('cal_top1', -1) > best[1]:
        best = (d['alpha'], d['cal_top1'])
  print(best[0])
except Exception as e:
  print('0.20')
")
log "Tuned alpha = $TUNED_ALPHA"

# ---- Phase 3: Patch Tier-2 manifest with tuned alpha ----
log "Phase 3: Patch Tier-2 manifest"
python -c "
import re
p = 'manifests/tier2_audit_fix.yaml'
with open(p) as f:
    s = f.read()
s = s.replace('TUNED_ALPHA_PLACEHOLDER', '$TUNED_ALPHA')
with open(p, 'w') as f:
    f.write(s)
print('patched manifest')
" 2>&1 | tee -a "$LOG"

# ---- Phase 4: Tier-2 manifest ----
log "Phase 4: Tier-2 manifest"
python scripts/run_manifest.py manifests/tier2_audit_fix.yaml \
  --log "$ROOT/outputs/manifest_runs.log" 2>&1 | tee -a "$LOG"

# ---- Phase 5: OOD eval on every completed run ----
log "Phase 5: OOD eval"
for d in "$ROOT"/outputs/_sprint/*/s*; do
  if [ -f "$d/student.pt" ] && [ ! -f "$d/ood_eval.json" ]; then
    log "  ood eval: $d"
    python scripts/eval_ood.py +student_ckpt="$d/student.pt" 2>&1 | tee -a "$LOG"
  fi
done

# ---- Phase 6: Per-run charts ----
log "Phase 6: Per-run charts"
for d in "$ROOT"/outputs/_sprint/*/s*; do
  if [ -f "$d/train.jsonl" ]; then
    python scripts/make_charts.py "$d" 2>&1 | tee -a "$LOG"
  fi
done

# ---- Phase 7: Aggregate Tier-1 ----
log "Phase 7: Aggregate Tier-1"
mkdir -p "$ROOT/outputs/_report"
python scripts/compare_runs.py \
  --manifest manifests/tier1_multiseed.yaml \
  --metrics-csv outputs/_report/tier1_metrics.csv \
  --paired-csv outputs/_report/tier1_paired.csv \
  --summary-csv outputs/_report/tier1_summary.csv \
  --bar-png outputs/_report/cmp_methods_t1.png 2>&1 | tee -a "$LOG"

# ---- Phase 8: Aggregate Tier-2 ----
log "Phase 8: Aggregate Tier-2"
python scripts/compare_runs.py \
  --manifest manifests/tier2_audit_fix.yaml \
  --metrics-csv outputs/_report/tier2_metrics.csv \
  --paired-csv outputs/_report/tier2_paired.csv \
  --summary-csv outputs/_report/tier2_summary.csv \
  --bar-png outputs/_report/cmp_methods_t2.png 2>&1 | tee -a "$LOG"

log "===== SPRINT DONE ====="
