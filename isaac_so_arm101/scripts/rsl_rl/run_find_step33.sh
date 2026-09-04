#!/usr/bin/env bash
# STEP33 / FIND driver: the acquisition replication at 3 seeds, both variants, with the
# per-env dump on. Seed 12345 is re-run FIRST under the dump edit and must reproduce
# `_diag_acq_{V7c,none}` bit-identically (the dump is pure reads; this is the assert).
# One launch dir per (variant x seed), the standing rule.
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
ROOT=p3_results/v5s_noise
run() {  # run <dirname> <extra args...>
  OUT=$ROOT/$1; shift
  if [ -f "$OUT/v5s_gate.json" ]; then echo "SKIP $OUT (done)"; return; fi
  rm -rf $OUT; mkdir -p $OUT
  echo "=== $OUT  start $(date +%H:%M:%S) ==="
  .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint $CK --outdir $OUT \
      --dump-per-env "$@" > $OUT/log.txt 2>&1 || true
  echo "    end $(date +%H:%M:%S)"; grep "^\[dump\]" $OUT/log.txt
}
for S in 12345 12346 12347; do
  run find_V7c_seed${S}  --seed $S --variant V7c
  run find_none_seed${S} --seed $S --variant none
done
echo "ALL DONE $(date +%H:%M:%S)"
