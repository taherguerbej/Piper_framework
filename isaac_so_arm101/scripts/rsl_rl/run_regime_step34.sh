#!/usr/bin/env bash
# STEP34 driver: regime R-deploy, privileged bearing, 3 seeds, D0 (random start) + D1 (home start).
# D2 (old regime) = find_none_seed* from STEP33; the eval edit was bit-identity checked first
# (_verify_none_regime_edit). One launch dir per (variant x seed), the standing rule.
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
ROOT=p3_results/v5s_noise
run() {  # run <dirname> <extra args...>
  OUT=$ROOT/$1; shift
  if [ -f "$OUT/v5s_gate.json" ]; then echo "SKIP $OUT (done)"; return; fi
  rm -rf $OUT; mkdir -p $OUT
  echo "=== $OUT  start $(date +%H:%M:%S) ==="
  .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint $CK --outdir $OUT \
      --dump-per-env --variant none "$@" > $OUT/log.txt 2>&1 || true
  echo "    end $(date +%H:%M:%S)"; grep "^\[dump\]\|^\[regime\] pool" $OUT/log.txt
}
for S in 12345 12346 12347; do
  run D0_seed${S} --seed $S --regime R-deploy --start-pose trained
  run D1_seed${S} --seed $S --regime R-deploy --start-pose home
  # D2: the old regime under the SAME code, so every variant carries the per-env inter-arm
  # column; seed 12345 doubles as a second bit-identity check against find_none_seed12345.
  run D2_seed${S} --seed $S --regime old --start-pose trained
done
echo "ALL DONE $(date +%H:%M:%S)"
