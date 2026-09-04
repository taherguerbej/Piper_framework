#!/usr/bin/env bash
# STEP35 driver: D1r = D1 (R-deploy, home start) with the STATIC anchor fixed at ONE right-arm
# rest pose, 3 seeds. Usage: run_rest_step35.sh <tag> q1 q2 q3 q4 q5 q6
# The old-regime verify runs first (the dump gained a read; standing rule).
cd /mnt/data/isaac_so_arm101
TAG=$1; shift; Q="$@"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
ROOT=p3_results/v5s_noise
run() {  # run <dirname> <extra args...>
  OUT=$ROOT/$1; shift
  if [ -f "$OUT/v5s_gate.json" ]; then echo "SKIP $OUT (done)"; return; fi
  rm -rf $OUT; mkdir -p $OUT
  echo "=== $OUT  start $(date +%H:%M:%S) ==="
  .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint $CK --outdir $OUT \
      --dump-per-env --variant none "$@" > $OUT/log.txt 2>&1 || true
  echo "    end $(date +%H:%M:%S)"; grep "^\[dump\]\|^\[regime\]" $OUT/log.txt | cut -c1-200
}
run _verify_none_rest_edit --seed 12345
for S in 12345 12346 12347; do
  run ${TAG}_seed${S} --seed $S --regime R-deploy --start-pose home --right-anchor-q $Q
done
echo "ALL DONE $(date +%H:%M:%S)"
