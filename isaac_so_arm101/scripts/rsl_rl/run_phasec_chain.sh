#!/usr/bin/env bash
# Phase C GPU chain (one Isaac process at a time): (a) true-frame circle obs reference, (b) F3 = one policy-seed timing run,
# (c) validation-pool circle cells at scene seeds 22345-7 (for the disjointness test and as the first validation comparator).
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 \
 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-120)"
}
M=${1:-all}
if [ "$M" = all ] || [ "$M" = a ]; then
  run p3_results/phaseC/circle_obsref_seed12345 $BASE $AP2 --driver circle --seed 12345 --log-obs-v1
fi
if [ "$M" = all ] || [ "$M" = b ]; then
  O=logs/rsl_rl/ap_v1/f3_wd1_wt0_seed0; mkdir -p $O; echo "=== F3 $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/train_ap.py --w-dense 1.0 --w-time 0.0 --training-seed 0 --iters 100 --num-envs 128 --outdir $O --save-interval 50 > $O/log.txt 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback $O/log.txt)"
fi
if [ "$M" = all ] || [ "$M" = c ]; then
  for S in 22345 22346 22347; do run p3_results/phaseC/validation/circle_seed$S $BASE $AP2 --driver circle --seed $S; done
fi
echo "PHASE-C CHAIN $M DONE $(date +%H:%M:%S)"
