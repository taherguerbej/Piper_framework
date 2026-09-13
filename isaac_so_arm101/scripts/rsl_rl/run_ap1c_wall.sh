#!/usr/bin/env bash
# AP-1c close, task 3: the wall-aware executor on the A=0.30 free orbit, 3 seeds, K=3.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap1c
COMMON="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
for S in 12345 12346 12347; do
  O=$OUT/wall_j6free_A0.30_seed$S
  [ -f $O/ap1_osc.json ] && { echo "SKIP $O"; continue; }
  mkdir -p $O; echo "=== $O $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir $O $COMMON \
    --mode sweep --j6 free --amplitude 0.30 --seed $S --wall-aware > $O/log.txt 2>&1
  grep -E "^  (tight_lt15|frac_partial_start_reach)|WALL|Traceback" $O/log.txt | tail -3
done
echo "WALL DONE $(date +%H:%M:%S)"
