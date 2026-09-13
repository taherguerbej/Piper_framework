#!/usr/bin/env bash
# AP-2 (STEP51): scripted drivers on the (o) executor. One Isaac process at a time.
# Executor = the STEP50 wall-aware cell exactly (K=3 leaves, full 0.9 envelope, J6 free, barrier 5 %,
# kp 1.0, wmax 0.12, x4 raster, A = 0.30); student = retrained + D1d (the (n) adoption) in the loop for
# the claim-run detector and the latch. Drive budget 150 steps from take-over (step 90), hold 60 after.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { echo "CUDA unavailable"; exit 2; }
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap2; mkdir -p $OUT
COMMON="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05 \
 --mode ap2 --j6 free --amplitude 0.30 --wall-aware --student-spec student-gate-base-rd1d --ap2-steps 300 --ap2-horizon 150 --ap2-post 60"
# Run 1 (p3_results/ap2_run1, 15 cells, drive 150, no adapter dump, oracle aborted on a mis-set self-check bar)
# is kept as the A/A control for the five non-oracle drivers.
for D in circle spiral cue cue_neg memory oracle; do for S in 12345 12346 12347; do
  O=$OUT/${D}_A0.30_seed$S
  [ -f $O/ap1_osc.json ] && { echo "SKIP $O"; continue; }
  mkdir -p $O; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir $O $COMMON --driver $D --seed $S > $O/log.txt 2>&1
  grep -E "AP2 \[|\[oracle\]|Traceback" $O/log.txt | tail -3
done; done
echo "AP2 DONE $(date +%H:%M:%S)"
