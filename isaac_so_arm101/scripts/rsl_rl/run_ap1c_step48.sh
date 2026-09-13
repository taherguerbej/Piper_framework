#!/usr/bin/env bash
# AP-1c part B (STEP48 §4 + B4). One Isaac process at a time. Refuses to start unless CUDA works.
# B3: K=3 leaves, full 0.9 envelope, range as a CBF barrier (5 %), x4 raster on EVERY cell,
#     A in {0.20,0.30,0.45} x 3 seeds, J6 FREE; plus the J6-LOCKED control at A=0.30 (same raster).
# B4: the latch under the OSC (A=0 hold from a converged state) vs under v5-S -- controller is the
#     ONLY axis; student = retrained + D1d in both rows.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { echo "CUDA unavailable -- fix /dev/nvidia-uvm first (STEP48 §4)"; exit 2; }
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap1c; mkdir -p $OUT
COMMON="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
run() { O=$OUT/$1; shift; [ -f $O/ap1_osc.json ] && { echo "SKIP $O"; return; }; mkdir -p $O
  echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir $O $COMMON "$@" > $O/log.txt 2>&1
  grep -E "^  (tight_lt15|range_drift_rel_p90|min_range_over_r0|frac_partial_start_reach)|LATCH|Traceback" $O/log.txt | tail -4; }
for A in 0.20 0.30 0.45; do for S in 12345 12346 12347; do run j6free_A${A}_seed$S --mode sweep --j6 free --amplitude $A --seed $S; done; done
for S in 12345 12346 12347; do run j6locked_A0.30_seed$S --mode sweep --j6 locked --amplitude 0.30 --seed $S; done
for S in 12345 12346 12347; do run j6free_A0_seed$S --mode sweep --j6 free --amplitude 0 --seed $S; done   # the A=0 comparator for recovery
for C in v5s osc; do for S in 12345 12346 12347; do
  run latch_${C}_seed$S --mode latch --controller $C --j6 free --amplitude 0 --seed $S --student-spec student-gate-base-rd1d
done; done
echo "AP1C DONE $(date +%H:%M:%S)"
