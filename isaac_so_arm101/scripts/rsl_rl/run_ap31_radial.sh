#!/usr/bin/env bash
# AP-3.1 item 4: the radial/tangential split. bitid (default path, BOTH item-3 and item-4 edits in) ->
# w_r sweep at sustained a3 = +1 -> the coupling pair (tracked denominator, r* = 1.10 r0 vs r0).
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap31/radial; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "\[range\] setpoint|AP2 \[" "$O/log.txt" | tail -1
}
M=${1:-all}
if [ "$M" = all ] || [ "$M" = bitid ]; then run $OUT/bitid_default_seed12345 $SWEEP; fi
if [ "$M" = all ] || [ "$M" = sweep ]; then for W in 1 2 5 10; do run $OUT/wr${W}_a3out_seed12345 $SWEEP --range-setpoint 0.5 --a3 1.0 --w-radial $W; done; fi
if [ "$M" = all ] || [ "$M" = coupling ]; then
  AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver memory --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --student-spec student-gate-base-rd1d-diag-tracked --stop-rule true_vf --seed 12345"
  run $OUT/coupling_rstar_r0_seed12345   $AP2 --range-setpoint 0.5 --a3 -0.3333333333
  run $OUT/coupling_rstar_1p10_seed12345 $AP2 --range-setpoint 0.5 --a3 1.0
fi
echo "AP31 RADIAL $M DONE $(date +%H:%M:%S)"
