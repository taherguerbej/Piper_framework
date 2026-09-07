#!/usr/bin/env bash
# AP-3.7 (STEP61): the four rows at K = 6. driver x stop, one axis each, everything else the pinned stack.
# ONE student spec across all four rows (student-gate-base-rd1d-diag) so the only axes are {driver} x {stop}
# -- at K = 3 the D4 privileged row came from STEP51 under the non-diag spec, a provenance the K=6 table
# does not inherit.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap37/k6; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 6 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --student-spec student-gate-base-rd1d-diag --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE $AP2 "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "AP2 \[" "$O/log.txt" | tail -1 | cut -c1-155
}
for S in 12345 12346 12347; do
  run $OUT/planner_priv_seed$S   --driver planner --stop-rule true_vf --seed $S
  run $OUT/planner_deploy_seed$S --driver planner --stop-rule vf_hat --stop-gate claim --stop-vf-hat-max 1.036 --seed $S
  run $OUT/memory_priv_seed$S    --driver memory  --stop-rule true_vf --seed $S
  run $OUT/memory_deploy_seed$S  --driver memory  --stop-rule vf_hat --stop-gate claim --stop-vf-hat-max 1.036 --seed $S
done
echo "AP37 K6 DONE $(date +%H:%M:%S)"
