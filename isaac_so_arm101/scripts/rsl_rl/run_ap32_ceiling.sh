#!/usr/bin/env bash
# AP-3.2: item 6's deployable row re-priced with the PASSING stop. STOP_GATE=claim SPEC=<arm spec>.
#   STOP_GATE=claim SPEC=student-gate-base-rd1d-diag bash scripts/rsl_rl/run_ap32_ceiling.sh
# Only the vf_hat (deployable) row: the privileged true_vf row (0.699) is unchanged by the stop.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
STOP_GATE=${STOP_GATE:-claim}; SPEC=${SPEC:-student-gate-base-rd1d-diag}; VF_HAT_MAX=${VF_HAT_MAX:-inf}
OUT=p3_results/ap32/ceiling; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver planner --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE $AP2 "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "AP2 \[" "$O/log.txt" | tail -1 | cut -c1-150
}
TAG=${STOP_GATE}gate; [ "$VF_HAT_MAX" != inf ] && TAG=${TAG}_upper
for S in 12345 12346 12347; do run $OUT/planner_${TAG}_vf_hat_seed$S --student-spec $SPEC --stop-gate $STOP_GATE --stop-vf-hat-max $VF_HAT_MAX --stop-rule vf_hat --seed $S; done
echo "AP32 CEILING DONE $(date +%H:%M:%S)"
