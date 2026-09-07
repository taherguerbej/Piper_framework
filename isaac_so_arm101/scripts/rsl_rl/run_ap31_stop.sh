#!/usr/bin/env bash
# AP-3.1 item 2: the range-tracked vf_hat denominator. ONE axis = tracked vs live denominator.
#   bash scripts/rsl_rl/run_ap31_stop.sh bitid    -- the untouched path must reproduce STEP53 (b)
#   bash scripts/rsl_rl/run_ap31_stop.sh tracked  -- 3 seeds with the tracked denominator
# A = A_max = 0.30 (item 1: no gain cell passed at 3 seeds). REST anchor, task-wide.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { echo "CUDA unavailable"; exit 2; }
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap31/stop; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver memory --ap2-steps 300 --ap2-horizon 150 --ap2-post 60"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE $AP2 "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "AP2 \[" "$O/log.txt" | tail -1
}
case ${1:-all} in
  bitid)   run $OUT/aa_live_seed12345 --student-spec student-gate-base-rd1d-diag --seed 12345 --stop-rule vf_hat ;;
  tracked) for S in 12345 12346 12347; do run $OUT/tracked_seed$S --student-spec student-gate-base-rd1d-diag-tracked --seed $S --stop-rule vf_hat; done ;;
  # The FALSE-STOP rate is measured counterfactually on the true_vf row (aggregate_ap3_b.py:122): the
  # drive is not perturbed by the rule under test, which is what makes it comparable to STEP53's 0.181.
  # The vf_hat row above gives the deployable columns (latch, stops-at-truly-CLEAR, success).
  trackedref) for S in 12345 12346 12347; do run $OUT/tracked_ref_seed$S --student-spec student-gate-base-rd1d-diag-tracked --seed $S --stop-rule true_vf; done ;;
  liveref)    for S in 12345 12346 12347; do run $OUT/live_ref_seed$S    --student-spec student-gate-base-rd1d-diag         --seed $S --stop-rule true_vf; done ;;
esac
echo "AP31 STOP ${1:-all} DONE $(date +%H:%M:%S)"
