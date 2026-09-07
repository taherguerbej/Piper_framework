#!/usr/bin/env bash
# AP-3.1 item 3: the post-stop hold. bitid (sweep cell, deterministic) -> env-90 control -> env-90 joint hold.
#   bash scripts/rsl_rl/run_ap31_hold.sh env90      -- the three cells above
#   bash scripts/rsl_rl/run_ap31_hold.sh rollout    -- 3 seeds, joint hold + hysteresis, live denominator (item 2 had no winner)
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { echo "CUDA unavailable"; exit 2; }
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap31/hold; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver memory --student-spec student-gate-base-rd1d-diag --stop-rule vf_hat"
HOLD="--post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "AP2 \[" "$O/log.txt" | tail -1
}
case ${1:-env90} in
  env90)
    run $OUT/bitid_sweep_seed12345      --mode sweep --j6 free --amplitude 0.30 --seed 12345 --wall-aware
    run $OUT/env90_taskhold_seed12345   $AP2 --seed 12345 --ap2-steps 300 --ap2-horizon 150 --ap2-post 150
    run $OUT/env90_jointhold_seed12345  $AP2 --seed 12345 --ap2-steps 300 --ap2-horizon 150 --ap2-post 150 $HOLD ;;
  rollout)
    for S in 12345 12346 12347; do
      run $OUT/jointhold_seed$S $AP2 --seed $S --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 $HOLD; done ;;
esac
echo "AP31 HOLD ${1:-env90} DONE $(date +%H:%M:%S)"
