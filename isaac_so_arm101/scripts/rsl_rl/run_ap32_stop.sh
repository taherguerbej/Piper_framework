#!/usr/bin/env bash
# AP-3.2 (STEP56): the stop fix. bitid (sweep, deterministic) then 3 arms x 3 seeds x 2 rows (arm 1's vf_hat
# row is STEP55 §4.1's hold/jointhold_seed*, reused). One Isaac at a time. Pre-registration: HANDOFF_STEP56 §2.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { echo "CUDA unavailable"; exit 2; }
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap32/stop; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver memory --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "AP2 \[" "$O/log.txt" | tail -1 | cut -c1-150
}
run $OUT/bitid_sweep_seed12345 --mode sweep --j6 free --amplitude 0.30 --seed 12345 --wall-aware
LIVE="--student-spec student-gate-base-rd1d-diag"; PERENV="--student-spec student-gate-base-rd1d-diag-perenv"
for S in 12345 12346 12347; do
  run $OUT/arm1_live_livegate_true_vf_seed$S   $AP2 $LIVE   --stop-gate live  --stop-rule true_vf --seed $S
  run $OUT/arm2_live_claimgate_true_vf_seed$S  $AP2 $LIVE   --stop-gate claim --stop-rule true_vf --seed $S
  run $OUT/arm2_live_claimgate_vf_hat_seed$S   $AP2 $LIVE   --stop-gate claim --stop-rule vf_hat  --seed $S
  run $OUT/arm3_perenv_claimgate_true_vf_seed$S $AP2 $PERENV --stop-gate claim --stop-rule true_vf --seed $S
  run $OUT/arm3_perenv_claimgate_vf_hat_seed$S  $AP2 $PERENV --stop-gate claim --stop-rule vf_hat  --seed $S
done
echo "AP32 STOP DONE $(date +%H:%M:%S)"
