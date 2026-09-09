#!/usr/bin/env bash
# STAGE-0b item D: ONE cell for the right-arm creep. Right arm commanded static (gravity-compensated
# hold), left arm driven hard by the orbit. N = 64: at the measured 5.5 % rate, E[creep envs] ~ 3.5.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
O=${1:-p3_results/stage0b/creep/n64_seed12345}
[ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; exit 0; }
mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" \
  --checkpoint $CK --num-envs 64 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
  --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --supersample 4 --range-barrier 0.05 \
  --mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver circle --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
  --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
  --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat --seed 12345 > "$O/log.txt" 2>&1
echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "^\[right-arm\]" "$O/log.txt"
