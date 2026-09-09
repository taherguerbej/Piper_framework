#!/usr/bin/env bash
# STAGE-0 auxiliary cells: the STRESS band (evaluation only, never pooled) and the v5-S HANDOFF route.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
OUT=p3_results/stage0; mkdir -p $OUT/k1_stress $OUT/k1_handoff
COMMON="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $COMMON $AP2 "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"
  grep -E "^\[direct-reset\]" "$O/log.txt" | tail -1 | cut -c1-190; grep -E "^  AP2 \[" "$O/log.txt" | tail -1 | cut -c1-170
}
# stress band, direct start, one seed per driver (item 3: characterised separately, never pooled)
for D in circle memory oracle; do run $OUT/k1_stress/${D}_seed12345 --reset-mode direct --ray-band stress --driver $D --seed 12345; done
# the v5-S handoff route, same drivers/seeds -- evaluation only (item 11)
for S in 12345 12346 12347; do run $OUT/k1_handoff/memory_seed$S --ray-band train --driver memory --seed $S; done
echo "STAGE0 AUX DONE $(date +%H:%M:%S)"
