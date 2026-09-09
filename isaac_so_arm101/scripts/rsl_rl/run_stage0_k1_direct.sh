#!/usr/bin/env bash
# STAGE-0 baselines on the DIRECT-START K=1 distribution (STAGE0_PREREG_2026-09-09.md).
# ONE axis: --driver. 128 envs x 3 seeds, plus two A/A repeats of the memory cell at seed 12345.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
OUT=${OUT:-p3_results/stage0/k1_direct}; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs ${NENV:-128} --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --ray-band ${BAND:-train} --reset-mode direct --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE $AP2 "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"
  grep -E "^\[direct-reset\]" "$O/log.txt" | tail -2 | cut -c1-200
  grep -E "^  AP2 \[" "$O/log.txt" | tail -1 | cut -c1-190
  grep -E "^\[right-arm\]" "$O/log.txt" | tail -1 | cut -c1-150
}
M=${1:-all}
if [ "$M" = all ] || [ "$M" = one ]; then run $OUT/memory_seed12345 --driver memory --seed 12345; fi
[ "$M" = one ] && exit 0
for S in 12346 12347; do run $OUT/memory_seed$S --driver memory --seed $S; done
for S in 12345 12346 12347; do run $OUT/circle_seed$S --driver circle --seed $S; done
for S in 12345 12346 12347; do run $OUT/oracle_seed$S --driver oracle --seed $S; done
for R in 1 2; do run $OUT/aa_memory_seed12345_rep$R --driver memory --seed 12345; done
echo "STAGE0 K1 DIRECT DONE $(date +%H:%M:%S)"
