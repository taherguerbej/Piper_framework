#!/usr/bin/env bash
# AP-3.1 item 1: pointing gains at A = 0.45. Sets A_max.
#   bash scripts/rsl_rl/run_ap31_gains.sh screen   -- the 4-cell kp x wmax screen at seed 12345
#   bash scripts/rsl_rl/run_ap31_gains.sh 3seed kp wmax  -- the winner at 12346/12347
# EVERYTHING RUNS AT REST (AP-3.1 task rule): every comparator was measured there.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { echo "CUDA unavailable"; exit 2; }
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
OUT=p3_results/ap31/gains; mkdir -p $OUT
MODE=${1:-screen}

run() {  # kp wmax seed
  local KP=$1 W=$2 S=$3
  local O=$OUT/kp${KP}_w${W}_seed${S}
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"
  echo "=== kp $KP wmax $W seed $S  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" \
    --checkpoint $CK --num-envs 128 --right-anchor-q $REST --leaf-k 3 --supersample 4 --range-barrier 0.05 \
    --mode sweep --j6 free --amplitude 0.45 --wall-aware --kp $KP --wmax $W --seed $S > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"
}

if [ "$MODE" = screen ]; then
  for KP in 1.0 2.0; do for W in 0.12 0.15; do run $KP $W 12345; done; done
elif [ "$MODE" = 3seed ]; then
  KP=$2; W=$3; for S in 12346 12347; do run $KP $W $S; done
fi
echo "AP31 GAINS $MODE DONE $(date +%H:%M:%S)"
