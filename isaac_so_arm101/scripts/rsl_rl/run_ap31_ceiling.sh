#!/usr/bin/env bash
# AP-3.1 item 6: the (f) gradient planner on the PINNED executor. W_R=<item 4 winner, 1 if STOP>.
#   W_R=1 bash scripts/rsl_rl/run_ap31_ceiling.sh
# Stack: A = 0.30 (item 1), LIVE denominator (item 2: no winner), joint hold + hysteresis (item 3), w_r (item 4).
# Two stop rows per seed: privileged true_vf and the (p) stop = live vf_hat. a3 is emitted by the planner
# only if item 4 passed (W_R != 1): --range-setpoint 0.5 then; K_R = 0 (today's law) on the STOP branch.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
W_R=${W_R:-1}
OUT=p3_results/ap31/ceiling; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver planner --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --student-spec student-gate-base-rd1d-diag --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10"
SETP=""; [ "$W_R" != "1" ] && SETP="--range-setpoint 0.5 --w-radial $W_R"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE $AP2 $SETP "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"; grep -E "AP2 \[" "$O/log.txt" | tail -1 | cut -c1-160
}
for S in 12345 12346 12347; do for R in true_vf vf_hat; do run $OUT/planner_wr${W_R}_${R}_seed$S --seed $S --stop-rule $R; done; done
echo "AP31 CEILING W_R=$W_R DONE $(date +%H:%M:%S)"
