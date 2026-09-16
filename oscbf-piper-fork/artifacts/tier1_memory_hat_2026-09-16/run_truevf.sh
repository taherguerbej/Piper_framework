#!/usr/bin/env bash
# True-vf memory row on the VALIDATION pool — the matched counterpart to the hat W=30 arm (STEP95 §4).
# Identical to run_tier1.sh stage 3 in every argument except --vf-source true. Same worktree binary, same window (30),
# same 384 scenes => single axis: privileged vf vs student vf_hat.
set -u
WT=/mnt/data/oscbf-piper-fork.worktrees/tier1_memory_hat/isaac_so_arm101
I=/mnt/data/isaac_so_arm101
cd $WT || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 \
 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat"
OUT=$I/p3_results/tier1_memory_hat_2026-09-16
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py|ap_phase_d_[g]rid\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
run() { local O=$1; shift
  if [ -e "$O" ]; then echo "=== $O EXISTS — evidence preserved, not re-run"; return 0; fi
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-110)"
}
echo "=== true-vf memory cells, W=30, validation seeds  $(date +%H:%M:%S)"
for S in 22345 22346 22347; do
  run $OUT/true_W30_seed${S} $BASE $AP2 --driver memory --vf-source true --mem-window 30 --seed $S --log-obs-v1
done
sha256sum scripts/rsl_rl/ap1_osc.py scripts/rsl_rl/ap_estimated_memory.py > $OUT/source_sha256_truevf.txt
echo "=== done  $(date +%H:%M:%S)"
