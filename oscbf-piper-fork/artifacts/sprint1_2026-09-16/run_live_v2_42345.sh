#!/usr/bin/env bash
# acceptance_v2 LIVE-HARNESS reproduction on the fresh pool (adoption prerequisite, PROPOSED contract). Same cells as the
# confirmation but with the candidate --stop-vf-hat-max; the harness's own stops must match the offline replay except the
# hot-from-row-0 scenes (decision 9 vs 10). Two variants x 3 seeds = 6 cells, ~6 min. NOT launched by the agent.
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 \
 --supersample 4 --range-barrier 0.05"
AP2_NOMAX="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-rule vf_hat"
OUT=$I/p3_results/sprint1_live_v2_42345; mkdir -p $OUT
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py|ap_phase_d_[g]rid\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
run() { local O=$1; shift
  if [ -f "$O/ap1_osc.json" ]; then echo "=== $O EXISTS — evidence preserved, not re-run"; return 0; fi
  [ -d "$O" ] && { echo "=== $O is a PARTIAL cell (no ap1_osc.json) — remove it by hand, refusing"; return 1; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-110)"
}
for HIMAX in 1.2 1e9; do for S in 42345 42346 42347; do
  run $OUT/circle_hi${HIMAX}_seed$S $BASE $AP2_NOMAX --stop-vf-hat-max $HIMAX --driver circle --seed $S --log-obs-v1
done; done
echo "=== compare live stops with the offline replay of the confirmation cells  $(date +%H:%M:%S)"
$PY /mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/live_v2_compare.py 2>&1 | grep -v Warning | tee $OUT/live_v2_compare.txt
echo "=== done  $(date +%H:%M:%S)"
