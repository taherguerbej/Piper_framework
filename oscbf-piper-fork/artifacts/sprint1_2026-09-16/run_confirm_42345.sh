#!/usr/bin/env bash
# SPRINT1_PREREG Item 1 §1.7 CONFIRMATION: 3 circle cells on the fresh pool 42345-7 (verified unused, outside the training family),
# BASE/AP2 strings byte-identical to run_tier1.sh / the validation circle (--driver circle is also the default), from the PINNED tree.
# Then: disjointness vs benchmark and vs the old validation pool; then offline scoring of v1 and the single winner d_hiinf (confirm_score.py).
set -u
I=/mnt/data/isaac_so_arm101
cd $I || exit 2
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
OUT=$I/p3_results/sprint1_confirm_42345; mkdir -p $OUT
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py|ap_phase_d_[g]rid\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
run() { local O=$1; shift
  if [ -e "$O" ]; then echo "=== $O EXISTS — evidence preserved, not re-run"; return 0; fi
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-110)"
}
echo "=== 1. three circle cells, fresh pool  $(date +%H:%M:%S)"
for S in 42345 42346 42347; do run $OUT/circle_seed$S $BASE $AP2 --driver circle --seed $S --log-obs-v1; done
echo "=== 2. disjointness: new pool vs benchmark, then new pool vs the OLD validation pool"
$PY scripts/rsl_rl/test_ap_scene_disjoint.py --validation p3_results/sprint1_confirm_42345/circle_seed42345 p3_results/sprint1_confirm_42345/circle_seed42346 p3_results/sprint1_confirm_42345/circle_seed42347 2>&1 | tail -3
$PY scripts/rsl_rl/test_ap_scene_disjoint.py --benchmark p3_results/phaseC/validation/circle_seed22345 p3_results/phaseC/validation/circle_seed22346 p3_results/phaseC/validation/circle_seed22347 --validation p3_results/sprint1_confirm_42345/circle_seed42345 p3_results/sprint1_confirm_42345/circle_seed42346 p3_results/sprint1_confirm_42345/circle_seed42347 2>&1 | tail -3
echo "=== 3. offline scoring, v1 vs the winner d_hiinf, paired Tango  $(date +%H:%M:%S)"
$PY /mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/confirm_score.py 2>&1 | grep -v Warning | tee $OUT/confirm_score.txt
echo "=== done  $(date +%H:%M:%S)"
