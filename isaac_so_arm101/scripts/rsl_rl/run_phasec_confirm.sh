#!/usr/bin/env bash
# Phase C confirmation chain after the 2026-09-13 design-audit amendments (one Isaac process at a time, validation seeds only):
#  1. ap_rl_isolation_smoke.py   N=8, seed 22346  (partial-reset isolation, forced timeout, finite assert, retry exhaustion)
#  2. no-op gate                  sweep reference cell vs ap31/radial/bitid_default_seed12345 (ap1_osc.py was edited)
#  3. policy evaluation path      F3's model_100.pt through --driver policy on VALIDATION seed 22345 + phasec_policy_path_check.py
#                                 + test_obs_v1_equivalence.py on that cell
#  4. ap_rl_smoke.py              N=128 circle, seed 22345, vs the validation circle cell (scene identity, first-episode agreement)
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 \
 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat"
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
OUT=p3_results/phaseC/confirm_2026-09-13; mkdir -p $OUT
run() { local O=$1; shift
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-120)"
}
echo "=== 1. isolation smoke  $(date +%H:%M:%S)"
$PY -u scripts/rsl_rl/ap_rl_isolation_smoke.py --num-envs 8 --scene-seed 22346 --outdir $OUT/isolation_smoke_seed22346 > $OUT/isolation_smoke_seed22346.log 2>&1
echo "   exit $?  $(grep -E '^\[iso\] (ALL PASS|FAILED)' $OUT/isolation_smoke_seed22346.log)"
echo "=== 2. no-op gate  $(date +%H:%M:%S)"
rm -rf $OUT/noop_check; run $OUT/noop_check $NOOP_BASE $NOOP_SWEEP
$PY -u scripts/rsl_rl/stage0_noop_gate.py p3_results/ap31/radial/bitid_default_seed12345 $OUT/noop_check > $OUT/noop_gate.txt 2>&1
echo "   $(grep -E 'PASS|FAIL' $OUT/noop_gate.txt | tail -1)"
echo "=== 3. policy path on validation 22345  $(date +%H:%M:%S)"
run $OUT/policy_f3_val22345 $BASE $AP2 --driver policy --policy-ckpt logs/rsl_rl/ap_v1/f3_wd1_wt0_seed0/model_100.pt --seed 22345 --log-obs-v1
$PY -u scripts/rsl_rl/phasec_policy_path_check.py $OUT/policy_f3_val22345 logs/rsl_rl/ap_v1/f3_wd1_wt0_seed0/model_100.pt > $OUT/policy_path_check.json 2>&1
echo "   path check: $(grep -E '"PASS"|max_abs_dir_diff' $OUT/policy_path_check.json | tr -d '\n')"
$PY -u scripts/rsl_rl/test_obs_v1_equivalence.py $OUT/policy_f3_val22345 > $OUT/obs_v1_equivalence.txt 2>&1
echo "   obs equivalence: exit $?  $(grep -E 'PASS|FAIL' $OUT/obs_v1_equivalence.txt | tail -2 | tr '\n' ' ')"
echo "=== 4. RL-env smoke vs validation circle 22345  $(date +%H:%M:%S)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap_rl_smoke.py --num-envs 128 --scene-seed 22345 --steps 301 --policy circle \
  --ref-cell p3_results/phaseC/validation/circle_seed22345 --outdir $OUT/smoke_circle_val22345 > $OUT/smoke_circle_val22345.log 2>&1
echo "   exit $?  $(grep -E 'first_episode_stop_and_bucket_agree|start_vf_identical_envs' $OUT/smoke_circle_val22345/summary.json | tr -d '\n ')"
echo "PHASE-C CONFIRM CHAIN DONE $(date +%H:%M:%S)"
