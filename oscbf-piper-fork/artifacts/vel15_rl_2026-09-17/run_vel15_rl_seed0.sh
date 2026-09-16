#!/usr/bin/env bash
# VEL15_RL_PREREG_2026-09-17.md — SEED 0 (wd1_wt0 on Isaac-Dual-Piper-Search-v5S-vel15, I=2000, N=128; the Phase-D pins otherwise).
# Stages: 0 gates must have PASSED (run_gates.sh: RL-env no-op smoke, vel15 smoke, disjointness on the initial starts) -> 1 train
# (~3.5 h, GPU exclusive) -> 2 full disjointness on train_starts.npz + health readout -> 3 harness no-op gate -> 4 six validation cells
# (3 under first_stop_v1 = 1.036 PRIMARY, 3 under acceptance_v2 = 1.2 SECONDARY; --driver policy) -> 5 readout + plateau record.
# NOT the Phase-D grid launcher (its plan pins the 0.15 grid and the 0.15 validation circle). Launched only on the operator's word.
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
A=/mnt/data/oscbf-piper-fork/artifacts/vel15_rl_2026-09-17
ROOT=p3_results/vel15_rl_2026-09-17; POL=$ROOT/wd1_wt0_seed0; TASK=Isaac-Dual-Piper-Search-v5S-vel15
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"; COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag --stop-gate claim --stop-rule vf_hat --log-obs-v1"
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py|[a]p_rl_smoke\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
echo "=== 0. gates  $(date +%H:%M:%S)"
grep -q "DISJOINT PASS" $ROOT/gates/disjoint_30000.txt || { echo "gate (c) disjointness did not PASS -- refusing"; exit 4; }
for g in smoke_default_22345 smoke_vel15_22345; do [ -f $ROOT/gates/$g/summary.json ] || { echo "gate $g missing -- refusing"; exit 4; }; done
$PY - <<'PYEOF' || { echo "gate (b) below the Phase-C bar -- refusing"; exit 4; }
import json; r = json.load(open("/mnt/data/isaac_so_arm101/p3_results/vel15_rl_2026-09-17/gates/smoke_vel15_22345/summary.json"))
assert r["start_vf_identical_envs"] == 128 and r["start_left_q_identical_envs"] == 128, r
# Gate (b) = the HARD clauses only (operator, 09-17 01:45): exact scene draw 128/128 and the first-episode TRUE-vf trace at the Phase-C level
# (physics-determined; it is what would move if --task did anything but change the plant). The first-episode agreement count is downstream of
# the perception churn (its disagreements are stop-timing shifts) and is REPORTED as a diagnostic with its decomposition, never gated on.
assert r["vf_trace_max_abs_diff_median_over_envs"] < 1e-6 and r["vf_trace_max_abs_diff_p90"] < 1e-3, r
print("   diagnostic (not a gate): first episodes agree", r["first_episode_stop_and_bucket_agree"], "(default path 106/128, Phase-C confirm 102/128; vel15 disagreements = 19 same-bucket shifts <= 15, 4 larger, 3 stop/timeout boundaries, 1 CORRECT/FALSE flip)")
print("   gates OK:", r["first_episode_stop_and_bucket_agree"], "first episodes agree; starts 128/128")
PYEOF
sha256sum scripts/rsl_rl/train_ap.py scripts/rsl_rl/ap_rl_env.py scripts/rsl_rl/ap_rl_episode.py scripts/rsl_rl/ap_rl_action.py scripts/rsl_rl/ap_osc.py scripts/rsl_rl/ap1_osc.py > $ROOT/source_sha256_seed0.txt
echo "=== 1. train seed 0  $(date +%H:%M:%S)"
if [ -f $POL/train/summary.json ]; then echo "   $POL/train EXISTS -- not re-trained"; else
  mkdir -p $POL
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/train_ap.py --w-dense 1.0 --w-time 0.0 --training-seed 0 --iters 2000 --num-envs 128 --task $TASK --outdir $POL/train > $POL/train.log 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback $POL/train.log)  $(grep -o '"s_per_iter": [0-9.]*' $POL/train.log | head -1)"
fi
[ -f $POL/train/model_2000.pt ] || { echo "no model_2000.pt -- stop"; exit 5; }
echo "=== 2. full disjointness + health  $(date +%H:%M:%S)"
V=""; for s in 22345 22346 22347; do V="$V p3_results/first_stop_v1_vel15_2026-09-17/circle_seed$s"; done   # the three CIRCLE cells = the 384 pool scenes once (random shares them; Phase D did the same)
$PY -u scripts/rsl_rl/test_ap_scene_disjoint.py --train $POL/train/train_starts.npz --validation $V 2>&1 | grep -v Warning | tee $POL/disjoint_full.txt
grep -q "DISJOINT PASS" $POL/disjoint_full.txt || { echo "FULL DISJOINTNESS FAILED -- the read is contaminated; stop"; exit 6; }
cd /mnt/data/oscbf-piper-fork && $PY tools/ap_phase_d_health.py $I/$POL --out $I/$POL/health.json 2>&1 | grep -v Warning | tail -15 | tee $I/$POL/health.txt; cd $I
echo "=== 3. harness no-op gate  $(date +%H:%M:%S)"
G=$ROOT/noop_check; if [ ! -f $G/ap1_osc.json ]; then mkdir -p $G; $PY -u scripts/rsl_rl/ap1_osc.py --outdir $G $NOOP_BASE $NOOP_SWEEP > $G/log.txt 2>&1; fi
$PY -u scripts/rsl_rl/stage0_noop_gate.py $I/p3_results/ap31/radial/bitid_default_seed12345 $G > $ROOT/noop_gate.txt 2>&1
echo "   $(grep -E 'PASS|FAIL' $ROOT/noop_gate.txt | tail -1)"; grep -q PASS $ROOT/noop_gate.txt || { echo "NO-OP GATE FAILED"; exit 7; }
echo "=== 4. validation: 3 cells under 1.036 (primary) + 3 under 1.2 (secondary)  $(date +%H:%M:%S)"
for S in 22345 22346 22347; do
  for R in v1:1.036 v2:1.2; do rule=${R%%:*}; hi=${R##*:}; O=$POL/validation_${rule}_seed$S
    if [ -f $O/ap1_osc.json ]; then echo "   $O EXISTS"; continue; fi
    mkdir -p $O; echo "=== $O  $(date +%H:%M:%S)"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir $O $BASE $AP2 --task $TASK --stop-vf-hat-max $hi --driver policy --policy-ckpt $I/$POL/train/model_2000.pt --seed $S > $O/log.txt 2>&1
    echo "   exit $?  tracebacks $(grep -c Traceback $O/log.txt)"
  done
done
echo "=== 5. readout (VEL15_RL_PREREG §3) + plateau record (§4)  $(date +%H:%M:%S)"
POLICY_DIR=$I/$POL $PY $A/vel15_rl_readout.py 2>&1 | grep -v Warning | tee $POL/readout.txt
echo "=== done  $(date +%H:%M:%S)"
