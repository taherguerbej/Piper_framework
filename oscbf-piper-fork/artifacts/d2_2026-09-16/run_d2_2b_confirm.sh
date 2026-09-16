#!/usr/bin/env bash
# D2-2b CONFIRMATION on the registered promotion pool 62345/62346/62348 (D2_2_REACH_PREREG §7; amendments 3, 4 and DRAFT 5 in force).
# Identical to run_d2_2a_reach600.sh except the cell seeds and the root. Gate 6.1 stays on 22345 vs D2-1c (harness wiring, pool-independent).
# NOT LAUNCHED by the agent (a veto fired on the dev pool; prereg §4 (iii) = stop and report). Hand-back line in HANDOFF_STEP108.
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
V5R=$I/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag --stop-gate claim --stop-vf-hat-max 1.2 --stop-rule vf_hat"
TASK="--task Isaac-Dual-Piper-Search-v5S-vel15"
D2ON="--best-return best --d2-return-steps 400 --d2-ramp-rad 0.005 --d2-verify-vf-hat-lo 0.0"
D2OFF="--best-return off --d2-return-steps 400 --d2-settle-steps 30 --d2-verify-steps 60"
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
OUT=$I/p3_results/d2_2b_confirm_62345; mkdir -p $OUT; A=/mnt/data/oscbf-piper-fork/artifacts/d2_2026-09-16
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
sha256sum scripts/rsl_rl/ap1_osc.py > $OUT/source_sha256.txt
run() { local O=$1; shift
  if [ -f "$O/ap1_osc.json" ]; then echo "=== $O EXISTS — evidence preserved, not re-run"; return 0; fi
  [ -d "$O" ] && { echo "=== $O is a PARTIAL cell — remove by hand, refusing"; return 1; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-110)"
}
echo "=== 1. no-op gate (default task, sweep)  $(date +%H:%M:%S)"
run $OUT/noop_check $NOOP_BASE $NOOP_SWEEP
$PY -u scripts/rsl_rl/stage0_noop_gate.py $I/p3_results/ap31/radial/bitid_default_seed12345 $OUT/noop_check > $OUT/noop_gate.txt 2>&1
echo "   $(grep -E 'PASS|FAIL' $OUT/noop_gate.txt | tail -1)"; grep -q PASS $OUT/noop_gate.txt || { echo "NO-OP GATE FAILED"; exit 4; }
echo "=== 2. smoke: N=8, D2 on + reach, short schedule  $(date +%H:%M:%S)"
run $OUT/smoke_seed22346 $BASE $AP2 $TASK --num-envs 8 --ap2-steps 40 --ap2-horizon 20 --best-return best --d2-ramp-rad 0.005 --d2-return-steps 40 --d2-settle-steps 10 --d2-verify-steps 20 --d2-verify-vf-hat-lo 0.0 --d2-reach $V5R --d2-reach-steps 60 --driver circle --seed 22346
$PY - <<PYEOF || { echo "SMOKE FAILED — stop"; exit 5; }
import numpy as np
a = np.load("$OUT/smoke_seed22346/ap2.npz"); pe = np.load("$OUT/smoke_seed22346/per_env.npz")
assert a["exited"].shape[0] == 40 + 40 + 10 + 20 + 60, a["exited"].shape
lat = a["reach_latched"]; ra = a["reach_active"]; rs = int(a["reach_start_k"])
qR = pe["q_right"].astype(float); moved = np.abs(qR[rs:] - qR[rs]).max(axis=(0, 2))
print("   smoke OK: rows", a["exited"].shape[0], "| latched", int(lat.sum()), "of 8 | v5-R active rows", int(ra[rs:].sum()), "| right arm max |dq| in the reach window: latched", np.round(moved[lat], 3).tolist(), "not-latched", np.round(moved[~lat], 4).tolist(), "| reached", int((a["reach_reached_at"] >= 0).sum()))
assert lat.any(), "no env latched in the smoke"; assert (moved[lat] > 0.05).any(), "v5-R did not move a latched env's arm"; assert (moved[~lat] < 0.02).all(), "a NOT-latched env's right arm moved"
PYEOF
echo "=== 3. gate 6.1: reach flag on, D2 off, reach-steps 0, seed 22345 -> compare vs D2-1c  $(date +%H:%M:%S)"
run $OUT/gate61_seed22345 $BASE $AP2 $TASK $D2OFF --d2-reach $V5R --d2-reach-steps 0 --driver circle --seed 22345
D2_ROOT=$OUT $PY $A/reach_gate61.py 2>&1 | grep -v Warning | tee $OUT/gate61.txt
grep -q "GATE 6.1 PASS" $OUT/gate61.txt || { echo "GATE 6.1 FAILED — stop"; exit 6; }
echo "=== 4. six cells  $(date +%H:%M:%S)"
for S in 62345 62346 62348; do
  run $OUT/d2_seed$S  $BASE $AP2 $TASK $D2ON  --d2-reach $V5R --d2-reach-steps 600 --steps 1400 --driver circle --seed $S
  run $OUT/off_seed$S $BASE $AP2 $TASK $D2OFF --d2-reach $V5R --d2-reach-steps 600 --steps 1400 --driver circle --seed $S
done
echo "=== 5. score  $(date +%H:%M:%S)"
D2_ROOT=$OUT D2_SEEDS="62345 62346 62348" $PY $A/reach_score.py 2>&1 | grep -v Warning | tee $OUT/reach_score.txt
echo "=== 5b. amendment-5 scorer (in force only if amendment 5 is approved before this launch)"
D2_ROOT=$OUT D2_SEEDS="62345 62346 62348" $PY $A/reach_score_a5.py 2>&1 | grep -v Warning | tee $OUT/reach_score_a5.txt
echo "=== done  $(date +%H:%M:%S)"
