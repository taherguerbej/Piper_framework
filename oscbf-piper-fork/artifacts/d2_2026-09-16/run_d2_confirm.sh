#!/usr/bin/env bash
# U-VERIFY CONFIRMATION (USABLE_VIEW_V2_PREREG §5) on the fresh pool 62345/62346/62348 (D2 amendment 1). Same cells as D2-1b; Stages: 1 sweep no-op gate (ap1_osc.py was edited) -> 2 smoke N=8 short schedule ->
# 3 six cells: best x 3 seeds, inplace x 3 seeds, 128 envs, circle, acceptance_v2 (--stop-vf-hat-max 1.2) -> 4 offline scoring.
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 \
 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-vf-hat-max 1.2 --stop-rule vf_hat"
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
OUT=$I/p3_results/d2_confirm_62345; mkdir -p $OUT
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py|ap_phase_d_[g]rid\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
sha256sum scripts/rsl_rl/ap1_osc.py > $OUT/source_sha256.txt
run() { local O=$1; shift
  if [ -f "$O/ap1_osc.json" ]; then echo "=== $O EXISTS — evidence preserved, not re-run"; return 0; fi
  [ -d "$O" ] && { echo "=== $O is a PARTIAL cell — remove by hand, refusing"; return 1; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-110)"
}
echo "=== 1. no-op gate (sweep path, edited ap1_osc.py)  $(date +%H:%M:%S)"
run $OUT/noop_check $NOOP_BASE $NOOP_SWEEP
$PY -u scripts/rsl_rl/stage0_noop_gate.py $I/p3_results/ap31/radial/bitid_default_seed12345 $OUT/noop_check > $OUT/noop_gate.txt 2>&1
echo "   $(grep -E 'PASS|FAIL' $OUT/noop_gate.txt | tail -1)"
grep -q 'PASS' $OUT/noop_gate.txt || { echo "NO-OP GATE FAILED — stop"; exit 4; }
echo "=== 2. smoke: N=8, best, short schedule  $(date +%H:%M:%S)"
run $OUT/smoke_best_seed62346 $BASE $AP2 --num-envs 8 --ap2-steps 40 --ap2-horizon 20 --best-return best --d2-ramp-rad 0.005 --d2-return-steps 40 --d2-settle-steps 10 --d2-verify-steps 20 --driver circle --seed 62346
$PY - <<PYEOF || { echo "SMOKE FAILED — stop"; exit 5; }
import numpy as np
a = np.load("$OUT/smoke_best_seed62346/ap2.npz")
assert a["exited"].shape[0] == 40 + 40 + 10 + 20, a["exited"].shape
assert "d2_q_best" in a and a["d2_schedule"].tolist() == [40, 40, 10, 20], list(a.keys())[-8:]
ret = a["returning"]; hr = a["hold_run"]; vs = 40 + 40 + 10
assert (hr[vs][ret[vs]] == 0).all(), "hold counter not reset at verify start"
print("   smoke OK: rows", a["exited"].shape[0], "| returning envs", int(ret[-1].sum()), "| fallback", int(a["d2_best_fallback"].sum()), "| return reached", int(a["d2_return_reached"].sum()), "| verify fires", int((a["d2_verify_fire_k"] >= 0).sum()))
PYEOF
echo "=== 3. six cells  $(date +%H:%M:%S)"
for ARM in best inplace; do for S in 62345 62346 62348; do
  run $OUT/${ARM}_seed$S $BASE $AP2 --best-return $ARM --d2-return-steps 400 --d2-ramp-rad 0.005 --driver circle --seed $S
done; done
echo "=== 3b. disjointness: fresh pool vs benchmark, vs dev pool 22345-7, vs 42345-7  $(date +%H:%M:%S)"
FP="p3_results/d2_confirm_62345/best_seed62345 p3_results/d2_confirm_62345/best_seed62346 p3_results/d2_confirm_62345/best_seed62348"
$PY scripts/rsl_rl/test_ap_scene_disjoint.py --validation $FP 2>&1 | tail -1
$PY scripts/rsl_rl/test_ap_scene_disjoint.py --benchmark p3_results/phaseC/validation/circle_seed22345 p3_results/phaseC/validation/circle_seed22346 p3_results/phaseC/validation/circle_seed22347 --validation $FP 2>&1 | tail -1
$PY scripts/rsl_rl/test_ap_scene_disjoint.py --benchmark p3_results/sprint1_confirm_42345/circle_seed42345 p3_results/sprint1_confirm_42345/circle_seed42346 p3_results/sprint1_confirm_42345/circle_seed42347 --validation $FP 2>&1 | tail -1
echo "=== 3c. best vs inplace share scenes? (start states must match per seed)"
$PY - <<PYEOF
import numpy as np
for s in (62345, 62346, 62348):
    b = np.load("$OUT/best_seed%d/start_state.npz" % s); i = np.load("$OUT/inplace_seed%d/start_state.npz" % s)
    print("   seed", s, "same scenes:", bool(np.allclose(b["vf"], i["vf"]) and np.allclose(b["left_q"], i["left_q"])))
PYEOF
echo "=== 4. offline scoring: registered d2_score (acceptance_v2) then the CONFIRMATION uverify_score  $(date +%H:%M:%S)"
D2_ROOT=$OUT D2_SEEDS=62345,62346,62348 $PY /mnt/data/oscbf-piper-fork/artifacts/d2_2026-09-16/d2_score.py 2>&1 | grep -v Warning | tee $OUT/d2_score.txt
D2_ROOT=$OUT D2_SEEDS=62345,62346,62348 $PY /mnt/data/oscbf-piper-fork/artifacts/d2_2026-09-16/uverify_score.py 2>&1 | grep -v Warning | tee $OUT/uverify_score.txt
echo "=== done  $(date +%H:%M:%S)"
