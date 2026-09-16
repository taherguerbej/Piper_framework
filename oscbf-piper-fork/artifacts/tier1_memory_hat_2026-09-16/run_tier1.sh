#!/usr/bin/env bash
# Tier 1 — estimated-visibility memory driver, WINDOW LENGTH ONLY (AP_DIAGNOSTICS_PREREG_2026-09-15.md §Tier 1).
# Runs from the ISOLATED worktree (patched ap1_osc.py + ap_estimated_memory.py); the pinned tree is untouched.
# One Isaac process at a time. Stages: 1 no-op gate (legacy sweep path bit-identical) -> 2 hat-mode smoke (N=8) ->
# 3 six cells W=3 / W=30 x validation seeds 22345-7 -> 4 CPU readout (paired Tango vs circle and long vs short).
# Aborts at the first failed gate. NOT LAUNCHED by the agent; hand-back line in HANDOFF_STEP94.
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
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
OUT=$I/p3_results/tier1_memory_hat_2026-09-16; mkdir -p $OUT
ART=/mnt/data/oscbf-piper-fork/artifacts/tier1_memory_hat_2026-09-16
if pgrep -f '[a]p1_osc.py|[t]rain_ap.py|ap_phase_d_[g]rid.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
sha256sum scripts/rsl_rl/ap1_osc.py scripts/rsl_rl/ap_estimated_memory.py > $OUT/source_sha256.txt
run() { local O=$1; shift
  if [ -e "$O" ]; then echo "=== $O EXISTS — evidence preserved, not re-run"; return 0; fi
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-120)"
}
echo "=== 1. no-op gate (legacy sweep path)  $(date +%H:%M:%S)"
run $OUT/noop_check $NOOP_BASE $NOOP_SWEEP
$PY -u scripts/rsl_rl/stage0_noop_gate.py $I/p3_results/ap31/radial/bitid_default_seed12345 $OUT/noop_check > $OUT/noop_gate.txt 2>&1
echo "   $(grep -E 'PASS|FAIL' $OUT/noop_gate.txt | tail -1)"
grep -q 'PASS' $OUT/noop_gate.txt || { echo "NO-OP GATE FAILED — stop, do not run the cells"; exit 4; }
echo "=== 2. hat-mode smoke (N=8, W=30, validation seed 22346, 40 steps)  $(date +%H:%M:%S)"
run $OUT/smoke_hat_W30_seed22346 $BASE $AP2 --num-envs 8 --ap2-steps 40 --ap2-horizon 20 --ap2-post 10 --driver memory --vf-source hat --mem-window 30 --seed 22346 --log-obs-v1
$PY - <<PYEOF || { echo "SMOKE FAILED — stop"; exit 5; }
import numpy as np, json
z = np.load("$OUT/smoke_hat_W30_seed22346/estimated_memory.npz"); r = json.load(open("$OUT/smoke_hat_W30_seed22346/ap1_osc.json"))
em, ap2 = r["estimated_memory"], r["ap2"]
W, D, P = em["window_transitions"], ap2["drive_steps"], ap2["post_steps"]
assert em["vf_source"] == "hat" and W == 30, em
# the ap2 loop runs drive_steps + post_steps rows (ap1_osc.py total = drive_end + ap2_post); 2026-09-16 correction,
# the original gate asserted == 40 (drive only) and failed on a correct 50-row trace. Derived, not hardcoded.
assert z["eligible"].shape[0] == D + P, (z["eligible"].shape, D, P)
assert np.isfinite(z["gradient"]).all(), int((~np.isfinite(z["gradient"])).sum())
assert not z["eligible"][D:].any(), "post-drive rows must be inert (driving mask k < ap2_steps)"
assert not z["eligible"][:W].any(), "window must not report ready before W transitions"
print("   smoke OK: rows", z["eligible"].shape[0], "= drive", D, "+ post", P,
      "| eligible", int(z["eligible"].sum()), "floor-pass", int(z["floor_pass"].sum()),
      "| first eligible row", int(z["eligible"].any(axis=1).argmax()))
PYEOF
echo "=== 3. six cells  $(date +%H:%M:%S)"
for W in 3 30; do for S in 22345 22346 22347; do
  run $OUT/hat_W${W}_seed${S} $BASE $AP2 --driver memory --vf-source hat --mem-window $W --seed $S --log-obs-v1
done; done
echo "=== 4. CPU readout  $(date +%H:%M:%S)"
cd /mnt/data/oscbf-piper-fork/tools && OMP_NUM_THREADS=1 $PY -u $ART/tier1_readout.py --out $OUT/tier1_readout.json 2>&1 | grep -v Warning | tee $OUT/tier1_readout.txt
echo "=== done  $(date +%H:%M:%S)"
