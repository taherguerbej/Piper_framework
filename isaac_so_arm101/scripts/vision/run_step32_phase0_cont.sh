#!/usr/bin/env bash
# STEP32 chain continuation: steps 3-5 of run_step32_phase0.sh, entered after the posture
# assert PASSED and the render delta was quantified (LSB-level RTX nondeterminism; see
# HANDOFF_STEP32). Identical commands, identical protocol.
cd /mnt/data/isaac_so_arm101
NEW=/mnt/data/datasets/p4/pilot_5k_ld1
OUT=p3_results/p4_pilot_ld1
REF="p3_results/p4_smoke_p2/20260902_161605_phasec_seed20260901 p3_results/p4_smoke_p2/20260902_162126_phasec_seed20260902 p3_results/p4_smoke_p2/20260902_162647_phasec_seed20260903"
PY=.venv/bin/python
mkdir -p $OUT
for S in 20260901 20260902 20260903; do
  echo "=== phase c seed $S  $(date +%H:%M:%S) ==="
  [ -f $OUT/phasec_seed$S/result.json ] && { echo "  done already"; continue; }
  rm -rf $OUT/phasec_seed$S
  $PY -u scripts/vision/p4_phase_c.py --phase c --data $NEW/isaac_smoke.npz --out-root $OUT \
      --launch-id phasec_seed$S --seed $S > $OUT/phasec_seed$S.log 2>&1 || echo "  phase c seed $S FAILED"
  grep -E "selected step|FAILED|Error|assert" $OUT/phasec_seed$S.log | tail -3
done
RUNS="$OUT/phasec_seed20260901 $OUT/phasec_seed20260902 $OUT/phasec_seed20260903"
echo "=== report $(date +%H:%M:%S) ==="; rm -rf $OUT/report
$PY -u scripts/vision/p4_phase_c.py --phase report --data $NEW/isaac_smoke.npz --out-root $OUT \
    --launch-id report --runs $RUNS --gc2-ref-runs $REF > $OUT/report.log 2>&1 || echo "report FAILED"
echo "=== spotcheck $(date +%H:%M:%S) ==="; rm -rf $OUT/spotcheck
$PY -u scripts/vision/p4_phase_c.py --phase spotcheck --data $NEW/isaac_smoke.npz --out-root $OUT \
    --launch-id spotcheck --runs $RUNS > $OUT/spotcheck.log 2>&1 || echo "spotcheck FAILED"
echo "PHASE0 CHAIN DONE $(date +%H:%M:%S)"
