#!/usr/bin/env bash
# STEP32 / Phase 0 chain: wait for the LD-1 pilot regeneration, assert the axis is
# labels-only, retrain Phase C (protocol UNCHANGED from STEP23), report, spot-check.
# Stops at the identity assert if postures/renders differ (exit 2).
cd /mnt/data/isaac_so_arm101
NEW=/mnt/data/datasets/p4/pilot_5k_ld1
OLD=/mnt/data/datasets/p4/pilot_5k
OUT=p3_results/p4_pilot_ld1
REF="p3_results/p4_smoke_p2/20260902_161605_phasec_seed20260901 p3_results/p4_smoke_p2/20260902_162126_phasec_seed20260902 p3_results/p4_smoke_p2/20260902_162647_phasec_seed20260903"
PY=.venv/bin/python
echo "chain start $(date +%H:%M:%S)"
# 1. wait for the generator: report.json is written last; then require the npz to be stable.
until [ -f $NEW/report.json ]; do sleep 60; done
S1=$(stat -c %s $NEW/isaac_smoke.npz); sleep 45; S2=$(stat -c %s $NEW/isaac_smoke.npz)
[ "$S1" = "$S2" ] || { sleep 60; }
echo "generator done $(date +%H:%M:%S)  npz $(stat -c %s $NEW/isaac_smoke.npz) bytes"
# 2. identity + census (STOP on failure)
python3 scripts/vision/p4_pilot_ld1_identity.py $OLD $NEW | tee $NEW/identity.txt
RC=${PIPESTATUS[0]}
if [ "$RC" != "0" ]; then echo "IDENTITY ASSERT FAILED rc=$RC -- STOPPING, axis is not labels-only"; exit 2; fi
# 3. Phase C, protocol unchanged: 3 seeds, 6000 steps, LR 3e-4, batch 32, eval every 250, ray offset
mkdir -p $OUT
for S in 20260901 20260902 20260903; do
  echo "=== phase c seed $S  $(date +%H:%M:%S) ==="
  $PY -u scripts/vision/p4_phase_c.py --phase c --data $NEW/isaac_smoke.npz --out-root $OUT \
      --launch-id phasec_seed$S --seed $S > $OUT/phasec_seed$S.log 2>&1 || echo "  phase c seed $S FAILED"
  grep -E "selected step|FAILED|Error|assert" $OUT/phasec_seed$S.log | tail -3
done
RUNS="$OUT/phasec_seed20260901 $OUT/phasec_seed20260902 $OUT/phasec_seed20260903"
# 4. report vs STEP23 Phase C
echo "=== report $(date +%H:%M:%S) ==="
$PY -u scripts/vision/p4_phase_c.py --phase report --data $NEW/isaac_smoke.npz --out-root $OUT \
    --launch-id report --runs $RUNS --gc2-ref-runs $REF > $OUT/report.log 2>&1 || echo "report FAILED"
# 5. spot-check (14 test frames as STEP23 + the three memorised train frames)
echo "=== spotcheck $(date +%H:%M:%S) ==="
$PY -u scripts/vision/p4_phase_c.py --phase spotcheck --data $NEW/isaac_smoke.npz --out-root $OUT \
    --launch-id spotcheck --runs $RUNS > $OUT/spotcheck.log 2>&1 || echo "spotcheck FAILED"
echo "PHASE0 CHAIN DONE $(date +%H:%M:%S)"
