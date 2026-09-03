#!/usr/bin/env bash
# STEP30 driver: hand-eye ROTATION error swept into the WORLD hold, at TWO hold rates.
#   V9w*  -- hold on ALL no-target (V9's rate), world hold. Comparator: V9 (camera hold).
#   V7cw* -- hold on out-of-frustum only (V7c's rate), world hold. Comparator: V7cCAM.
# One launch dir per (variant x error x seed), the standing rule.
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
ROOT=p3_results/v5s_noise
run() {  # run <dirname> <extra args...>
  OUT=$ROOT/$1; shift
  if [ -f "$OUT/v5s_gate.json" ]; then echo "SKIP $OUT (done)"; return; fi
  rm -rf $OUT; mkdir -p $OUT
  echo "=== $OUT  start $(date +%H:%M:%S) ==="
  .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint $CK --outdir $OUT \
      "$@" > $OUT/log.txt 2>&1 || true
  python3 - "$OUT" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1]+'/v5s_gate.json')); g=d['gate']
    t=d['roll_distribution']['moving']['tracking_tight_theta_lt_15']['frac_of_samples']
    dg=d['injection_diagnostics_last_condition'] or {}
    print("    ratio %.4f  tightM %.4f  avail %.4f  err %.3f  errHELD %s" % (
        g['ratio'], t, dg.get('available_frac',float('nan')),
        dg.get('applied_bearing_err_deg_mean',float('nan')),
        ("%.3f"%dg['held_bearing_err_deg_mean']) if dg.get('held_bearing_err_deg_mean') else "--"))
except Exception as e: print("    FAILED:",e)
PY
}
# 0. THE COMPARATOR MUST NOT HAVE MOVED. V7c is the world hold at zero error and is on
#    disk from STEP27; re-run seed 12345 under the STEP30 code and demand bit-identity.
run _verify_V7c_repro3 --seed 12345 --variant V7c
for E in 0 5 10 20 45; do
  for S in 12345 12346 12347; do
    run V9w${E}_seed${S} --seed $S --variant V9 --hold world --handeye-err-deg $E
  done
done
for E in 5 10 20 45; do
  for S in 12345 12346 12347; do
    run V7cw${E}_seed${S} --seed $S --variant V7c --handeye-err-deg $E
  done
done
echo "SWEEP DONE $(date +%H:%M:%S)"
