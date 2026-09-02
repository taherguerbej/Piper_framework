#!/usr/bin/env bash
# STEP27 phase driver. One launch dir per variant x seed (standing rule).
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
ROOT=p3_results/v5s_noise
shift_args="$@"
for spec in $SPECS; do
  var=${spec%%:*}; seed=${spec##*:}
  OUT=$ROOT/${var}_seed${seed}
  if [ -f "$OUT/v5s_gate.json" ]; then echo "SKIP $var seed $seed (done)"; continue; fi
  rm -rf $OUT; mkdir -p $OUT
  echo "=== $var seed $seed  start $(date +%H:%M:%S) ==="
  .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint $CK --seed $seed \
      --variant $var $EXTRA --outdir $OUT > $OUT/log.txt 2>&1 || true
  python3 - "$OUT" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1]+'/v5s_gate.json'))
    g=d['gate']; print("    ratio %.4f  mov %.4f  sta %.4f  %s" % (
        g['ratio'], d['moving']['in_view_frac'], d['static']['in_view_frac'],
        'PASS' if g['passed'] else 'FAIL'))
except Exception as e: print("    FAILED:",e)
PY
done
echo "PHASE DONE $(date +%H:%M:%S)"
