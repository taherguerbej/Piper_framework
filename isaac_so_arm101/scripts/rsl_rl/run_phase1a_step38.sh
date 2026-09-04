#!/usr/bin/env bash
# STEP38 / Phase 1a driver. One Isaac process at a time. Order: the cross-check run first (render-on,
# unfed, at the COMPARATOR's 2.5 m spacing -> must be bit-identical to D1r2n128_seed12345; it also
# yields cross-checks (a) and (c)), then the student variants at 12 m, the gap variants (static only),
# the injector model check, and one unfed render-on run at 12 m (the spacing's own effect size).
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
ROOT=p3_results/v5s_noise
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMMON="--checkpoint $CK --dump-per-env --num-envs 128 --regime R-deploy --start-pose home --right-anchor-q $REST"
run() {  # run <dirname> <extra args...>
  OUT=$ROOT/$1; shift
  if [ -f "$OUT/v5s_gate.json" ]; then echo "SKIP $OUT (done)"; return; fi
  rm -rf $OUT; mkdir -p $OUT
  echo "=== $OUT  start $(date +%H:%M:%S) ==="
  timeout 900 .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --outdir $OUT $COMMON "$@" > $OUT/log.txt 2>&1 || true
  echo "    end $(date +%H:%M:%S)  $(grep -c Traceback $OUT/log.txt) tracebacks"
  grep "^\[xcheck\|^\[dump\] static\|^\[render\]\|in_view_frac  STATIC\|in_view_frac  MOVING" $OUT/log.txt | cut -c1-300
}
run P1a_unfed_sp2p5_seed12345 --seed 12345 --variant none --render
for S in 12345 12346 12347; do
  run P1a_student_seed${S} --seed $S --variant student --render --env-spacing 12.0
done
for S in 12345 12346 12347; do
  run P1a_gap_bridge_seed${S} --seed $S --variant student-gap-bridge --render --env-spacing 12.0 --conditions static
  run P1a_gap_prior_seed${S}  --seed $S --variant student-gap-prior  --render --env-spacing 12.0 --conditions static
done
for S in 12345 12346 12347; do
  run P1a_injector_seed${S} --seed $S --variant V4b --env-spacing 12.0
done
run P1a_unfed_seed12345 --seed 12345 --variant none --render --env-spacing 12.0
echo "ALL DONE $(date +%H:%M:%S)"
