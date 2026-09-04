#!/usr/bin/env bash
# STEP39 / A: P1a-student re-run, 3 seeds, both conditions, with per-step logging for the release-gate mask.
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
ROOT=p3_results/v5s_noise
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
for S in 12345 12346 12347; do
  OUT=$ROOT/A_student_seed$S; rm -rf $OUT; mkdir -p $OUT; echo "=== $OUT start $(date +%H:%M:%S) ==="
  timeout 900 .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint $CK --outdir $OUT --dump-per-env --num-envs 128 --regime R-deploy --start-pose home --right-anchor-q $REST --seed $S --variant student --render --env-spacing 12.0 > $OUT/log.txt 2>&1 || true
  echo "    end $(date +%H:%M:%S)  $(grep -c Traceback $OUT/log.txt) tracebacks"; grep "in_view_frac  " $OUT/log.txt
done
echo "ALL DONE $(date +%H:%M:%S)"
