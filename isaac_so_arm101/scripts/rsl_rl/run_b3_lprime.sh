#!/usr/bin/env bash
# STEP43 / Task 1: B3 with the (l') freeze rule (within 3 cm AND settled |dEE| < 1 mm / 10 steps, timeout 150), base-frame latch, 3 seeds.
cd /mnt/data/isaac_so_arm101
V5R=logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt
for S in 12345 12346 12347; do
  OUT=p3_results/v5s_noise/B3lp_seed$S; rm -rf $OUT; mkdir -p $OUT; echo "=== $OUT start $(date +%H:%M:%S)"
  timeout 900 .venv/bin/python -u scripts/rsl_rl/v5s_phase1b.py --v5r-ckpt $V5R --seed $S --outdir $OUT --latch-mode base --post-success-hold > $OUT/log.txt 2>&1; echo "    end $(date +%H:%M:%S) $(grep -c Traceback $OUT/log.txt) tb"
  grep "^\[p1b\] latched\|^\[p1b\] freeze" $OUT/log.txt | cut -c1-500; grep -A6 Traceback $OUT/log.txt | tail -3 | cut -c1-200
done
echo "ALL DONE $(date +%H:%M:%S)"
