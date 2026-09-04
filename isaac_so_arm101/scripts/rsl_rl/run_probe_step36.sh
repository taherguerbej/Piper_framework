#!/usr/bin/env bash
# STEP36 / B: cost probe at N in {16,64,256,512}; pilot replay (50 frames) at N=64 for two spacings.
cd /mnt/data/isaac_so_arm101
ROOT=p3_results/v5s_noise/probe_step36
run() { OUT=$ROOT/$1; shift; rm -rf $OUT; mkdir -p $OUT; echo "=== $OUT start $(date +%H:%M:%S) ===";
  timeout 900 .venv/bin/python -u scripts/rsl_rl/v5s_render_probe.py --outdir $OUT "$@" > $OUT/log.txt 2>&1; echo "    exit $? end $(date +%H:%M:%S)";
  grep "^\[cost\]\|^\[K\]\|^\[live\|^\[pilot\|^    student\|Traceback\|CUDA out of memory\|ABORT" $OUT/log.txt | cut -c1-400; }
run N16  --num-envs 16  --steps 200
run N64  --num-envs 64  --steps 200 --xcheck-pilot 50
run N256 --num-envs 256 --steps 200
run N512 --num-envs 512 --steps 200
run N64_spacing12 --num-envs 64 --steps 0 --warmup 0 --skip-rollout --xcheck-pilot 50 --env-spacing 12.0
echo "ALL DONE $(date +%H:%M:%S)"
