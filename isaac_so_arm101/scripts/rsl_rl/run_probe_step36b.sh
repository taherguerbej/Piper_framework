#!/usr/bin/env bash
# STEP36 / B, second pass: N=256 stalled at the first render (VRAM 7.6/8.15 GB, 12% GPU, 0% CPU,
# nothing after "Completed setting up the environment" for 9 min; killed), and 512 cannot fit if
# 256 does not. Probe 128 to locate the ceiling, then the two 50-frame pilot replays (env
# spacing 2.5 and 12.0) with the settle-based gravity compensation.
cd /mnt/data/isaac_so_arm101
ROOT=p3_results/v5s_noise/probe_step36
run() { OUT=$ROOT/$1; shift; rm -rf $OUT; mkdir -p $OUT; echo "=== $OUT start $(date +%H:%M:%S) ===";
  timeout 420 .venv/bin/python -u scripts/rsl_rl/v5s_render_probe.py --outdir $OUT "$@" > $OUT/log.txt 2>&1; echo "    exit $? end $(date +%H:%M:%S)";
  grep "^\[cost\]\|^\[K\]\|^\[live\|^\[pilot\|^    student\|Traceback\|CUDA out of memory\|ABORT" $OUT/log.txt | cut -c1-400; }
run N128 --num-envs 128 --steps 200
run N64_replay_sp2p5 --num-envs 64 --steps 0 --warmup 0 --skip-rollout --xcheck-pilot 50
run N64_replay_sp12  --num-envs 64 --steps 0 --warmup 0 --skip-rollout --xcheck-pilot 50 --env-spacing 12.0
echo "ALL DONE $(date +%H:%M:%S)"
