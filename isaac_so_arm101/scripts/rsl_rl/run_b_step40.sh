#!/usr/bin/env bash
# STEP40 / B chain after B0: loader checks (v5-S, v5-R), B1 (v5-R acceptance reproduction at its own
# settings), then B3 (Phase 1b) x 3 seeds. Waits for B0 to release the GPU.
cd /mnt/data/isaac_so_arm101
while ! grep -q "ALL DONE" p3_results/v5s_noise/phase14_b0.log; do sleep 10; done
V5S=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
V5R=logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt
ROOT=p3_results/v5s_noise
echo "=== loader check v5-S $(date +%H:%M:%S)"; timeout 400 .venv/bin/python -u scripts/rsl_rl/check_policy_loader.py --task Isaac-Dual-Piper-Search-v5S --checkpoint $V5S --runner-cfg DualPiperV5SPPORunnerCfg > $ROOT/B_loader_v5s.log 2>&1; grep "loader-check\|Traceback" $ROOT/B_loader_v5s.log
echo "=== loader check v5-R $(date +%H:%M:%S)"; timeout 400 .venv/bin/python -u scripts/rsl_rl/check_policy_loader.py --task Isaac-Dual-Piper-Reach-v5R-j5clip --checkpoint $V5R --runner-cfg DualPiperV5RJ5ClipPPORunnerCfg > $ROOT/B_loader_v5r.log 2>&1; grep "loader-check\|Traceback" $ROOT/B_loader_v5r.log
OUT=$ROOT/B1_v5r_repro; rm -rf $OUT; mkdir -p $OUT; echo "=== B1 eval_v5r $(date +%H:%M:%S)"
timeout 1200 .venv/bin/python -u scripts/rsl_rl/eval_v5r.py --task Isaac-Dual-Piper-Reach-v5R-j5clip --checkpoint $V5R --outdir $OUT > $OUT/log.txt 2>&1; echo "    end $(date +%H:%M:%S) $(grep -c Traceback $OUT/log.txt) tracebacks"
python3 -c "import json;d=json.load(open('$OUT/v5r_acceptance.json'));print('B1 static_left success_at_3cm = %.4f  settled_err %.4f' % (d['static_left']['success_at_3cm'], d['static_left']['settled_err_m']))" 2>&1
for S in 12345 12346 12347; do
  OUT=$ROOT/B3_phase1b_seed$S; rm -rf $OUT; mkdir -p $OUT; echo "=== B3 seed $S $(date +%H:%M:%S)"
  timeout 900 .venv/bin/python -u scripts/rsl_rl/v5s_phase1b.py --v5r-ckpt $V5R --seed $S --outdir $OUT > $OUT/log.txt 2>&1; echo "    end $(date +%H:%M:%S) $(grep -c Traceback $OUT/log.txt) tracebacks"
  grep "^\[p1b\]" $OUT/log.txt | cut -c1-600; grep -A6 Traceback $OUT/log.txt | tail -4 | cut -c1-200
done
echo "ALL DONE $(date +%H:%M:%S)"
