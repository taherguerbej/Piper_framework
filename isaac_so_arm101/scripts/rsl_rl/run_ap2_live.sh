#!/usr/bin/env bash
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
O=p3_results/ap2/live_memory_seed12345; mkdir -p $O
export DISPLAY=:0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap1_osc.py --outdir $O --checkpoint $CK --num-envs 8 --right-anchor-q $REST \
  --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05 --mode ap2 --driver memory --j6 free --amplitude 0.30 --seed 12345 \
  --wall-aware --student-spec student-gate-base-rd1d --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
  --viewer --viewer-env partial --viewer-slow 6 --dump-envs partial --dump-every 10 > $O/log.txt 2>&1
