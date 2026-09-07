#!/usr/bin/env bash
# STEP52 (AP-3.0, "measure before training"): the Isaac cells. One Isaac process at a time.
# Executor = (o) exactly as STEP50/51 ran it (K=3 leaves, full 0.9 envelope, J6 free, barrier 5 %,
# kp 1.0, wmax 0.12, x4 raster); student = the retrained + D1d spec with the STEP52 (b)+(g) logging on
# (`student-gate-base-rd1d-diag`: same checkpoint, same gate, same latch -- the ONE axis is logging).
#
#   1. §1 bit-identity  -- the STEP50 wall cell re-run on the new code path with the setpoint OFF (must
#                          reproduce p3_results/ap1c/wall_j6free_A0.30_seed12345 array for array), then
#                          the same cell with K_R = 0.5 and a3 = -1/3 (r* = r0), whose only difference
#                          is the pull's own effect.
#   2. (b) + (g)        -- three stop rows on D4 (memory), 3 seeds: true_vf (the STEP51 protocol and the
#                          reference for Table 1 and the occluder map), vf_hat, claim.
#   3. (e)              -- A = 0.45 with the projection, 3 seeds.
#
# ~14 cells, ~15 min of GPU. Free RAM matters: one Isaac process wants ~6 GB, and this box has 15 GB
# with an editor and a browser in it -- check MemAvailable before starting a long chain.
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || { echo "CUDA unavailable"; exit 2; }
MEM=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
echo "MemAvailable ${MEM} MiB $([ "$MEM" -lt 6000 ] && echo '<-- LOW, close the editor/browser first')"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
OUT=p3_results/ap3
ONLY=${1:-all}

run() {
  local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" $BASE "$@" \
      > "$O/log.txt" 2>&1
  grep -E "AP2 \[|WALL |\[range\]|Traceback|ABORT" "$O/log.txt" | tail -3
}

if [ "$ONLY" = all ] || [ "$ONLY" = bitid ]; then
  run $OUT/bitid/aa_setpoint0_seed12345      --mode sweep --j6 free --amplitude 0.30 --seed 12345 --wall-aware
  # the pull's own effect, 3 seeds against the same 3 seeds of the STEP50 cell (p3_results/ap1c/wall_*)
  for S in 12345 12346 12347; do
    run $OUT/bitid/setpoint_kr0.5_hold_seed$S --mode sweep --j6 free --amplitude 0.30 --seed $S --wall-aware \
        --range-setpoint 0.5
  done
  # CAN the executor execute a3 at all? a3 = +1 asks for r* = 1.10 r0 sustained, a3 = -1 for 0.95 r0.
  # This is the third dimension's executed-vs-commanded, which (c)'s geometry alone cannot answer.
  run $OUT/bitid/setpoint_a3out_seed12345 --mode sweep --j6 free --amplitude 0.30 --seed 12345 --wall-aware \
      --range-setpoint 0.5 --a3 1.0
  run $OUT/bitid/setpoint_a3in_seed12345  --mode sweep --j6 free --amplitude 0.30 --seed 12345 --wall-aware \
      --range-setpoint 0.5 --a3 -1.0
fi

AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --student-spec student-gate-base-rd1d-diag \
 --driver memory --ap2-steps 300 --ap2-horizon 150 --ap2-post 60"
if [ "$ONLY" = all ] || [ "$ONLY" = stop ]; then
  for S in 12345 12346 12347; do for R in true_vf vf_hat claim; do
    run $OUT/stop/${R}_seed$S $AP2 --seed $S --stop-rule $R
  done; done
fi

# (f) the executor-aware ceiling and BC teacher. Its STOP is (p)'s, so it is run AFTER (b) decides:
#     STOP=claim bash scripts/rsl_rl/run_ap3_step52.sh f
if [ "$ONLY" = f ]; then
  for S in 12345 12346 12347; do
    run $OUT/f_ceiling/planner_${STOP:-true_vf}_seed$S $AP2 --driver planner --seed $S --stop-rule "${STOP:-true_vf}"
  done
fi

# (a) the watchable episode: contact sheets for one D4 SUCCESS beyond the transient and one FAILURE,
#     at the configurations STEP51 §2.1 names (seed 12345: env 90 succeeded at k=129, env 73 never did).
#     The env's leaves and target follow the env INDEX, so this is a 128-env run with two envs dumped;
#     a live viewer session is the same command with --viewer --viewer-env 90 and a small --num-envs.
if [ "$ONLY" = a ]; then
  run $OUT/a_episode/memory_seed12345 $AP2 --driver memory --seed 12345 --stop-rule "${STOP:-true_vf}" \
      --dump-envs 90,73 --dump-every 10
fi

if [ "$ONLY" = all ] || [ "$ONLY" = e ]; then
  for S in 12345 12346 12347; do
    run $OUT/e_amax/j6free_A0.45_seed$S --mode sweep --j6 free --amplitude 0.45 --seed $S --wall-aware
  done
fi
echo "STEP52 CELLS DONE $(date +%H:%M:%S)"
