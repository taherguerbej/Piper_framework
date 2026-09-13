#!/usr/bin/env bash
# Phase A GPU cells (AP_PHASE_A_DESIGN_2026-09-12.md §6 / HANDOFF_STEP73 §6). BASE/AP2 are run_stage0b_mixed.sh:10-15
# verbatim -- the ONE axis per cell is the extra flag(s). One Isaac process at a time; run in the foreground.
#   run_phasea_cells.sh noop      # sweep reference re-run + stage0_noop_gate.py (after every ap1_osc.py edit)
#   run_phasea_cells.sh a4        # circle x 3 seeds, --target-source student --log-frame --log-obs-v1
#   run_phasea_cells.sh a2 [--target-source student]   # memory seed 12345 x 3 repeats (A/A on k1_mixed)
#   run_phasea_cells.sh a5 [--target-source student]   # random x 3 seeds
#   run_phasea_cells.sh a4adopt   # memory + oracle x 3 seeds under --target-source student (only if A4 adopts)
set -u
cd /mnt/data/isaac_so_arm101
PY="env -u PYTHONPATH .venv/bin/python"
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
OUT=p3_results/phaseA; mkdir -p $OUT
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 \
 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 \
 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 \
 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
 --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat"
# the bitid no-op reference's own flags (run_ap31_radial.sh:10-11): leaf-k 3, spec placement, v5s_handoff reset, sweep
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
run() { local O=$1; shift
  [ -f "$O/ap1_osc.json" ] && { echo "SKIP $O"; return; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)  MemAvail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-120)"
  grep -E "^\[strata\]|^\[direct-reset\]|^\[obs_v1\]|^\[driver\]" "$O/log.txt" | tail -4 | cut -c1-200
  grep -E "^  AP2 \[" "$O/log.txt" | tail -1 | cut -c1-160
}
M=${1:-help}; shift || true
case $M in
  noop)
    rm -rf $OUT/noop_check
    run $OUT/noop_check $NOOP_BASE $NOOP_SWEEP
    $PY -u scripts/rsl_rl/stage0_noop_gate.py p3_results/ap31/radial/bitid_default_seed12345 $OUT/noop_check | tail -6 ;;
  a4)
    for S in 12345 12346 12347; do run $OUT/a4_student/circle_seed$S $BASE $AP2 --driver circle --seed $S --target-source student --log-frame --log-obs-v1; done ;;
  a2)
    for R in 1 2 3; do run $OUT/a2_aa/memory_seed12345_rep$R $BASE $AP2 --driver memory --seed 12345 --log-obs-v1 "$@"; done ;;
  a5)
    for S in 12345 12346 12347; do run $OUT/a5_random/random_seed$S $BASE $AP2 --driver random --seed $S --log-obs-v1 "$@"; done ;;
  a4adopt)
    for D in memory oracle; do for S in 12345 12346 12347; do run $OUT/a4_student/${D}_seed$S $BASE $AP2 --driver $D --seed $S --target-source student --log-frame --log-obs-v1; done; done ;;
  *) echo "usage: $0 {noop|a4|a2|a5|a4adopt} [extra ap1_osc flags]"; exit 2 ;;
esac
echo "PHASE-A $M DONE $(date +%H:%M:%S)"
