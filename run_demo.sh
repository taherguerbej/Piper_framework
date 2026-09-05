#!/usr/bin/env bash
# ONE COMMAND: the full sim-v1 Phase 1b demo -- Isaac Sim viewer + the wrist-CAMERA window, on :0.
#
#   ./run_demo.sh            loop episodes until ESC (press ESC with the wrist-camera window focused)
#   ./run_demo.sh 3          run 3 episodes, then exit by itself
#   SEED=7 ./run_demo.sh 1   different target draw
#
# Target box (root frame, m). DEFAULT here = x 0.35-0.45: shifted 5-10 cm farther from the arms and the camera than
# the frozen sim-v1 box (x 0.25-0.40) at the SAME reacher precision (N=32: err at freeze 2.7 / 3.6 mm med/p90 vs
# 2.2 / 3.6-4.0). Farther still costs precision: x 0.40-0.48 gives 4.4 / 7.8 mm (3.4 / 5.9 with z 0.25-0.38).
#   TARGET_X="0.25 0.40" ./run_demo.sh      the frozen sim-v1 configuration (v5-R's trained box)
#   TARGET_X="0.40 0.48" ./run_demo.sh      farther, lower precision; TARGET_Y / TARGET_Z override the other axes
#
# What opens: (1) the Isaac Sim viewer (both arms, red target sphere) and (2) the wrist-camera window
# "Phase 1b live -- wrist camera" with the student overlays and the status lines. One summary line per
# episode prints here. Isaac takes ~60 s to start before anything appears. Details: RUN_DEMO.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC="$ROOT/isaac_so_arm101"
PY="$ISAAC/.venv/bin/python"
V5S="$ISAAC/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt"
V5R="$ISAAC/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt"
STUDENT="$ISAAC/p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt"   # hard-coded in v5s_student_adapter.py, no flag
HOMING="/mnt/data/oscbf-piper-fork/oscbf/robot_ops/homing.py"                                     # read by absolute path (operator_home_check.py)
EPISODES="${1:-0}"
SEED="${SEED:-4343}"
TARGET_X="${TARGET_X:-0.35 0.45}"; TARGET_Y="${TARGET_Y:-}"; TARGET_Z="${TARGET_Z:-}"   # TARGET_X="" = the cfg's trained box
BOX_ARGS=(); [ -n "$TARGET_X" ] && BOX_ARGS+=(--target-x $TARGET_X); [ -n "$TARGET_Y" ] && BOX_ARGS+=(--target-y $TARGET_Y); [ -n "$TARGET_Z" ] && BOX_ARGS+=(--target-z $TARGET_Z)
export DISPLAY="${DISPLAY:-:0}"

# ---- preflight: everything the frozen checkout does NOT carry must be on disk
for f in "$PY" "$V5S" "$V5R" "$STUDENT" "$HOMING"; do
  [ -e "$f" ] || { echo "run_demo: missing $f" >&2; exit 2; }
done
if pgrep -f '[v]5s_phase1b.py' >/dev/null; then
  echo "run_demo: a demo is already running (one Isaac process fits on this GPU) -- stop it first" >&2; exit 3
fi
if ! DISPLAY="$DISPLAY" xdpyinfo >/dev/null 2>&1; then
  echo "run_demo: no X display at $DISPLAY (the viewer and the camera window need one)" >&2; exit 4
fi
AVAIL_MB=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
[ "$AVAIL_MB" -ge 6000 ] || echo "run_demo: WARNING only ${AVAIL_MB} MB RAM available (the live run wants ~5 GB GPU + ~6 GB RAM)" >&2

OUT="$ISAAC/p3_results/v5s_noise/live_demo"; mkdir -p "$OUT"   # required by the parser; nothing is written in live mode
BOX_TXT="the cfg's trained box (x 0.25-0.40)"; [ -n "$TARGET_X$TARGET_Y$TARGET_Z" ] && BOX_TXT="${TARGET_X:+x=($TARGET_X) }${TARGET_Y:+y=($TARGET_Y) }${TARGET_Z:+z=($TARGET_Z) }(trained: x 0.25-0.40 y -0.30..-0.05 z 0.25-0.45)"
echo "run_demo: viewer + wrist camera on $DISPLAY, seed $SEED, episodes ${EPISODES} (0 = until ESC), target box: $BOX_TXT. Starting Isaac (~60 s)..."
cd "$ISAAC"
exec "$PY" -u scripts/rsl_rl/v5s_phase1b.py \
  --v5s-ckpt "$V5S" --v5r-ckpt "$V5R" \
  --seed "$SEED" --outdir "$OUT" \
  --latch-mode base --post-success-hold --freeze-dwell 300 \
  --live --live-episodes "$EPISODES" \
  "${BOX_ARGS[@]}" "${@:2}"
