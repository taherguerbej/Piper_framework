#!/usr/bin/env bash
# AP-0 part 3: 300 frames per K with leaf occluders + 300 with the pilot's sphere, at settled postures (P3 path),
# the TRAINED range envelope and principal point (pilot grid, nominal cx/cy = the LD-1 pilot's K exactly).
# One Isaac process at a time (8 GB GPU). ~2-3 min each. Usage: scripts/vision/run_ap0_renders.sh [OUT_ROOT]
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-p3_results/ap0}"; SEED="${SEED:-20260905}"; N="${N:-30}"; FRAMES="${FRAMES:-300}"
# settle: 240 steps (4 s, >= 7 tau) and a 0.03 mm/step bar -- STEP43's 0.02 was the max over 8 envs; at N = 30 the max sat at 0.022 (2026-09-05)
COMMON=(--num-envs "$N" --frames "$FRAMES" --frames-per-episode 10 --range-envelope pilot --principal-point nominal --seed "$SEED" --dump-frames 12 --env-spacing 24 --settle-steps 240 --settle-tol-mm 0.03)
run() { echo "=== $1 ==="; .venv/bin/python -u scripts/vision/p3_isaac_batched.py "${COMMON[@]}" "${@:2}" > "$OUT/$1.log" 2>&1 || true; grep -v "\[Warning\]" "$OUT/$1.log" | grep -E "HOME SETTLE|FRAMES|regime mix|LEAF RENDER|COST|wrote|Traceback|ABORT" || tail -5 "$OUT/$1.log"; }
mkdir -p "$OUT"
run sphere --occluder sphere --out "$OUT/sphere"
for K in 3 6 10; do run "leaf_k$K" --occluder leaf --leaf-k "$K" --out "$OUT/leaf_k$K"; done
