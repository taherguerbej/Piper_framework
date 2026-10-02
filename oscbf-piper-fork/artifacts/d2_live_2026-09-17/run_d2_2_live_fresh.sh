#!/usr/bin/env bash
# LIVE end-to-end run of the CURRENT stack on a FRESH, unscreened scene: v5-S search + circle driver + student + acceptance_v2 stop -> BEST store -> return -> usable_view_v2 verify -> v5-R reach, vel15 plant, viewer + wrist window. Args byte-identical to run_d2_2_live.sh (09-16); no seed scan, no video.
# ONE-ENV live D2-2 demo (search -> BEST return -> verify -> v5-R REACH), vel15 plant, reach window 600. Stage 1: headless N=1 scan over seeds; select the first with TIMEOUT + claim-frame BEST + return reached (<=0.02 rad)
# + verify fired with e_ver <= 20 mm + the reach SUCCEEDED (link6 within 3 cm held 30 decisions). Stage 2: replay that seed live (viewer + wrist window, real time x --slow).
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
export DISPLAY=:0
PY="env -u PYTHONPATH $I/.venv/bin/python"
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
V5R=$I/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 1 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag --stop-gate claim --stop-vf-hat-max 1.2 --stop-rule vf_hat"
D2="--task Isaac-Dual-Piper-Search-v5S-vel15 --best-return best --d2-return-steps 400 --d2-ramp-rad 0.005 --d2-verify-vf-hat-lo 0.0 --driver circle --d2-reach $V5R --d2-reach-steps 600 --steps 1400"
OUT=${OUT:-$I/p3_results/d2_live_2026-09-17}; mkdir -p $OUT   # NEW root: d2_2_live_2026-09-16 is frozen read-only (FREEZE_D2_2 manifest)
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
SLOW=${SLOW:-2}
PICK=${PICK:-$((100000 + RANDOM))}   # fresh seed each run unless PICK is set; printed below so the scene can be re-run
echo "=== LIVE end-to-end, fresh scene: seed $PICK, 1 env, real time x $SLOW  $(date +%H:%M:%S)"
[ -e $OUT/live_seed$PICK ] && { echo "$OUT/live_seed$PICK exists -- refusing to overwrite (rm it yourself or set PICK)"; exit 4; }
$PY -u scripts/rsl_rl/ap1_osc.py --outdir $OUT/live_seed$PICK $BASE $AP2 $D2 --seed $PICK --viewer --viewer-env 0 --viewer-slow $SLOW 2>&1 | tee $OUT/live_seed$PICK.log | grep --line-buffered -E "\[d2\]|\[viewer\]|\[reach\]|Traceback|stopped at"
echo "=== done  $(date +%H:%M:%S)"
