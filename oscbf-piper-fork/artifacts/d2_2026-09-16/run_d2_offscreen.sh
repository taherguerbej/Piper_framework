#!/usr/bin/env bash
# OFFSCREEN recording of the one-env D2 replay (seed 22349): headless, nothing on the display. Dumps the annotated wrist frame and
# a third-person scene frame every 2 decisions, then stitches a side-by-side mp4. No-op gate first (ap1_osc.py was edited).
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
FF=/mnt/data/oscbf-piper-fork/gui/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 1 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag --stop-gate claim --stop-vf-hat-max 1.2 --stop-rule vf_hat"
D2="--best-return best --d2-return-steps 400 --d2-ramp-rad 0.005 --d2-verify-vf-hat-lo 0.0 --driver circle"
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
S=22349; OUT=$I/p3_results/d2_live1_2026-09-16; VID=/mnt/data/oscbf-piper-fork/artifacts/d2_2026-09-16/video; mkdir -p $VID
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
echo "=== 1. no-op gate  $(date +%H:%M:%S)"
G=$OUT/noop_check_third; if [ ! -f $G/ap1_osc.json ]; then mkdir -p $G; $PY -u scripts/rsl_rl/ap1_osc.py --outdir $G $NOOP_BASE $NOOP_SWEEP > $G/log.txt 2>&1; echo "   exit $?"; fi
$PY -u scripts/rsl_rl/stage0_noop_gate.py $I/p3_results/ap31/radial/bitid_default_seed12345 $G > $OUT/noop_gate_third.txt 2>&1
echo "   $(grep -E 'PASS|FAIL' $OUT/noop_gate_third.txt | tail -1)"; grep -q PASS $OUT/noop_gate_third.txt || { echo "NO-OP GATE FAILED"; exit 4; }
echo "=== 2. headless replay with frame dumps  $(date +%H:%M:%S)"
rm -rf $OUT/off_seed$S
$PY -u scripts/rsl_rl/ap1_osc.py --outdir $OUT/off_seed$S $BASE $AP2 $D2 --seed $S --dump-envs 0 --dump-every 2 --record-third > $OUT/off_seed$S.log 2>&1
echo "   exit $?  tracebacks $(grep -c Traceback $OUT/off_seed$S.log)"; grep -E "\[d2\]" $OUT/off_seed$S.log | cut -c1-120
echo "=== 3. stitch: third-person (640x480) | wrist (672x378 -> 640x360), 15 fps  $(date +%H:%M:%S)"
NW=$(ls $OUT/off_seed$S/frames/env000_k*.png | wc -l); NT=$(ls $OUT/off_seed$S/frames/third_env000_k*.png | wc -l); echo "   frames: wrist $NW third $NT"
$FF -hide_banner -loglevel error -y -framerate 15 -pattern_type glob -i "$OUT/off_seed$S/frames/third_env000_k*.png" -framerate 15 -pattern_type glob -i "$OUT/off_seed$S/frames/env000_k*.png" \
  -filter_complex "[0:v]scale=640:480[a];[1:v]scale=640:360,pad=640:480:0:60:black[b];[a][b]hstack=inputs=2" -c:v libx264 -crf 20 -pix_fmt yuv420p $VID/d2_seed${S}_third_and_wrist.mp4
$FF -hide_banner -loglevel error -y -framerate 15 -pattern_type glob -i "$OUT/off_seed$S/frames/env000_k*.png" -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:v libx264 -crf 20 -pix_fmt yuv420p $VID/d2_seed${S}_wrist.mp4
ls -la $VID/; echo "=== done  $(date +%H:%M:%S)"
