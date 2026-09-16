#!/usr/bin/env bash
# ONE-ENV live D2 demo. Stage 1: headless N=1 scan over seeds; select the first with TIMEOUT + claim-frame BEST + return reached (<=0.02 rad)
# + verify fired with e_ver <= 20 mm. Stage 2: replay that seed live (viewer + wrist window, real time x --slow).
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
export DISPLAY=:0
PY="env -u PYTHONPATH $I/.venv/bin/python"
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 1 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag --stop-gate claim --stop-vf-hat-max 1.2 --stop-rule vf_hat"
D2="--best-return best --d2-return-steps 400 --d2-ramp-rad 0.005 --d2-verify-vf-hat-lo 0.0 --driver circle"
OUT=$I/p3_results/d2_live1_2026-09-16; mkdir -p $OUT
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
SLOW=${SLOW:-2}
echo "=== 1. headless N=1 seed scan  $(date +%H:%M:%S)"
PICK=""
for S in 22345 22346 22347 22348 22349 22350 22351 22352 22353 22354 22355 22356; do
  O=$OUT/scan_seed$S
  if [ ! -f $O/ap2.npz ]; then mkdir -p $O; $PY -u scripts/rsl_rl/ap1_osc.py --outdir $O $BASE $AP2 $D2 --seed $S > $O/log.txt 2>&1; fi
  R=$($PY - <<PYEOF
import numpy as np
a = np.load("$O/ap2.npz"); ad = np.load("$O/adapter.npz"); pe = np.load("$O/per_env.npz"); B = 300
ex = a["exited"][:B+1]; k1 = int(ex[:,0].argmax()) if ex[:,0].any() else -1; ret = bool(a["returning"][-1][0]); rr = bool(a["d2_return_reached"][0]); vk = int(a["d2_verify_fire_k"][0]); fb = bool(a["d2_best_fallback"][0]); bk = int(a["d2_best_k"][0])
dq = float(np.abs(pe["q_left"][699,0].astype(float) - a["d2_q_best"][0]).max()) if ret else float("nan")
ev = float("nan")
if vk >= 0:
    P = ad["p_est_root"].astype(float); ev = float(np.linalg.norm(P[vk-10:vk,0].mean(0) - a["target_root"][0]) * 1000)
ok = ret and (not fb) and rr and vk >= 0 and ev <= 20
print(f"{'PICK' if ok else 'no  '} timeout={ret} stop_k={k1} best_row={bk} c_hat={float(a['d2_best_c_hat'][0]):.2f} fallback={fb} reached={rr} |dq|={dq:.3f} verify_k={vk} e_ver={ev:.1f} true_vf@best={float(a['vf'][bk,0]) if bk>=0 else float('nan'):.2f}")
PYEOF
)
  echo "   seed $S: $R"
  case "$R" in PICK*) PICK=$S; break;; esac
done
[ -z "$PICK" ] && { echo "no seed in the scan satisfied the criterion — nothing to show live"; exit 5; }
echo "=== 2. LIVE: seed $PICK, 1 env, real time x $SLOW  $(date +%H:%M:%S)"
rm -rf $OUT/live_seed$PICK
$PY -u scripts/rsl_rl/ap1_osc.py --outdir $OUT/live_seed$PICK $BASE $AP2 $D2 --seed $PICK --viewer --viewer-env 0 --viewer-slow $SLOW 2>&1 | tee $OUT/live_seed$PICK.log | grep --line-buffered -E "\[d2\]|\[viewer\]|Traceback|stopped at"
echo "=== done  $(date +%H:%M:%S)"
