#!/usr/bin/env bash
# NEW-LINE COMPARATORS under the adopted vel15 plant: circle + random on the validation pool 22345-7, args identical to the frozen
# comparator rows (run_phasec_chain.sh circle / validation_random_support random) except --task. No D2 (search only, 300 + 60 post).
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
CK=$I/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
COMP="-0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077"
BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --right-anchor-cmd $COMP --kp 1.0 --wmax 0.12 --leaf-k 1 --leaf-place ray --ray-band train --reset-mode direct --start-strata 0.15 0.15 0.70 --supersample 4 --range-barrier 0.05"
AP2="--mode ap2 --j6 free --amplitude 0.30 --wall-aware --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag --stop-gate claim --stop-vf-hat-max 1.2 --stop-rule vf_hat"
NOOP_BASE="--checkpoint $CK --num-envs 128 --right-anchor-q $REST --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05"
NOOP_SWEEP="--mode sweep --j6 free --amplitude 0.30 --wall-aware --seed 12345"
TASK="--task Isaac-Dual-Piper-Search-v5S-vel15"
OUT=$I/p3_results/vel15_comparators_2026-09-16; mkdir -p $OUT
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
sha256sum scripts/rsl_rl/ap1_osc.py > $OUT/source_sha256.txt
run() { local O=$1; shift
  if [ -f "$O/ap1_osc.json" ]; then echo "=== $O EXISTS — evidence preserved, not re-run"; return 0; fi
  [ -d "$O" ] && { echo "=== $O is a PARTIAL cell — remove by hand, refusing"; return 1; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap1_osc.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")  $(tail -1 "$O/log.txt" | cut -c1-110)"
}
echo "=== 1. no-op gate (default task)  $(date +%H:%M:%S)"
run $OUT/noop_check $NOOP_BASE $NOOP_SWEEP
$PY -u scripts/rsl_rl/stage0_noop_gate.py $I/p3_results/ap31/radial/bitid_default_seed12345 $OUT/noop_check > $OUT/noop_gate.txt 2>&1
echo "   $(grep -E 'PASS|FAIL' $OUT/noop_gate.txt | tail -1)"; grep -q PASS $OUT/noop_gate.txt || { echo "NO-OP GATE FAILED"; exit 4; }
echo "=== 2. comparators under vel15  $(date +%H:%M:%S)"
for DRV in circle random; do for S in 22345 22346 22347; do
  run $OUT/${DRV}_seed$S $BASE $AP2 $TASK --driver $DRV --seed $S
done; done
echo "=== 3. score (acceptance_v2 = the search stop of the new line) + pair vs the frozen 0.15 rows  $(date +%H:%M:%S)"
$PY /mnt/data/oscbf-piper-fork/artifacts/d2_2026-09-16/vel15_comparators_score.py 2>&1 | grep -v Warning | tee $OUT/score.txt
echo "=== done  $(date +%H:%M:%S)"
