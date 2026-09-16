#!/usr/bin/env bash
# VEL15_RL_PREREG §5 gates (build-time, no training): (a) RL-env no-op: default-task smoke on 22345 vs the Phase-C validation circle cell;
# (b) vel15 smoke on 22345 vs the first_stop_v1 vel15 circle cell (scene identity 128/128, first-episode agreement, vf trace);
# (c) vel15 env on scene seed 30000 (training seed 0), initial starts -> disjointness vs benchmark + the four vel15 comparator roots.
set -u
I=/mnt/data/isaac_so_arm101; cd $I || exit 2
PY="env -u PYTHONPATH $I/.venv/bin/python"
OUT=$I/p3_results/vel15_rl_2026-09-17/gates; mkdir -p $OUT
if pgrep -f '[a]p1_osc\.py|[t]rain_ap\.py|[a]p_rl_smoke\.py' >/dev/null; then echo "another Isaac process is running; refusing"; exit 3; fi
sha256sum scripts/rsl_rl/train_ap.py scripts/rsl_rl/ap_rl_env.py scripts/rsl_rl/ap_rl_smoke.py scripts/rsl_rl/ap_rl_episode.py > $OUT/source_sha256.txt
smoke() { local O=$1; shift
  [ -f "$O/summary.json" ] && { echo "=== $O EXISTS — not re-run"; return 0; }
  mkdir -p "$O"; echo "=== $O  $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/rsl_rl/ap_rl_smoke.py --outdir "$O" "$@" > "$O/log.txt" 2>&1
  echo "   exit $?  tracebacks $(grep -c Traceback "$O/log.txt")"
  $PY - "$O" <<'PYEOF'
import json, sys; r = json.load(open(sys.argv[1] + "/summary.json"))
print("   ", {k: r.get(k) for k in ("task", "scene_seed", "start_vf_identical_envs", "start_left_q_identical_envs", "first_episode_stop_and_bucket_agree", "vf_trace_max_abs_diff_median_over_envs", "vf_trace_max_abs_diff_p90", "vf_trace_max_abs_diff_max", "steps_per_s", "n_done")})
PYEOF
}
echo "=== (a) RL-env no-op gate: DEFAULT task, scene 22345 vs phaseC/validation/circle_seed22345 (Phase-C confirm bar: 128/128 starts, 102/128 agree)"
smoke $OUT/smoke_default_22345 --num-envs 128 --scene-seed 22345 --steps 301 --policy circle --ref-cell p3_results/phaseC/validation/circle_seed22345
echo "=== (b) vel15 smoke: scene 22345 vs first_stop_v1_vel15_2026-09-17/circle_seed22345 (same rule 1.036, same plant)"
smoke $OUT/smoke_vel15_22345 --num-envs 128 --scene-seed 22345 --steps 301 --policy circle --ref-cell p3_results/first_stop_v1_vel15_2026-09-17/circle_seed22345 --task Isaac-Dual-Piper-Search-v5S-vel15
echo "=== (c) vel15 env on scene seed 30000 (training seed 0): initial starts -> disjointness"
smoke $OUT/starts_vel15_30000 --num-envs 128 --scene-seed 30000 --steps 2 --policy circle --ref-cell none --task Isaac-Dual-Piper-Search-v5S-vel15
V=""; for s in 22345 22346 22347; do V="$V p3_results/first_stop_v1_vel15_2026-09-17/circle_seed$s"; done   # the three CIRCLE cells = the 384 pool scenes once (random shares them; Phase D did the same)
$PY -u scripts/rsl_rl/test_ap_scene_disjoint.py --train p3_results/vel15_rl_2026-09-17/gates/starts_vel15_30000/train_starts.npz --validation $V 2>&1 | grep -v Warning | tee $OUT/disjoint_30000.txt
echo "=== done  $(date +%H:%M:%S)"
