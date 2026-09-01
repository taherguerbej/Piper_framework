#!/bin/bash
cd /mnt/data/isaac_so_arm101
S=/mnt/data/tmp/claude-1000/-mnt-data-oscbf-piper-fork/aad37208-885c-4737-b000-c58096e048f8/scratchpad
LOGROOT=logs/rsl_rl/dual_piper_search_v5s
# resume/load_run/checkpoint MUST be CLI flags: cli_args.py:76 clobbers a hydra
# `agent.resume` override with argparse's default False (store_true is never None).
COMMON=(--task Isaac-Dual-Piper-Search-v5S --num_envs 4096 --seed 0 --headless
        --max_iterations 1101 --resume --load_run '2026-08-29_13-39-57$' --checkpoint model_399.pt)

run_arm () {
  local name=$1 ceiling=$2; shift 2
  if [ -n "$ceiling" ]; then export RSL_RL_STD_CEILING="$ceiling"; else unset RSL_RL_STD_CEILING; fi
  echo "=== ARM $name start $(date +%H:%M:%S)  ceiling='${RSL_RL_STD_CEILING:-unset}'  extra='$*' ==="
  .venv/bin/python -u scripts/rsl_rl/train.py "${COMMON[@]}" --run_name "$name" "$@" \
      > "$S/3j_$name.log" 2>&1 &
  local pid=$! d=""
  for i in $(seq 1 300); do
    d=$(ls -td $LOGROOT/*_$name 2>/dev/null | head -1)
    [ -n "$d" ] && [ -f "$d/params/agent.yaml" ] && break
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if ! grep -qE "^resume: true" "$d/params/agent.yaml" 2>/dev/null; then
    echo "PREFLIGHT FAIL ($name): resume not true (dir=$d)"; kill -9 $pid 2>/dev/null; exit 1; fi
  if ! grep -q "Loading model checkpoint from" "$S/3j_$name.log"; then
    echo "PREFLIGHT FAIL ($name): no checkpoint-load line"; kill -9 $pid 2>/dev/null; exit 1; fi
  echo "PREFLIGHT OK ($name) dir=$d"
  wait $pid; echo "ARM $name exit=$? $(date +%H:%M:%S)"
}

run_arm 3j_control  ""
run_arm 3j_entropy0 ""  agent.algorithm.entropy_coef=0.0
run_arm 3j_ceiling  0.5
echo "=== ALL THREE DONE $(date +%H:%M:%S) ==="
