#!/bin/bash
cd /mnt/data/isaac_so_arm101
S=/mnt/data/tmp/claude-1000/-mnt-data-oscbf-piper-fork/aad37208-885c-4737-b000-c58096e048f8/scratchpad
for n in control entropy0 ceiling; do
  d=$(ls -td logs/rsl_rl/dual_piper_search_v5s/*_3j_$n | head -1)
  echo "=== EVAL $n  $(date +%H:%M:%S) ==="
  # NOTE: eval_v5s.py exits 1 on gate FAIL by design -- that is a verdict, not a crash.
  .venv/bin/python -u scripts/rsl_rl/eval_v5s.py --checkpoint "$d/model_1499.pt" \
      --outdir "$S/eval_3j_$n" > "$S/eval_$n.log" 2>&1
  echo "EVAL $n exit=$? $(date +%H:%M:%S)"
done
echo "=== EVALS DONE $(date +%H:%M:%S) ==="
