# Next-session prompt — Stage 3k

Written 2026-08-29 at the end of Stages 3i/3j. **Paste the fenced block below as the
opening prompt of the next session.** Rationale for the two judgement calls is under it.

```
Continue the v5-S collapse investigation (isaac_so_arm101). Stage 3k.

START BY READING, in this order:
  1. tools/v5s_collapse/README.md          <- the resume doc: status, tooling, traps
  2. HANDOFF_stage3i_v5s_collapse_2026-08-29.md   (mechanism, offline)
  3. HANDOFF_stage3j_v5s_collapse_test_2026-08-29.md  (the 3-arm test)

WHERE IT STANDS
- Mechanism SETTLED: on an action dim whose mean sits clipped, the policy-gradient
  term for its sigma is zero in expectation, so the entropy bonus drives sigma up
  linearly and without bound (Adam normalises, so the small coef is not protective).
  Confirmed by entropy_coef=0 reversing the drift.
- Causation OPEN: Stage 3j could not test whether the runaway causes the collapse,
  because the collapse DID NOT REPRODUCE in the do-nothing control (static in_view
  0.6763 vs the original run's 0.4495). There was no collapse to prevent.

THE TASK - establish whether the collapse reproduces at all
Fresh FROM-SCRATCH 1500-iteration runs, Isaac-Dual-Piper-Search-v5S, 4096 envs,
no intervention, at seeds 1/2/3/4 (seed 0 already exists = the original run,
logs/rsl_rl/dual_piper_search_v5s/2026-08-28_14-46-16). ~21 min each, ~85 min total.

Report, per seed: peak in_view_frac and iteration, final in_view_frac, % decline,
and per-dim std at the end (Policy/noise_std_dim{0..5}). Then state the base rate:
in how many of 5 seeds does the collapse occur? Is the runaway present in all of them
regardless?

DO NOT re-run the resume design. A resume is not a faithful continuation --
learn(init_at_random_ep_len=True) re-randomises every episode phase at the resume
point, a shock all arms take equally, and it cannot be removed by adding arms.

BEFORE LAUNCHING ANYTHING
- The per-dim Policy/noise_std_dim{0..5} logging is now IN THE REPO and survives a venv
  rebuild -- src/isaac_so_arm101/rsl_rl_patches/, applied by import from
  training/agents/rsl_rl_ppo_cfg.py (Stage 3k). Do NOT reapply rsl_rl_3j.patch; it would
  double the logging. Sanity-check it in 1.5 s with
  `env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/rsl_rl_patches/tests/ -q`,
  and still verify the tags exist on a short run before committing to 85 minutes.
- Verify each run's resolved params/agent.yaml matches intent BEFORE letting a long
  chain run. Last session lost an arm to agent.resume=true being silently clobbered
  by cli_args.py:76.
- Read per-dim std, never Policy/mean_noise_std -- the aggregate hides the effect.

CONSTRAINTS
- Don't commit anything unless I ask.
- No subagent fan-out; work directly.
- Push back if you think the experiment design is wrong -- last session's control arm
  existed only because the original two-arm spec would have produced a false positive.
- Finish with a HANDOFF_stage3k_*.md and update memory.
```

## Two judgement calls baked in — change them if you disagree

1. **Seeds 1-4, reusing seed 0 from the original run.** Four new runs gives a base rate
   over five seeds. The catch: the original predates the per-dim logging patch, so it has
   no `Policy/noise_std_dim*` tags — its per-dim std must be recovered from checkpoints with
   `perdim.py` instead. If you want all five under identical instrumentation, run seeds 1-5
   and treat the original as reference only. Costs +21 min.
2. **No intervention arm in 3k.** Base rate first, deliberately. If the collapse turns out
   to be rare (say 1 in 5), *no* intervention experiment stacked on top of it is
   interpretable, and that is worth knowing before spending more GPU time. If it reproduces
   reliably, the std ceiling becomes worth running and that is Stage 3l.

## The definition of "collapse" should be fixed BEFORE looking at the runs

Stage 3j never needed one because the effect was obvious. With a base rate it matters, so
pre-register it. Suggested, from the original run's numbers (peak 0.7613@377 -> 0.3150@1499):

    collapse := final in_view_frac (mean of last 50 iters, smoothed) falls below
                0.60 x the run's own peak smoothed(21) in_view_frac

That flags the original (0.4295/0.7501 = 0.57) and clears the 3j control (0.6503/~0.75 =
0.87). Adjust the threshold if you like, but fix it before the runs finish, not after.
