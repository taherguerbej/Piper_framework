# v5-S collapse investigation — tooling and how to resume

Written 2026-08-29 (Stages 3i + 3j). **Read the two handoffs first:**
`HANDOFF_stage3i_v5s_collapse_2026-08-29.md` (mechanism, offline) and
`HANDOFF_stage3j_v5s_collapse_test_2026-08-29.md` (the three-arm test).

Everything here was originally written to a session scratchpad; it is copied in so it
survives. Nothing is committed.

## WHERE THE INVESTIGATION STANDS

The **mechanism is settled**: on an action dim whose mean sits clipped, the policy-gradient
term for its sigma is zero in expectation, so the entropy bonus drives sigma up linearly and
without bound (Adam normalises, so the small coefficient is not protective). Confirmed by
`entropy_coef=0` *reversing* the drift.

The **causal question is OPEN**: does that runaway cause the performance collapse? Stage 3j
could not answer it, because **the collapse did not reproduce in the do-nothing control**
(static in_view 0.6763 vs the original run's 0.4495).

**NEXT STEP — do NOT re-run the resume design.** A resume is not a faithful continuation:
`learn(init_at_random_ep_len=True)` re-randomises every episode phase at the resume point,
a shock all arms take equally. Instead run **fresh from-scratch 1500-iteration runs at 4-5
seeds, no intervention**, to find out whether the collapse reproduces at all and at what
rate. ~21 min each. Only if it does is there an effect to attribute; then repeat with the
std ceiling on.

## THE rsl_rl PATCHES — NOW IN THE REPO, DO NOT REAPPLY

**Superseded by Stage 3k** (`HANDOFF_stage3k_noise_std_permanent_2026-08-29.md`). Both
edits now live in `src/isaac_so_arm101/rsl_rl_patches/` and are applied by import from
`training/agents/rsl_rl_ppo_cfg.py`, so they survive a venv rebuild. Site-packages has been
restored to pristine (sha256 verified against the wheel RECORD).

`rsl_rl_3j.patch` is kept **only as the record of what Stage 3j ran**. Applying it would
double the per-dim logging and hard-code the ceiling back into the venv. Don't.

1. **Per-dimension std logging** (`Policy/noise_std_dim{0..5}`, every iteration). Always on
   — the aggregate `Policy/mean_noise_std` hides a single-dim runaway.
2. **Opt-in std ceiling** via `RSL_RL_STD_CEILING`. Clamps the *parameter* in place at the
   top of `update_distribution`. **Unset => bit-identical upstream behaviour.** The clamp is
   per-forward, so a logged value can sit ~1.2e-03 above the ceiling between the last
   optimiser step and the next forward — that is not a leak.

Check both in 1.5 s, no GPU:

    env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/rsl_rl_patches/tests/ -q

## HARNESS TRAPS (cost one wasted arm)

* **`agent.resume=true` as a hydra override SILENTLY DOES NOTHING.** `cli_args.py:76` does
  `if args_cli.resume is not None: agent_cfg.resume = args_cli.resume`, and `--resume` is
  `store_true, default=False`, so it is never None and always clobbers with False.
  `load_run`/`checkpoint` default to None and DO take — so the resolved config shows the
  right checkpoint paths while `resume: false`, and the run trains **from scratch while
  looking correct**. Use the `--resume` CLI flag.
* **`--max_iterations` is ADDITIVE on resume**: `tot_iter = start_iter + num_learning_iterations`.
* `run3j.sh` carries a **preflight guard** that asserts `resume: true` in the resolved
  `params/agent.yaml` and the `Loading model checkpoint from` log line, killing the chain
  otherwise. Keep it in any resume experiment.
* Always verify the resolved `params/agent.yaml` **before** letting a long chain run.

## SCRIPTS

| file | what it does |
|---|---|
| `perdim.py <run_dir>` | per-dimension `std` from every checkpoint — the primary diagnostic |
| `drift.py <run_dir> <lo> <hi>` | net sigma drift as a fraction of the Adam-step budget, + linear-vs-sqrt growth-law fit |
| `collapse.py <run_dir>` | reward-term decomposition across the collapse; rules out a reward trade |
| `adam.py <run_dir>...` | Adam `m/sqrt(v)` for the `std` parameter (noisy at a single snapshot — use `drift.py` instead) |
| `lag.py` | in_view vs noise-std correlation and lead/lag (hardcoded to the original run) |
| `curve.py <run_dir>...` | quick performance-curve table for any run(s) |
| `dump_tags.py <run_dir>` | list all TB scalar tags with first/last values |
| `compare3j.py` | the three-way comparison table (control / entropy0 / ceiling) |
| `run3j.sh` | the three training arms, with the preflight guard |
| `eval3j.sh` | deterministic `eval_v5s.py` on each arm's `model_1499.pt` |

`eval_v5s.py` **exits 1 on gate FAIL by design** — a non-zero exit is a verdict, not a crash.
Don't let a chain treat it as an error.

## RUN DIRECTORIES

    logs/rsl_rl/dual_piper_search_v5s/
      2026-08-28_14-46-16              original 1500-iter run -- the collapse (in_view 0.7613@377 -> 0.3150)
      2026-08-29_13-39-57              the 400-iter STANDARD; model_399.pt is the adopted checkpoint
      2026-08-29_16-10-04_3j_control   resume, nothing changed
      2026-08-29_16-24-55_3j_entropy0  resume, entropy_coef=0.0
      2026-08-29_16-39-48_3j_ceiling   resume, RSL_RL_STD_CEILING=0.5

Results: `p05_results/v5s/3j/eval_{control,entropy0,ceiling}.json`.
Note `2026-08-29_13-39-57/exported/` was created by a `play.py` run on 2026-08-29 (it exports
jit+onnx unconditionally); the run dir is otherwise as Stage 3g left it.
