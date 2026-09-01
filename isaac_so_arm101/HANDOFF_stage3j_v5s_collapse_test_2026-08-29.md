# STAGE 3j — testing whether the noise runaway causes the collapse: NEITHER pre-registered outcome

2026-08-29. Three matched training arms, ~15 min each, all resuming from `model_399.pt`.
**Result: the runaway reproduced and was controlled; the COLLAPSE DID NOT OCCUR IN ANY ARM,
including the do-nothing control.** The causal question Stage 3i §5 posed is therefore still
open, and the experiment that was supposed to settle it cannot.

Per the brief: no permanent fix was designed or adopted.

## 1. What was run

All three: resume `model_399.pt`, `--seed 0`, `--num_envs 4096`, `--max_iterations 1101`
(-> iteration 1500), `Isaac-Dual-Piper-Search-v5S`, everything else identical.

| arm | intervention | run dir |
|---|---|---|
| control | **none** | `2026-08-29_16-10-04_3j_control` |
| entropy0 | `agent.algorithm.entropy_coef=0.0` | `2026-08-29_16-24-55_3j_entropy0` |
| ceiling | `std <= 0.50` (entropy untouched) | `2026-08-29_16-39-48_3j_ceiling` |

Same seed for all three => identical initial RNG state, so divergence is attributable to
the intervention rather than to resume noise.

### 1.1 TWO HARNESS DEFECTS FOUND THE HARD WAY — read before rerunning anything

1. **`agent.resume=true` as a hydra override SILENTLY DOES NOTHING.** `cli_args.py:76` is
   `if args_cli.resume is not None: agent_cfg.resume = args_cli.resume`, but `--resume` is
   declared `action="store_true", default=False`, so `args_cli.resume` is **never None** and
   always clobbers the hydra value with `False`. `load_run` and `checkpoint` default to
   `None` and are *not* clobbered — so the resolved config shows the right checkpoint paths
   while `resume: false`, and the run trains **from scratch while looking correct**. One
   full arm was lost to this. **Use the CLI flags** `--resume --load_run '<dir>$' --checkpoint model_399.pt`.
2. **`--max_iterations` is ADDITIVE on resume**, not a target: `tot_iter = start_iter +
   num_learning_iterations` (`on_policy_runner.py:96`). 399 + 1101 = 1500. Passing 1500
   would have run to 1899.

A preflight guard now sits in the driver script: it blocks until `params/agent.yaml` exists,
asserts `resume: true` **and** the `Loading model checkpoint from` line, and kills the chain
otherwise. Any future resume experiment should keep it.

### 1.2 Harness changes (both in `.venv/.../rsl_rl/`, backups at `*.pre3j`)

* `runners/on_policy_runner.py` — logs `Policy/noise_std_dim{0..5}` every iteration.
  **Keep this.** Stage 3i showed the aggregate `Policy/mean_noise_std` hides the effect.
* `modules/actor_critic.py` — opt-in std ceiling via `RSL_RL_STD_CEILING`, clamping the
  **parameter** in place at the top of `update_distribution`. Unset => bit-identical upstream
  behaviour (verified). Ceiling 0.50 chosen because std @399 is
  `[0.081, 0.501, 0.129, 0.178, 0.195, 0.098]` — it pins d1 at its resume value with 2.5x
  headroom over every other dim.
  *Implementation note:* the clamp runs per-forward, so a logged value can sit up to
  1.2e-03 above the ceiling between the last optimiser step and the next forward. Measured
  max 0.50120. Harmless; do not read it as a leak.

**These edits live in site-packages, are untracked, and die with a venv rebuild.**

## 2. THE HEADLINE: the collapse did not reproduce

Deterministic evaluation, `eval_v5s.py` defaults, held-out seed 12345, `act_inference`:

| policy | in_view MOV | in_view STA | ratio | gate | bearing MOV | bearing STA |
|---|---|---|---|---|---|---|
| v5-S standard @399 (3g) | 0.8081 | 0.7786 | 1.0379 | PASS | 32.19 | 35.01 |
| **original @1499 (3e)** | 0.4135 | **0.4495** | 0.9199 | FAIL | 75.00 | 72.30 |
| 3j **control** @1499 | 0.7095 | **0.6763** | 1.0491 | PASS | 41.77 | 46.48 |
| 3j **entropy0** @1499 | 0.8062 | **0.7938** | 1.0156 | PASS | 31.43 | 31.64 |
| 3j **ceiling** @1499 | 0.7643 | **0.7382** | 1.0354 | PASS | 35.95 | 39.12 |

The control ran 1101 iterations with **nothing changed** and finished at static in_view
**0.6763** — a 13% decline from 0.7786, against the original run's 42% decline to 0.4495.
Training-time `in_view_frac` says the same: control ends 0.6193 vs the original's 0.3150.

**So there was no collapse to prevent.** Neither pre-registered branch fired:

> * ~~runaway AND collapse both absent -> causal confirmed~~
> * ~~runaway absent but collapse still occurs -> hypothesis rejected~~
> * **ACTUAL: runaway reproduced in the control and suppressed in both treatment arms;
>   collapse absent in ALL THREE, control included.**

**Why the control was worth its 15 minutes:** without it, entropy0's 0.7938 and ceiling's
0.7382 would both have read as "the intervention prevented the collapse". The control shows
most of that is obtained by changing nothing.

## 3. What DID replicate: the runaway, precisely

Per-dimension std, @399 -> @1499 (d1 = `left_joint2`):

| arm | d0 | **d1** | d2 | d3 | d4 | d5 |
|---|---|---|---|---|---|---|
| control | 0.081→0.072 | **0.501→1.624** | 0.129→0.127 | 0.178→0.137 | 0.195→0.303 | 0.098→0.103 |
| entropy0 | 0.080→0.0011 | **0.501→0.184** | 0.128→0.0012 | 0.178→0.0047 | 0.194→0.0156 | 0.098→0.0019 |
| ceiling | 0.081→0.052 | **0.500→0.495** | 0.129→0.124 | 0.178→0.150 | 0.195→0.227 | 0.098→0.093 |

* **Control replicated the runaway rate**: +0.102 std per 100 iterations, against the
  original run's +0.090. Stage 3i §3's mechanism is confirmed reproducible.
* **entropy0 confirms the driver**: removing the entropy bonus does not merely stop the
  drift, it *reverses* it (0.50 -> 0.33 -> 0.24 -> 0.18, monotone). Nothing else in the loss
  was pushing sigma up.
* **entropy0 is NOT a usable fix, exactly as predicted.** Five of six dims fell to
  sigma 0.001-0.016 — a near-deterministic policy with no exploration left. This is the
  cancellation predicted from Stage 3i §3.1: those dims sat still because the entropy push
  and the task gradient *balanced*, not because no force acted.
* **The ceiling is surgical**: d1 held flat at 0.494-0.500 for 1101 iterations while every
  other dim stayed in its normal band. This is the isolation `entropy_coef=0` cannot give.
* **d4 began drifting in the control** (0.195 -> 0.303) and much less under the ceiling
  (-> 0.227). A second dimension starting to go is consistent with the mechanism. n=1.

## 4. Suggestive but NOT conclusive: the ranking is monotone in final sigma_1

| arm | final sigma_1 | static in_view | % of the control->@399 gap recovered |
|---|---|---|---|
| control | 1.624 | 0.6763 | — |
| ceiling | 0.495 | 0.7382 | 60.5% |
| entropy0 | 0.184 | 0.7938 | 114.9% |

Less noise on the runaway dim, better deterministic policy, in order. That is what the
Stage 3i §4 hypothesis predicts. **It is not proof.** Each arm is n=1, the whole spread
(0.676-0.794) is far smaller than the collapse it was meant to explain (0.4495), and
`entropy_coef=0` changes five other dims too, so its top ranking is not attributable to d1.

Joint saturation moves with it — RMS |a| per joint (moving), index 1 = `left_joint2`:

```
standard @399    0.612 0.998 0.634 0.786 0.799 0.276
3j control       0.809 1.000 0.606 0.910 0.981 0.485    <- j4, j5 now near-saturated too
3j ceiling       0.793 0.994 0.596 0.862 0.940 0.621
3j entropy0      0.626 0.976 0.663 0.645 0.847 0.397
```

`left_joint2` is at or near 1.000 in **every** arm. **No intervention here touched the
saturation** — none of them changes the clip — so Stage 3i §4's hypothesis is narrowed, not
tested: this rules out sigma_1 growth *past 0.50* as necessary for the observed decline, but
says nothing about the saturation that creates the gradient-free zone in the first place.

## 5. The design flaw this exposed, for whoever runs the next one

A resume is **not** a faithful continuation, and the RNG point from Stage 3i §5 understated
it. `learn()` is called with `init_at_random_ep_len=True`, which **re-randomises every
environment's episode phase at the resume point** — visible as in_view dropping to 0.082 at
iteration 399 and recovering to 0.73 by ~450. Every resumed arm takes that shock, so the
resume itself may be what knocks the policy off the collapse trajectory. This confound sits
under all three arms equally and cannot be removed by adding more resumed arms.

**The collapse may simply be stochastic.** At n=1 control it did not recur. Nothing here
distinguishes "the collapse is RNG-dependent" from "the resume shock prevents it".

## 6. What would actually answer the question

Not more resumed arms. **Fresh full-length 1500-iteration runs from scratch at several
seeds**, first with no intervention at all, to establish whether the collapse reproduces and
at what rate. Only if it does is there an effect to attribute. Budget ~21 min per run; 4-5
seeds gives a base rate. Then repeat with the std ceiling on.

Do not re-run the resume design expecting a different answer.

## 7. Scope

* Nothing committed. No reward, action space, env config or task registration changed.
* Three new run dirs under `logs/rsl_rl/dual_piper_search_v5s/` (`*_3j_*`); eval JSONs in
  the session scratchpad, not the repo.
* The two rsl_rl edits are in site-packages (§1.2), backed up, and one of them
  (`RSL_RL_STD_CEILING`) is inert unless the env var is set.
* One aborted from-scratch run dir was deleted (§1.1 defect 1).
* Stage 3i's §1-§3 findings are unaffected and now partly *confirmed* (§3). Its §4
  hypothesis is neither confirmed nor rejected.
