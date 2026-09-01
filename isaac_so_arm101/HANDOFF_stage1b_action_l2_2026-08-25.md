# STAGE 1b — single-variable `action_l2` sweep: **FAILED TO MOVE IT**

Seed 0 only. `action_l2` −0.01 -> **−0.05** (top of §5.4's own pre-registered range).
Everything else identical, verified by exhaustive config-tree diff
(`scripts/analysis/v5r_a05_config_diff.py`): **exactly one field differs.**

Task `Isaac-Dual-Piper-Reach-v5R-a05` · checkpoint
`logs/rsl_rl/dual_piper_reach_v5r_a05/2026-08-25_15-25-14/model_1499.pt` ·
results `p05_results/v5r_a05/seed0/v5r_acceptance.json`.
Evaluation identical to Stage 1: 512 held-out targets, seed 12345, 8 conditions.

## VERDICT: **failed to move it.**

Metric 4 closed **4% of the gap to its bar**. Metric 5 got **worse**. Nothing else moved.

## The table (seed 0 vs seed 0, like-for-like)

| # | metric | Stage 1 (−0.01) | Stage 1b (−0.05) | delta | bar | was | now |
|---|---|---|---|---|---|---|---|
| 1 | settled EE err (static_left) | 1.9112 cm | 1.7638 cm | **−0.147** | <= 2.0 | PASS | PASS |
| 2 | success_at_3cm (static_left) | 0.9597 | 0.9614 | +0.002 | >= 0.85 | PASS | PASS |
| **3** | **ratio vs static-left (worst) — GUARD** | **0.9972** | **0.9948** | −0.002 | **>= 0.95** | **PASS** | **PASS** |
| 4 | RMS \|a\| worst joint | 0.9981 | 0.9864 | −0.012 | <= 0.7 | FAIL | **FAIL** |
| 5 | mean \|a_j6\| | 0.2819 | **0.3543** | **+0.072** | <= 0.1 | FAIL | **FAIL (worse)** |
| 8 | settled p95 cmd rate | 5.5301 | 5.1343 | −0.396 | <= 0.15 | FAIL | FAIL |
| 9 | action_sign_reversal_rate | 0.5296 | 0.5317 | +0.002 | <= 0.05 | FAIL | FAIL |
| s11 | settled p95 \|q_des−q\| | 0.3363 | 0.3244 | −0.012 | <= 0.10 | FAIL | FAIL |

**Metric 3, the guard, did not regress** — 0.9948 vs a 0.95 bar, a change of 0.0024 that
is inside seed noise. Nothing here blocks the weight on decoupling grounds. There is
simply no benefit to ship.

Metric 1 improved by 0.15 cm and metric 2 by 0.2 points, so the change is not harmful.
It is just not a fix.

## Why it failed — the elasticity is ~0.01, and that is the finding

Per-joint RMS |a| (train_mix):

| | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| Stage 1 | 0.105 | 0.167 | 0.422 | 0.369 | **0.998** | 0.338 |
| Stage 1b | 0.109 | 0.149 | 0.441 | **0.173** | **0.984** | **0.425** |

**A 5x price increase bought a 3.8% reduction in Σa²** (1.4634 -> 1.4074). Elasticity
≈ **−0.0096** of Σa² per unit of relative price. Extrapolating, moving metric 4 from
0.986 to its 0.7 bar needs j5 to fall ~29% — roughly 30x further than −0.05 achieved,
which is nowhere inside the pre-registered range and probably nowhere at all.

**`right_joint5` did not move: 0.998 -> 0.984.** The penalty was paid, not avoided.
What actually happened is a REDISTRIBUTION between the two joints that are genuinely
free: j4 fell 0.369 -> 0.173 while **j6 rose 0.338 -> 0.425**. Total effort was conserved.

**That is why metric 5 got worse under a stronger magnitude penalty**, which is otherwise
a contradiction. `action_l2` is a penalty on Σa², so it is minimised by SPREADING effort
across joints, not by reducing any particular one. Squeezing j4 pushed its share onto
the null DOF j6 — the exact joint metric 5 gates. **§5.4's claim that `action_l2` is
"the only force acting on the null DOF j6" is true and is precisely the problem: a sum-
of-squares penalty has no per-joint structure and cannot express "j6 in particular
should be near zero".**

Reward shares at the final iteration confirm the pricing is still nowhere near decisive:

| term | Stage 1 | Stage 1b |
|---|---|---|
| task funnel (3 tanh terms) | +4.900 | +4.862 |
| `action_l2` | −0.0145 (0.30%) | −0.0720 (**1.48%**) |
| `command_lead` | −0.272 (5.6%) | −0.250 (5.1%) |

−0.05 lands `action_l2` at 1.48% of the task reward. Even the top of the pre-registered
range leaves it two orders of magnitude below the funnel.

## The open question from Stage 1, answered

Stage 1 asked whether 8/9/spec-11 are "the same j5 saturation, or need `command_lead`'s
hinge moved". **They are not downstream of `action_l2`.** It moved by 5x and they moved
by 1-7% — metric 9 not at all. `frac_steps_lead_over_hinge` stayed at 0.995 (was 0.996).
Whatever holds the command in permanent saturation, a magnitude penalty is not connected
to it. That points at `command_lead`'s hinge, but per the brief I have not touched it and
am not proposing a value here.

## What this rules out

* `action_l2` anywhere in its pre-registered range −0.005 … −0.05 is not the lever. The
  measured elasticity rules out the whole range, not just the endpoint tested.
* The Stage 1 hand-back's §5 diagnosis was **half right**: the sizing observation was
  correct (0.30% of the objective is small) but the inference — that raising it would
  resolve j5 and j6 — is now falsified. Cheaply, which is what the sweep was for.
* j5's saturation is not a pricing failure. The policy holds j5 at |a| ~= 1 while paying
  5x more to do so, so it is a local optimum in the task objective, not an unpriced
  freebie. D1 measured that an IK solution exists at |a| <= 0.636 for the whole box, so
  a better branch exists and PPO is not reaching it.

**No second lever was tried in this task.** Stopping here as instructed.
