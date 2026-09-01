# STAGE 1d — exploration diagnostic: **the interior basin is explored and ABANDONED**

Measurement only. No fix proposed, no hyperparameter changed.

Seed 0, Stage 1 baseline config, 300 iterations, plus one logging-only probe term
(`training/mdp/dual_piper_v5r_j5_probe.py`) in the `metrics` observation group.

**The probe is verified non-perturbing, not asserted to be.** The run reproduces Stage 1
seed 0 EXACTLY at iteration 100 — value-function loss 0.1046, mean reward 52.17,
`ee_error_true` 0.1074, all three identical to the original. The probe draws no random
numbers and returns a zero scalar that `obs_groups` never references.

## ANSWER: the value / credit-assignment shape. **NOT exploration.**

The brief posed two shapes. The data gives the first, unambiguously — and then adds a
third fact that neither shape anticipated.

**1. The interior basin is reached, continuously, at scale.**
After iteration 50, across all 249 remaining iterations:

| | value |
|---|---|
| mean envs inside \|a_j5\| < 0.7, per step | **332 of 4096 (8.1%)** |
| fewest envs inside, worst iteration | **166** (never zero) |
| deepest \|a_j5\| reached after iter 50 | **0.0000** (fully centred) |
| still inside at iteration 299 | 363 envs, p001 = 0.094, p005 = 0.451 |

**ANY env below 0.7 after iteration 50? YES** — every iteration, hundreds of them.
Exploration is not dead at convergence: the tail still reaches the deep interior.

**2. The population STARTS interior-dominant and migrates OUT.**

| iter | noise std | frac \|a_j5\|<0.7 | median \|a_j5\| |
|---|---|---|---|
| 1 | 0.95 | 0.517 | 0.674 |
| 10 | 0.74 | 0.555 | 0.617 |
| 30 | 0.34 | **0.687** | **0.474** |
| 45 | 0.24 | 0.537 | 0.662 |
| 55 | 0.20 | 0.219 | **1.000** |
| 60 | 0.19 | 0.131 | 1.000 |
| 100 | 0.14 | 0.087 | 1.000 |
| 299 | 0.14 | 0.089 | 1.000 |

At iteration 30 the policy is **predominantly inside** the basin — 68.7% of samples,
median 0.474, comfortably inside D1's 0.636. It then leaves, between iterations 45 and 70,
**while the noise std is still 0.19-0.24** — i.e. with plenty of exploration left.

The basin was not missed. It was occupied, and then vacated.

**3. THE FACT NEITHER SHAPE ANTICIPATED — leaving the basin PAID, enormously.**

| iter | frac inside | median \|a_j5\| | mean reward | EE error |
|---|---|---|---|---|
| 40 | 0.608 | 0.580 | **−79.48** | 0.2796 m |
| 50 | 0.408 | 0.793 | −51.96 | 0.2382 m |
| 60 | 0.131 | 1.000 | −10.27 | 0.2294 m |
| 70 | 0.075 | 1.000 | +6.71 | 0.2019 m |
| 75 | 0.072 | 1.000 | **+11.71** | 0.1739 m |

Reward goes **−79.5 -> +11.7** and EE error **0.280 -> 0.174 m** across exactly the window
in which j5 saturates. The migration is not a drift away from a good region; it is the
single largest reward improvement in the run.

The interior was held for ~50 iterations and never produced a reward above about −72.
Within 30 iterations of saturating, reward crossed zero.

## What this means for Stage 1e

**Do not touch `init_noise_std` or `entropy_coef`.** They are not the problem. The policy
samples the interior basin hundreds of times per step at every iteration including the
last, and it sampled it as the *majority* mode for the first ~45 iterations. More
exploration cannot help a region that is already being explored and actively rejected.

**The 1c "local optimum" framing is now doubtful, and that is the substantive finding.**
Under this reward and this plant, j5 saturation is not a trap the optimiser fell into —
it is what the objective pays for. Combined with Stages 1b and 1c, the picture is
consistent: raising the price of saturation (`action_l2` x5, `command_lead` x5, hinge
repositioned) did not move it because the task funnel is buying it back, and it is buying
it back for a *reason*, not by accident.

**The open question is therefore no longer "how do we reach the interior basin" but "is
the interior basin actually competitive under this reward at all?"** D1's `|a| <= 0.636`
result is an **IK-existence** statement about a static position target. It says nothing
about whether that posture set can be reached and held under a 0.15 rad/s bridge from a
randomised reset while a dense funnel pays for proximity at every step. Those are
different claims, and only the first has been measured.

**CAUSALITY IS NOT ESTABLISHED, and I am not claiming it.** The above is correlational
within one run: j5 saturation coincides with general policy improvement, and this data
cannot separate "saturating j5 caused the reward gain" from "the policy improved and
saturated j5 along the way". The clean separation is a **constrained run** — clip
`|a_j5| <= 0.7` in the action term and see what reward and EE error are achievable inside
the basin. If the constrained policy reaches comparable reward, saturation is gratuitous
and a per-joint posture term is the fix. If it plateaus near −72, the interior basin
cannot do the task as specified, and **metric 4's bar (RMS |a| <= 0.7) is the thing that
is wrong**, not the policy.

That experiment is Stage 1e's to run. It is a diagnostic, not a fix, and it is the
cheapest thing that would settle the question.

## Note on a contract test

`test_invariant_5_...` failed when the probe was added: its threshold INVENTORY caught
`INTERIOR_THRESHOLD` (0.7). That is the test working as designed — it pins every named
threshold constant in the detection path so a new one cannot appear unremarked, and its
own failure message asks for a deliberate update stating whether the new entry gates
anything. I updated `EXPECTED_THRESHOLD_SITES` and documented that `INTERIOR_THRESHOLD`
**gates nothing**: it lives in a `metrics`-group observation term that returns zeros and
that no network reads, it feeds `env.extras["log"]` only, and it never sees a detection,
a confidence or an estimate.

Flagged because Stage 1's brief placed contract tests out of scope. The alternative —
inlining the literal `0.7` so no named constant exists — would have made the scan pass
while hiding a real threshold, which is precisely what the inventory exists to prevent.
Suite green: **278 passed.**
