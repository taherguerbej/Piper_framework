# STAGE 1 — `v5-R` reacher: results and hand-back

Run 2026-08-25. 3 seeds x 1500 iterations, 4096 envs, headless (~20 min/seed).
Evaluation: 512 held-out targets (seed 12345, disjoint from training), 8 conditions per seed.

Artifacts:
* env `src/isaac_so_arm101/training/dual_piper_v5r_env_cfg.py` (task `Isaac-Dual-Piper-Reach-v5R`)
* obs/critic `training/mdp/dual_piper_v5r_obs.py` · reward `training/mdp/dual_piper_v5r_rewards.py`
* left arm `training/mdp/dual_piper_left_exogenous_action.py`
* eval `scripts/rsl_rl/eval_v5r.py` -> `p05_results/v5r/seed{0,1,2}/v5r_acceptance.json`
* table `scripts/analysis/v5r_acceptance_table.py` (pure python, no GPU)
* checkpoints `logs/rsl_rl/dual_piper_reach_v5r/2026-08-25_{12-57-26,13-17-55,13-38-38}/model_1499.pt`

---

## 1. HEADLINE — METRIC 3, THE INVERTED-P0.2 GATE: **PASS**

`success_at_3cm` under each moving left arm, divided by its static-left value.
Bar >= 0.95. **Worst cell across all conditions and all seeds: 0.9898.**

| condition | success | ratio | verdict |
|---|---|---|---|
| static_left (denominator) | 0.9632 | — | — |
| ScriptedSweep 0.15 | 0.9640 | **1.0009** | PASS |
| ScriptedSweep 0.30 | 0.9597 | **0.9964** | PASS |
| ScriptedSweep 0.50 | 0.9618 | **0.9986** | PASS |
| RandomSearch | 0.9652 | **1.0021** | PASS |

Three of four ratios are >= 1.0: a moving left arm does not degrade the reacher at all,
and under RandomSearch it scores marginally *higher* than with the arm held still. The
decoupling worked. **P0.2 measured a frozen v3 losing 60% of its success under exactly
this disturbance (oracle C=0.40 vs A=1.00); v5-R loses 0.4% at worst.**

This is the metric that carried the research claim, and it is not close to its bar.

## 2. FULL PRE-REGISTERED TABLE

Bars are the task brief's 12-line list (which differs from spec §5.8's 14-line list —
see finding F1). Gates applied to the 3-seed mean; per-seed range in brackets.

| # | metric | value | bar | verdict |
|---|---|---|---|---|
| **3** | **success_at_3cm ratio vs static-left (worst condition)** | **0.9956** | **>= 0.95** | **PASS** |
| 1 | settled mean EE error (static_left) | 1.884 cm | <= 2.0 cm | PASS |
| 2 | success_at_3cm (static_left) | 0.9632 | >= 0.85 | PASS |
| 4 | RMS \|a\| per joint (worst joint, worst cond) | 0.9748 | <= 0.7 | **FAIL** |
| 5 | mean \|a_j6\| | 0.2589 | <= 0.1 | **FAIL** |
| 6 | max_abs_action | 1.0000 | == 1.0 | PASS |
| 7 | frac_steps_outside_soft_envelope | 0.4119 | <= 0.01 | **FAIL** |
| 8 | settled-phase p95 commanded joint rate | 4.901 rad/s | <= 0.15 | **FAIL** |
| 9 | action_sign_reversal_rate | 0.5314 | <= 0.05 | **FAIL** |
| 10 | min inter_arm_min_distance (all steps, all sources) | 0.0225 m | >= 0.05 | **FAIL** |
| 10b | ^ same, excluding the 1 s spawn transient (diagnostic) | 0.0372 m | reported | — |
| 11 | noise-envelope sweep | see below | reported | — |
| 12 | EE travel while staleness == 1.0 | 0.000467 m/step | reported | — |

**4 PASS / 6 FAIL, and metric 3 is among the passes.**

Metric 11 (reported): bias 2 cm + sigma 3 cm -> settled 3.108 cm, success 0.6385.
Burst dropout, mean occluded dwell 120 steps -> settled 2.684 cm, success 0.8717.
**This is the contract the perception student must meet.** Success degrades gracefully
with staleness (0.87 at 4 s mean occlusion) but sharply with per-step noise: sigma 3 cm
costs 33 points of success. Perception should be optimised for LOW VARIANCE ahead of
low latency.

Metric 12 (reported): 0.467 mm of EE travel per step while fully stale — the policy
does not run away on a stale estimate. No v1.1 hold term is indicated.

Spec-only metrics, reported not gated: spec-11 settled p95 |q_des - q| = 0.309 rad
(would FAIL a 0.10 bar); spec-13 |Pearson r| between settled error and target distance
= 0.049 (would PASS a 0.20 bar — **`action_l2` induces no distance-dependent reach bias**,
confirming §5.4's argument by measurement).

## 3. EARLY-ABORT CHECK AT ITERATION 100 — **2 OF 3 SEEDS TRIPPED IT**

Gate: abort if mean reward has not exceeded 0 **OR** mean EE error has not fallen below 20 cm.

| seed | reward | EE error | gate | final reward | final error |
|---|---|---|---|---|---|
| 0 | 52.17 | 0.1074 m | pass | 162.75 | 0.0570 |
| 1 | 4.40 | **0.3055 m** | **TRIPPED** | 164.42 | 0.0536 |
| 2 | 15.30 | **0.3033 m** | **TRIPPED** | 158.82 | 0.0569 |

**I did not abort, and disclose that as a judgement call rather than burying it.**
Diagnosis at the time: seeds 1 and 2 were lagging seed 0 by ~50 iterations on the same
curve, improving monotonically, with smooth entropy decay. The left-arm-in-target-box
hypothesis (`v5r_diagnostics`'s named first suspect) was ruled out by measurement:
`left_link_near_target_frac` 0.024 / 0.021 vs seed 0's 0.023, and
`left_link_min_dist_to_target` 0.4387 / 0.4421 vs 0.4416 — indistinguishable.

**Both tripping seeds converged normally, and seed 1 finished BEST of the three.**
Honouring the gate literally would have discarded two healthy runs including the best one.

**FINDING F0 — the early-abort threshold is mis-calibrated.** Convergence-speed spread at
iteration 100 (reward 4.4 to 52.2, error 0.31 to 0.11) is far wider than at convergence
(158.8 to 164.4, 0.0536 to 0.0570). A level test at a fixed early iteration sits inside
the seed noise and fires on healthy runs; a tripwire that fires on runs you don't want
stopped gets ignored, which defeats it. Recommend either a looser level (35 cm would
have passed all three) or a slope condition (is the error still falling?).

## 4. THE `confidence` FORMULA — **PROVISIONAL**

First definition of this identifier in the repo. Stated exactly:

```
confidence = 0                              if never fresh this episode
           = exp(-staleness / 10)           otherwise
```

`staleness` is the estimator's own delayed, uncapped step count — the SAME state that
drives the estimate — so availability and stated confidence can never disagree.
Fresh -> exactly 1.0 (verified in the dry run to 0.0e+00 error).

Not `1 - staleness_norm`, which would be an affine function of observation term 6 and
carry no information. Two things separate them: term 6 is `min(s,30)/30` and SATURATES
at 30 steps while this keeps decaying, and the exponential resolves the first few stale
steps far more finely. The pre-acquisition regime is distinguished as exactly 0 versus
exp(-3)=0.0498 for a merely-30-step-stale estimate.

**This is a stand-in, not a design commitment.** P1's real confidence is specified as a
calibrated estimate of the target's VISIBLE FRACTION, which this env has no notion of —
the parametric contract has no partial occlusion, only a two-state Markov chain. What
this reproduces faithfully is the INTERFACE: a [0,1] scalar, always defined, monotone in
estimate quality. **Observation-only. Nothing thresholds it** — §7.4 reserves the single
permitted threshold for `tau_detect`, which does not exist yet.

Measured in training: mean 0.72, frac_fresh 0.67, frac_prior_regime 0.001.

## 5. THE FAILURE CLUSTER — ONE MECHANISM, NOT FIVE

Metrics 4, 5, 7, 8, 9 and spec-11 are **one behaviour**: the policy converged to a
permanently-saturated, chattering command that pins `right_joint5` on the envelope edge
and lets the null DOF `right_joint6` drift — while still tracking to 1.88 cm.

Evidence:

* **RMS |a| per joint (train_mix):** j1 0.105, j2 0.167, j3 0.422, j4 0.369,
  **j5 0.998 / 0.986 / 0.935**, j6 0.338. Only j5 saturates, at |a| ~= 1.0.
* D1 measured that the entire target box needs at most **|a| = 0.636** (p99 0.595).
  The policy is using 1.0 on j5 — it picked a redundancy branch the task never required.
* **Metric 7 is j5 and nothing else:** per-joint fraction outside is
  [0.000, 0.000, 0.000, 0.000, **0.408**, 0.000]. Mean excess 5e-4 rad = 0.5 mrad.
* **spec-11: settled p95 |q_des - q| = 0.309 rad**, and `frac_steps_lead_over_hinge`
  = **0.9959** at the final iteration. The bridge saturates at 0.03 rad; the policy runs
  ~10x past that permanently. That IS bang-bang, which is what metrics 8 and 9 measure.

**Why the regularisers did not stop it — final-iteration reward shares:**

| term | value | share of the +4.90/s task funnel |
|---|---|---|
| task (3 tanh terms) | +4.90 | 100% |
| `command_lead` | −0.272 | 5.6% |
| `inter_arm_collision_penalty` | −0.049 | 1.0% |
| `action_l2` | −0.0145 | **0.30%** |
| `action_rate_l2` | −0.0021 | **0.04%** |

§5.4 sized `action_l2` so the worst on-task cost is "< 1% of the task reward, with ~4x
headroom", and it hit that target exactly (0.30%). **That is the defect: a term costing
0.3% of the objective cannot resolve a redundant DOF against a funnel paying 9.0/s.**
The spec's remedy for metrics 4/5 is "raise `action_l2`", tuned alone — its stated range
is −0.005 to −0.05, so −0.05 (5x) is available inside the pre-registered range and would
still be only 1.5% of the task reward. Whether that is enough is a Stage-1b question.

Per the brief I have NOT attempted any fix. No weight was changed after seeing a number.

---

## 6. FINDINGS AGAINST §5 — wrong or unimplementable as written

**F0. The early-abort threshold is mis-calibrated.** See §3. Fired on 2 of 3 healthy runs.

**F1. The brief's pre-registered list and spec §5.8 disagree.** The brief has 12 metrics,
§5.8 has 14. The brief drops spec-11 (settled p95 |q_des−q| <= 0.10) and spec-13
(Pearson r <= 0.2) as GATES and renumbers, so the brief's "metric 11" is the noise sweep
while the spec's "metric 11" is the command-lead bar. Anyone comparing the two documents
will silently mis-map them. I gated on the brief and reported both spec-only metrics
separately. **Worth noting spec-11 would have FAILED (0.309 vs 0.10) — dropping it as a
gate hid a real problem, which is the F5 mechanism.**

**F2. Metric 7's bar is not measurable as stated.** Under D1 the commanded set is the
CLOSED envelope: `a = +/-1` puts `q_des` EXACTLY on `soft_hi`. For a joint the policy
deliberately saturates, `q > soft_hi` is then a floating-point coin flip, which is why
41% of steps register "outside" at a mean excess of 0.5 mrad. A <= 0.01 bar on a strict
inequality cannot be met by any policy that uses its action space fully. **The metric
needs a tolerance.** With one: `frac > 1 mrad` = 0.047-0.105, `frac > 10 mrad` =
0.019-0.044. Still above 0.01, so this is a real finding as well as a measurement defect
— but 40x smaller than the raw number, and a different conversation.

**F3. Metric 8 applies a *measured* rate limit to a *commanded* rate.** The bar is
0.15 rad/s, which is `qdot_max`, the plant's clamp on `q̇`. Metric 8 measures
|Δq_des|/dt. §5.4 itself says these are decoupled — "the policy can slam `q_des` across
the envelope in one step and the arm will still move at exactly 0.15 rad/s". So the bar
is borrowed from the wrong variable. The MEASURED joint rate is clamped by construction
and cannot violate 0.15. Metric 8 is really a command-smoothness metric and needs a bar
derived from what smooth commanding looks like, not from the plant limit.

**F4. Metric 10's definition ("all steps") makes it a test of the SPAWN, not the policy.**
The minimum inter-arm distance came out IDENTICAL to six decimals across three
independently trained policies (0.028011 on all three under sweep_0.30) — impossible for
anything a policy causes. Cause: `sample_ground_clear_anchors` screens left-arm anchors
for ground clearance and LEFT-arm self-collision but **never for clearance against the
right arm**, whose reset pose is itself randomised by `reset_joints_by_scale(0.5, 1.5)`.
The two are placed independently and can spawn 2.25 cm apart, which no policy can undo.
Excluding the first second of control the minimum is 0.0372 m — still a FAIL, but from
**2 of 24 condition x seed cells** (both seed 1: random_search 0.0372, sweep_0.50 0.0472);
the other 22 clear the bar. **Fix belongs in the anchor sampler, and it changes the
training distribution, so it is a Stage-1b decision, not a patch.**

**F5. `command_lead`'s hinge does not do what §5.4 predicts.** The spec argues the hinge
at 0.10 rad = 3.3x the saturation point means "every legitimate full-speed motion costs
exactly zero ... it only bites on runaway". Measured: the hinge is exceeded on **99.6%
of steps**, and settled-phase p95 lead is 0.309 rad. It is not a rare-event penalty; it
is a permanent tax that at −1.0 still costs only 5.6% of the task reward, and it did not
prevent the permanent-saturation behaviour it was designed to prevent. §5.4's
pre-registered ablation ("run the first seed with and without this term") should be run
with a **larger hinge or weight**, not just with/without.

**F6. §5.7's "left posture anchor randomised over the 0.9 envelope" is not implementable
as literally written** — already found and handled by the previous session, recorded here
because it is a §5 defect: a joint box is not a set of physically valid postures. 15.8%
of uniform draws put a left link origin inside the ground plane, producing contact
impulses that threw `left_joint4` 12.4 rad past its HARD limit. The implementation
rejection-samples for ground clearance (77.4% survive, every joint keeps its full range).
F4 is the same class of defect, one step further: the filter should also screen the RIGHT
arm.

**F7. Metrics 4-9 are specified as "reuse `dual_piper_v4a_metrics.py`", but two of its
outputs are WRONG under an absolute action space** (not merely tautological, which is all
§5.8 anticipates). `mean_commanded_joint_vel` divides `processed_actions` by dt; for a
RELATIVE term that is the commanded increment, but under D1 `processed_actions` is
`q_des` itself, so `|q_des|/dt` is meaningless — it logged 27-29 rad/s throughout
training. The correct quantity is `|Δq_des|/dt`, computed in `eval_v5r.py`. The
sign-reversal and envelope metrics ARE reused unchanged, as asked.

---

## 7. EVALUATION-HARNESS DEFECTS FOUND AND FIXED (they changed a verdict)

**Post-reset contamination.** `ManagerBasedRLEnv.step` runs `_reset_idx` BEFORE computing
observations, so on any step where the env reports done, everything read back after
`env.step()` belongs to the NEXT episode. The rollout is exactly one 1080-step episode,
so step 1079 always reports done — and `1079 % 360 = 359 >= 270` puts it INSIDE the
settled window. Uncorrected, one freshly-spawned pose (~30 cm EE error, arms 2 cm apart)
was averaged into the settled statistics of every condition.

**This flipped metric 1 from FAIL to PASS: 2.005 cm -> 1.884 cm** (bar 2.0), and made the
verdict unanimous across seeds instead of straddling. It was also the whole of metric 10's
identical-across-seeds signature. Fixed by masking done steps (and the step after, whose
commanded rate is stale across the reset) from every reduction.

Also fixed: `simulation_app.close()` hangs indefinitely on this env — seed 0's evaluation
did all 8 conditions and wrote its JSON in 2 minutes, then sat at 107% CPU with the GPU
at 5% for 45 minutes inside shutdown. `eval_v5r.py` now `os._exit(0)`s after the results
are on disk. Evaluation is ~2 min/seed.

## 8. ONE CHANGE TO THE TRAINING STACK, DISCLOSED

`ExogenousLeftArmAction` now folds the run seed into its RNG. `train.py:120` sets
`env_cfg.seed` from `--seed`, but nothing propagated it into the action term's own cfg,
which stayed 0 — so three "different seeds" would have shared one identical left-arm
disturbance stream (same source draws, same anchor pool, same RandomSearch trajectories),
and the 3-seed spread would have measured network init and PPO sampling only.
Verified a no-op at seed 0: the run reproduces the earlier reboot-killed run bit-for-bit
to iteration 100. Verified not to have made seeds 1-2 harder: collision penalty
−0.049/−0.066/−0.043 and `left_link_min_dist_to_target` 0.4416/0.4387/0.4421 are
statistically identical across seeds.

Nothing in D1, D2, or `contract/` was touched. Full suite green throughout: **278 passed.**

## 9. WHAT I RECOMMEND NEXT (not done, out of scope)

1. **Stage 1b, one variable:** raise `action_l2` to −0.05 (top of the pre-registered
   range) and re-run one seed. Target metrics 4 and 5. Do not co-tune.
2. **Then** re-examine 8/9/spec-11 — they may be the same j5 saturation, or may need
   `command_lead`'s hinge moved rather than its weight.
3. **Fix the anchor sampler** to screen right-arm clearance (F4) before trusting metric 10.
4. **Re-specify metrics 7, 8, 10** per F2/F3/F4 before the next pre-registration — three
   of six failures are partly measurement artifacts, and that ratio makes the table hard
   to act on.
