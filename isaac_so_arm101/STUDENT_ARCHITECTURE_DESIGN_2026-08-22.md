# Modular student architecture — design specification, v1

**Date:** 2026-08-22
**Status:** design specification. Implementable as written. Supersedes nothing until you approve it.
**Scope:** simulation. No hardware, no ROS, no CAN, no ZED.

**What was done to produce this.** Read-only analysis. `TEACHER_STUDENT_STRATEGY_V2.md` (1580
lines), `HANDOFF_architecture_review_2026-08-20.md`, `HANDOFF_P02_frozen_teacher_2026-08-19.md`,
`V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md`, the v3 / v4a / `piper_reach` env configs, the
`teacher_compat` package, `perception/estimator.py`, and `oscbf/dual_arm/{dual_policy_deploy,dual_config}.py`.
Three new CPU-only measurements were run (§2) — pure numpy/scipy over the URDF, no Isaac Sim, no
GPU, no training. **No repository file was created, modified or deleted.** The scripts for the new
numbers live in the session scratchpad and are reproduced verbatim in §12.

---

## 1. Executive summary

The modular decomposition is right, and the reasons are stronger than "accidental coupling". But
the first design decision is not observation design — it is **action-space geometry**, and the
existing plan gets it wrong in a way that would reproduce v3's central defect.

**Five decisions, in order of how much they constrain everything else.**

**D1 — The action space is the deployment-legal joint box, normalised.** For both students:

```
q_des = c + s ⊙ clip(a, −1, +1)          c = ½(soft_lo + soft_hi),  s = ½(soft_hi − soft_lo)
```

where `soft_lo/soft_hi` are `asset.data.soft_joint_pos_limits` (IsaacLab
`soft_joint_pos_limit_factor = 0.9`), which are *numerically the same box* the deployment filter
enforces via `dual_config.py`'s `joint_limit_factor = 0.9`. Consequences: `|a| ≤ 1` is
envelope-legality; `a = 0` is the joint-range centre; nothing can be commanded that the QP is
obliged to fight. **New measurement (§2.1): every IK solution for the right arm's entire target
box lies inside this envelope, and needs at most `|a| = 0.64`.** The task never requires an illegal
posture — v3's illegal postures were reward pathology, not necessity.

**D2 — v3's action scale is not merely unpenalised, it is undersized, and this changes the fix.**
**New measurement (§2.2): at v3's right-arm `scale = 0.25`, `|a| ≤ 1` covers 0.0% of v3's own
target box. At `scale = 0.5` it covers 10.2%.** The binding joint is `right_joint2`, which needs a
median 0.734 rad and up to 1.171 rad of travel from `Q_DEFAULT_RIGHT`. So v3 *had* to emit
`|a| ≈ 2.9` (median) to 4.7 (worst) just to reach; the excess above that is the missing `action_l2`.
The 2026-08-20 handoff's prescription — keep v3's action semantics, add `action_l2` at −0.01 —
would leave a penalty whose cost grows as the square of target distance while the scale still
cannot express the far half of the box. **Both have to be fixed, and D1 fixes them together.**

**D3 — No symmetric box anchored at `Q_DEFAULT` can work.** **New measurement (§2.3): the IK
solution set is strongly asymmetric about the default pose** (`j2 ∈ [1.12, 1.97]` against a default
of 0.80; `j5 ∈ [−0.62, −0.14]` against −0.60). A symmetric per-joint scale about `Q_DEFAULT`, clipped
into the 0.9 envelope, covers 32% of the box. The anchor has to move off `Q_DEFAULT` — which D1 does
for free by anchoring at the envelope centre.

**D4 — The rate limit belongs in the plant, not in the action space.** v4a's exploration wall is
usually described as a property of the delta action space. It is not: **any** mechanism that caps
joint motion at 0.005 rad/step gives ~`√n · 0.005` ≈ 0.15 rad of undirected exploration per
900-step episode. The wall is the 0.15 rad/s clamp itself. That yields a clean split:

- **Reaching tolerates it** — the three-tanh funnel has gradient everywhere, and 0.15 rad of joint
  motion is ≈ 6 cm of EE motion, far above the noise floor of a `std = 0.3` tanh.
- **Search does not** — the pointing reward is exactly zero outside the 55° cone
  (`dual_piper_teacher_obs.py:397`) and the reset offset is ±0.6 rad. 0.15 rad cannot cross it.

So: set the sim actuator's `velocity_limit_sim` to the deployment clamp (0.15 rad/s, currently
**1.5 rad/s — a 10× sim-to-real plant gap sitting under every policy in this repo**), keep the
action space absolute so exploration in `q_des` stays instantaneous, and densify the search reward
before training search. **Do not adopt v4a's delta/slew action space for either student.**

**D5 — Each student is trained against a *perception contract*, never against the other modules.**
The reaching student's estimate comes from a parametric error model whose availability is driven by
a contract-level dropout process, **not** by where the scripted left arm actually points. Otherwise
the reaching reward is non-stationary in left-arm behaviour and we have rebuilt the coupling we are
removing. The perception student is swapped in only at integration, and the acceptance test at that
point is "is the measured error distribution inside the contract envelope the students trained
against?" This is what lets all three tracks train in any order.

**One inversion of the P0.2 experiment is the headline acceptance metric.** P0.2 asked: does a
frozen policy tolerate left-arm variation? Answer: no. The reaching student is therefore *trained*
on that variation — the left arm is driven by `teacher_compat/left_arm_sources.py`'s clamp-legal
sources throughout — and its pre-registered bar is that `success_at_3cm` under
`ScriptedSweepLeftArm` stays ≥ 0.95 × its static-left value. That converts the negative result into
a constructive one and reuses the P0.2 harness rather than discarding it.

---

## 2. New measurements made for this review

All CPU, all seconds to minutes, all read-only. Scripts in §12.

### 2.1 The task fits inside the deployment envelope

2048 targets sampled from `CommandsCfg.right_ee_pose.ranges`, position-only damped-least-squares IK
seeded at `Q_DEFAULT_RIGHT` (the same solver `scripts/analysis/v4a_preflight_0a.py` already uses and
which is FK-validated against Isaac Sim by `v4a_preflight_0a_fkcheck.py`). 2048/2048 converged,
median residual 0.02 mm.

| | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| IK solution range (rad) | [0.000, 0.709] | [1.123, 1.971] | [−1.796, −0.635] | [−0.598, 0.000] | [−0.618, −0.138] | 0 |
| 0.9 soft envelope | ±2.356 | [0.157, 2.983] | [−2.819, −0.148] | ±1.571 | ±1.098 | ±1.885 |
| inside envelope? | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |

**100.0% of solutions are inside the 0.9 soft envelope.** Enforcing the envelope in the action space
therefore costs nothing in reachability. v3's envelope-illegal postures were not required by the
task.

Under D1's normalisation the same solutions need `|a|` of at most **0.636** (p99 0.595), leaving 36%
headroom. `Q_DEFAULT_RIGHT` maps to `|a| = [0, 0.545, 0.212, 0, 0.546, 0]` — the reset pose sits
comfortably inside.

### 2.2 v3's action scale cannot express v3's own task

Coverage = fraction of targets whose IK solution is reachable with `|a| ≤ 1` under
`q_des = Q_DEFAULT + scale · a`:

| scale | coverage | envelope violations at `|a| = 1` |
|---|---|---|
| **0.25 (v3 right arm)** | **0.0%** | none |
| 0.5 (v3 left arm, `piper_reach`) | 10.2% | j5 |
| 1.0 | 95.0% | j2, j5 |

Per-joint travel required from `Q_DEFAULT_RIGHT` (rad):

| | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| median | 0.340 | **0.734** | 0.173 | 0.249 | 0.159 | 0.000 |
| p95 | 0.608 | **0.998** | 0.442 | 0.445 | 0.302 | 0.000 |
| max | 0.709 | **1.171** | 0.596 | 0.598 | 0.462 | 0.000 |

**Reading.** `|a| ≈ 2.9` median and `≈ 4.7` worst were *mandatory* at scale 0.25. v3's measured
10–12 is that mandatory floor plus unpenalised excess plus a noise std that grew to 1.34. This does
not contradict the 2026-08-20 handoff's finding that `action_l2` is the difference between
`|a| = 11` and `|a| = 0.74` — it bounds it. `piper_reach` reached `|a| = 0.74` on a target box that
is effectively a fixed point (`y ∈ [0.10, 0.15]`, `z` constant); that existence proof does not
transfer to a box that needs 1.17 rad of `j2`.

Consequence if you kept scale 0.25 and only added `action_l2 = −0.01`: cost at the far corner is
`0.01 · Σⱼaⱼ² ≈ 0.01 · 4.7² ≈ 0.22`/step versus ~8 for tracking — small, but it grows with the
square of target distance, so it induces a **distance-dependent reach bias**. D1 removes it.

### 2.3 `right_joint6` is a null DOF for the reach objective

Position-only tracking of the `right_link6` **origin** does not depend on `joint6` at all: its
required travel is exactly 0.000 rad for all 2048 targets. It is a genuine redundancy, and with
v3's reward set it is priced at zero (no `action_l2`, zero velocity when parked, zero action-rate
when constant). That is the same zero-cost-attractor mechanism the handoff identified on the left
arm, present on the right arm too — it just never mattered because nothing observed it.

### 2.4 Camera bearing authority per left joint — v3 pointed with its weakest joint

Derivative of the optical `+Z` axis w.r.t. each left joint at `Q_DEFAULT_LEFT`, using the
`ZED_OPTICAL_OFFSET_POS/QUAT` constants (`dual_piper_teacher_env_cfg.py:64-65`):

| joint | bearing authority | camera translation | bearing swing available inside 0.9 envelope | travel time at 0.15 rad/s |
|---|---|---|---|---|
| left_joint1 | 26.6 °/rad | 0.027 m/rad | 33.9° / 55.1° | 9.0 s / 22.4 s |
| left_joint2 | **57.3 °/rad** | 0.517 m/rad | 36.8° / **125.1°** | 4.3 s / 14.6 s |
| left_joint3 | **57.3 °/rad** | 0.348 m/rad | **92.7°** / 60.3° | 10.8 s / 7.0 s |
| left_joint4 | 32.4 °/rad | 0.140 m/rad | 47.1° / 47.1° | 10.5 s / 10.5 s |
| left_joint5 | **57.3 °/rad** | 0.151 m/rad | 28.5° / **97.3°** | 3.3 s / 11.3 s |
| left_joint6 | **0.02 °/rad** | 0.084 m/rad | 0.0° / 0.0° | — |

Three things fall out:

1. **`left_joint6` is pure image roll.** The optical axis is parallel to the j6 axis; rotating it
   changes what the picture looks like, never where the camera looks. It has no place in a search
   action space.
2. **`left_joint1` — the joint v3's pointing reward actually used — has the *weakest* bearing
   authority of the five that work**, less than half that of j2/j3/j5. v3 pointed with its worst
   lever because the reward pathology had pinned the other four against their stops. This is an
   independent confirmation of the degenerate-input story from a direction the weight-norm analysis
   could not see.
3. **Search authority is ample but slow.** ~100° of bearing swing is available, but at 0.15 rad/s a
   90° correction costs 7–15 s. Search episode length and the left-arm velocity clamp are therefore
   first-class design parameters, not defaults (§7.6).

### 2.5 An action-rate reward cannot buy clamp legality

`piper_reach` at `action_rate` weight −0.005 converged to `Episode_Reward/action_rate = −0.00026`,
i.e. mean `Σⱼ(Δaⱼ)² = 0.052` over 6 joints ⇒ **RMS `Δa` = 0.093 per joint per step**. Under D1's
scales at 30 Hz, clamp legality (`|Δq_des| ≤ 0.005` rad/step) needs `|Δa| ≤ 0.005/sⱼ`, i.e.
**0.002–0.005**. That is 20–45× smaller than the best a well-behaved rate penalty has produced in
this repo. **Rate legality is structural or it does not exist.** Hence D4.

### 2.6 The deployment plant, stated precisely

`dual_policy_deploy.py`: `K_BRIDGE = 5.0`, `--qdot-max` default **0.15 rad/s**, `CONTROL_DT = 0.01`,
`joint_limit_factor = 0.9`. So `qdot_des = 5·(q_des − q)` saturates the OSCBF box whenever
`|q_des − q| > 0.03 rad`. **The deployed plant is a 0.15 rad/s bang-bang slew with a 0.03 rad
proportional zone at the end.** The sim plant is an implicit PD (stiffness 200…20, damping 100…10)
with `velocity_limit_sim = 1.5` — ten times faster. Setting `velocity_limit_sim = 0.15` for training
closes most of that gap with one config line and no change to the action space.

---

## 3. Naming: these are not students of v3

**Recommendation: stop calling the reaching and search policies "students".**

There is exactly one place in this programme where a teacher→student relation genuinely exists: the
perception module, where a privileged analytic estimator (`estimated_target_position`, which reads
the true target) is replaced by a sensory network (RGB-D → `point_cam`). That is real distillation
across an information boundary, and "P1 perception student" is the correct name.

Reaching and search have no teacher. They are trained from reward, in a new action space in which
v3's actions are **not even representable** — `q_des = Q_DEFAULT + 0.25·a` at `|a| = 11` puts
`right_joint2` at 3.55 rad, outside the *hard* URDF limit of 3.14. Calling them "students" imports
an expectation of distillation that we are explicitly rejecting and that could not be honoured
anyway.

**Proposed names:** `v5-R` (reacher) and `v5-S` (searcher), collectively **modular task policies**.
v3 keeps three jobs and loses one: it remains the **A′ baseline**, the **interface definition**
mirrored by `dual_policy_deploy.py:311-326`, and the **P0.2 harness with its validated intervention
seam**. It is never a supervisor.

---

## 4. A — Perception student (P1)

Unchanged in substance from `STRATEGY_V2 §8`; restated here only where the modular decomposition
changes something. **Still gated on P0.5 (re-run after the settling blocker) and P0.6.** Nothing
below is on the critical path for §5 or §6.

**Observation.** Single frame: RGB `(H, W, 3)` + `distance_to_image_plane` `(H, W, 1)` at the
P0.5-selected resolution. **No proprioception, no camera pose, no history.** Excluding camera pose
is deliberate: with it the network can regress the label through the pose prior instead of the
image, which makes the error viewpoint-correlated in exactly the way §2.7's OPEN item warns about.

**Action / output.** `point_cam ∈ ℝ³` (metres, optical frame) and `confidence ∈ [0, 1]`. **No robot
actions, ever.**

**Loss.** Masked Huber on `point_cam` over CLEAR (full weight) and PARTIAL (weighted by visible
fraction); **fully masked out on HIDDEN** — a hidden target contributes no position gradient at all,
which is the mechanism that prevents hallucination. Confidence: binary cross-entropy against the
frustum-derived visibility label, plus a calibration term. Reported separately, never summed.

**Training target.** Frustum-derived visibility (P0.6) — never the 55° cone — plus rendered
occlusion fraction and ground-truth `point_cam`.

**Evaluation.** `STRATEGY_V2 §8.4` unchanged. Headline safety metric remains false-high-confidence
rate on HIDDEN.

**What the modular decomposition adds:** the perception student's deliverable is not just a network,
it is a **measured error distribution** — bias, σ, dropout process, confidence calibration curve,
each as a function of viewpoint and range. That distribution is what gets compared against the
contract in §7 stage 4.

---

## 5. B — Reaching student (`v5-R`)

### 5.1 Observation — 26-D, and why each term survives

| # | dims | term | needed because | at deploy? | privileged? | coupling |
|---|---|---|---|---|---|---|
| 1 | 6 | `right_q_norm = (q − c)/s` | the state the action space is expressed in; `a = q_norm` is exactly "hold" | yes (encoders) | no | right arm only |
| 2 | 6 | `right_qdot_norm = q̇ / 0.15` | second-order plant ⇒ needed for Markov; normalised by the clamp so the range is [−1,1] | yes (`estimated_velocity()`) | no | right arm only |
| 3 | 6 | `right_last_action` | under a rate-limited plant `q ≠ q_des`; the previous action **is** the current command state, so this is the integrator, not a nicety | yes | no | none |
| 4 | 3 | `target_pos_rightbase` | the arm is not translation-invariant; the same relative vector at different absolute positions needs different joints | yes (via adapter) | **no — it is the estimate, not the truth** | none |
| 5 | 3 | `ee_to_target` (from `right_link6` **origin**) | carries 90.2% of v3's layer-0 weight energy; the servo signal | yes | no | none |
| 6 | 1 | `staleness = min(s, 30)/30` | with a stochastic estimate, staleness predicts estimate error, so the privileged reward makes it earn its place without a dedicated term | yes | no | none |
| 7 | 1 | `confidence` | makes "do not commit yet" *expressible* — the thing `STRATEGY_V2 §3` item 3 identified as structurally absent from v3 | yes | no | none |

**Rejected, with reasons:**

- **`inter_arm_min_distance` — rejected.** 0.2% of v3's layer-0 energy, 0.9% of the P0.2 gap, and
  right-arm deflection was *lower* under the sweep. The right arm never learned avoidance; the left
  arm did. Including it re-couples the reacher to left-arm state for a signal it demonstrably does
  not use. Collision stays in the **reward** (privileged) and in **OSCBF** at deployment.
- **Every left-arm term — rejected.** That is the point of the exercise. §2 of the 2026-08-20
  handoff establishes nothing is lost: those dims were near-constants.
- **`left_camera_frame_pose` — rejected.** Pure function of left joints.
- **Observation history — rejected for v1.** Terms 1–3 plus a first-order plant make the MDP
  effectively Markov. First ablation to try if the settled error plateaus above 2 cm.
- **Target velocity / estimate derivative — rejected for v1.** The target is piecewise-constant
  between resamples; a derivative is a delta function.

**Duplication, stated honestly.** Terms 4 and 5 are redundant given term 1 and forward kinematics,
and terms 3 and 1 are redundant if the plant tracked perfectly. Both redundancies are kept because
they save the network from learning FK and from inferring command lead — 6 dims is a trivial price
and `piper_reach`'s 25-D set makes exactly the same trade. **Ablation order if you want to prune:
term 2 (velocity) first, then term 4.**

**Normalisation.** All joint quantities are expressed in the *same* normalised envelope coordinates
as the action (§5.2). This is not cosmetic: it puts every joint on one scale (`joint_pos_rel` does
not — j5's range is half of j1's), and it makes `a = q_norm` mean "hold position", which is the
identity the policy should be able to express trivially. `empirical_normalization` stays **off**, as
in v3 and `piper_reach` — the normalisation is analytic and identical in sim and deploy.

### 5.2 Action — 6-D, absolute, normalised inside the 0.9 envelope

```
a ∈ ℝ⁶,  clipped to [−1, +1]  in the action term AND via agent_cfg.clip_actions = 1.0
q_des = c + s ⊙ a
c = ½(soft_lo + soft_hi) = [ 0.0000, 1.5700, −1.4835, 0.0000, 0.0000, 0.0000]
s = ½(soft_hi − soft_lo) = [ 2.3562, 1.4130,  1.3352, 1.5705, 1.0980, 1.8850]
```

`c` and `s` **must be read from `asset.data.soft_joint_pos_limits`**, not hard-coded; the literals
above are for review only. They are what `soft_joint_pos_limit_factor = 0.9` yields on this URDF and
they equal the box `dual_config.py`'s `joint_limit_factor = 0.9` enforces at deployment.

**Answers to the six questions in your §8:**

1. **What does the network predict?** An absolute desired joint position, in units of the
   deployment-legal envelope. Not a delta, not a velocity, not a Cartesian pose.
2. **Numerical range?** `[−1, +1]` per joint, hard-clipped. `|a| = 1` is exactly the soft limit.
3. **Normalisation?** Affine map onto the soft envelope. Same map used for the position
   observation, so action and state share one coordinate system.
4. **Joint limits?** Handled *by construction* — the commanded position cannot leave the envelope.
   No `joint_pos_limits` reward term needed (§5.3). Physical overshoot is bounded by the velocity
   clamp and is measured, not assumed.
5. **Rate limits?** **Not in the action space.** Imposed on the plant: set right-arm
   `velocity_limit_sim = 0.15` (from 1.5) so the sim arm moves at deployment speed. `action_rate_l2`
   remains as a *smoothness* term, not a safety mechanism (§2.5 shows it cannot be one).
6. **Mapping into the control stack?** Unchanged seam: `q_des → qdot_des = K_BRIDGE·(q_des − q) →
   12-DOF OSCBF QP → apply_control`. The only deploy-side change is the `Q_DEFAULT + scale·a` line
   becoming `c + s·a`, which must come from a single shared constant source with a round-trip test
   against the sim's `soft_joint_pos_limits`.

**Why not the alternatives.**

- *Delta joint position (v4a)* — buys clamp legality we get from the plant instead, and costs the
  exploration property that is the one thing v3 got right. Rejected.
- *Joint velocity* — maps more directly onto the OSCBF QP's decision variable, which is genuinely
  attractive, but it discards positional anchoring (no fixed point without integrating) and it
  replaces the validated position-bridge seam. Record as a live alternative for v6, not v1.
- *Cartesian EE pose* — needs an IK/Jacobian layer, and the redundancy resolution then lives outside
  the policy where no reward can price it. Rejected for reaching.
- *Absolute anchored at `Q_DEFAULT`* — killed by §2.3: no symmetric box covers the target set.

### 5.3 Reward

**Mandatory task objective — keep v3's funnel exactly.** It is the one part of v3 that
demonstrably works (1.5 cm; `piper_reach` reproduces 1.6 cm with the same shape).

| term | weight | status |
|---|---|---|
| `right_ee_position_tracking` tanh, std 0.30 | **+2.0** | validated, do not touch |
| `right_ee_position_tracking_fine` tanh, std 0.10 | **+3.0** | validated |
| `right_ee_position_tracking_ultra` tanh, std 0.02 | **+4.0** | validated |

All three are **privileged**: computed against the true commanded target, never the estimate. This
is what lets `staleness` and `confidence` acquire meaning without a dedicated reward term.

**Safety.**

| term | weight | status |
|---|---|---|
| `inter_arm_collision_penalty` (threshold 0.05, sharpness 50) | **−10.0** | **privileged reward, absent from the observation.** This is the responsibility transfer: the right arm now owns collision avoidance in reward, and OSCBF owns it at runtime. |

**Regularisation.**

| term | weight | rationale |
|---|---|---|
| `action_l2` | **−0.01 (starting hypothesis)** | Under D1's parameterisation `a = 0` is the joint-range centre, so this term is simultaneously an action-magnitude penalty **and** a joint-centering / limit-avoidance prior. It is also the only force acting on the null DOF `j6` (§2.3). |
| `action_rate_l2` | **−0.01 (starting hypothesis, 10× v3)** | Smoothness only. Sized against the observation that `piper_reach` at −0.005 gives RMS `Δa = 0.093`; we want the settled-phase command quiet, not the transient slow. |
| `joint_pos_limits` | **dropped** | Redundant under D1 — the command cannot leave the envelope. Log `frac_steps_outside_soft_envelope` instead; re-add at −2.0 only if that metric is non-zero. |
| `joint_vel_l2` | **dropped** | Under a 0.15 rad/s plant the velocity is already capped, and this term directly fights time-to-target. v3's −0.0005 was ~0.1% of total reward in `piper_reach`. Log it; re-add if the arm oscillates. |

**On the `0.01` from `piper_reach`: starting hypothesis, and it must be re-derived — not reused
as validated.** The number was tuned in a different action parameterisation (anchor `Q_DEFAULT`,
scale 0.5, 60 Hz, near-fixed target). Under D1 the same weight means something different because
`a = 0` moved. Tune it against the pre-registered acceptance metrics in §5.7 (`RMS|a| ≤ 0.7`,
`|a_{j6}| ≤ 0.1`), and **tune it alone** — do not co-tune it with the tracking weights.

**Explicitly NOT included:**

- No action-distillation term against v3. v3's actions are not representable in this space (§3).
- No confidence-gated tracking reward for v1. Gating a privileged reward on a stochastic
  observation makes the objective non-stationary. If the acceptance metric "EE travel while stale"
  is bad, add a small `−w · ‖Δa‖² · 1[confidence < τ]` **hold** term in v1.1 — never a gate on the
  tracking term itself.

### 5.4 Policy loss

**PPO from scratch. Not BC, not BC→PPO.**

- Reaching a 3-D point with a 6-DoF arm has been solved twice in this repo (v3's right arm at
  1.5 cm; `piper_reach` at 1.6 cm in 550 iterations ≈ minutes). Distillation compresses behaviour
  you cannot cheaply re-derive; this is cheap to re-derive.
- The only available demonstrator is v3, whose action trace is **not expressible** in the new action
  space (§3). Cloning its realised `q(t)` instead is possible but pointless.
- BC pre-training would inject v3's distribution and then require PPO to unlearn it.

**On the 25-D BC probe proposed in the 2026-08-20 handoff §9: not required for the build, worth
running for the write-up.** Its first two bars answer "is v3's specific right-arm function
recoverable from right-side observations?" — which is moot once we stop preserving v3's function,
and which `piper_reach`'s existence proof already answers affirmatively for a *fresh* policy. Its
third bar (`student on C ÷ student on A ≥ 0.95`) is different and does have value: it is the
direct, non-tautological demonstration that the P0.2 collapse is removable **by observation design**.
If the paper wants that sentence, run the probe. If it does not, skip it — §5.7's inverted-P0.2
acceptance metric measures the same claim on the policy we are actually going to ship, which is
strictly better evidence.

**Optimiser.** Identical to v3 / `piper_reach`: MLP `[256, 128]` ELU, `init_noise_std = 1.0`,
lr 5e-4 adaptive-KL (target 0.01), clip 0.2, 24 steps/env, 5 epochs, 4 minibatches, γ 0.99, λ 0.95,
`max_grad_norm` 1.0. `entropy_coef = 0.005` (v3's, not v4a's 0.001 — v4a lowered it to stop the
policy pinning against a clamp that we are no longer imposing on the action). `clip_actions = 1.0`.
`empirical_normalization = False`.

### 5.5 Critic input — asymmetric actor-critic

Actor sees the 26-D `policy` group. Critic sees `policy` + a `critic` group of privileged terms:

| dims | privileged term | why the critic wants it |
|---|---|---|
| 3 | true target position | removes estimate noise from the value target — the single largest variance source |
| 3 | true `ee_to_target` | same |
| 1 | `inter_arm_min_distance` | the collision penalty is a function of it; without it the value function cannot explain that reward |
| 6 | left `q_norm` | the left arm is an exogenous disturbance during training; the critic can attribute reward to it, the actor must not |

Critic obs = 39-D. Wire with IsaacLab's two-group convention and
`obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}`. **Verify this is supported by
the installed `rsl_rl` (3.0.1) before relying on it**; if not, fall back to a symmetric critic — it
costs variance, not correctness.

### 5.6 Training environment

A new env cfg. **Both arms present** (the collision reward needs them), right arm is the policy:

| element | setting | why |
|---|---|---|
| left arm | driven by `teacher_compat/left_arm_sources.py` — `ScriptedSweepLeftArm` and `RandomSearchLeftArm`, amplitude/seed randomised **per episode** | domain randomisation over exactly the posture variation that broke v3. This is the fix for P0.2, applied at training time. |
| left-arm posture anchor | randomised per episode over the 0.9 envelope, **not** `Q_DEFAULT_LEFT` | v3 saw one posture; `v5-R` must see the whole legal set |
| target estimate | `estimated_target_position` with `force_visible = True` **and** an independent contract-level dropout process (`teacher_compat/dropout.py`'s two-state Markov chain) | **D5.** Availability must not be a function of where the scripted left arm points, or the reward becomes non-stationary in left-arm behaviour |
| estimate error model (nominal) | bias `U(±0.01)` m/axis per episode, σ 0.01 m/axis per step, 1-step delay | v3's, so A′ comparisons are like-for-like |
| estimate error model (randomised) | bias up to ±0.02, σ up to 0.03, burst dropout with mean occluded dwell 30–120 steps | the acceptance envelope from `noise_envelope_results.csv`, plus the sustained-staleness regime that sweep never tested |
| right-arm actuator | `velocity_limit_sim: 1.5 → 0.15` | **D4** — close the 10× plant gap |
| policy rate | 30 Hz (`sim.dt = 1/60`, `decimation = 2`) | matches deployment and the existing obs/deploy contract |
| target resample | **12 s** | at 0.15 rad/s the worst hop from default takes 7.8 s and the worst target-to-target hop 5.1 s (both are saturation lower bounds); 12 s leaves ≥35% to settle |
| episode length | **36 s** (3 targets) | episode length does not change wall-clock per iteration — `num_steps_per_env` does — so this is nearly free |
| reset | `reset_joints_by_scale(0.5, 1.5)` on the right arm, as v3 | |
| envs | 4096 | no rendering; v3/v4a ran 1500 iterations in ~25 min at this width |

**A note on the timing numbers.** They come from `v4a_preflight_0a.py` and are lower bounds
assuming every joint saturates toward the solution from step 0. A real policy is slower. If the
settled error is fine but `success_at_3cm` is low, look at the resample period before touching the
reward.

### 5.7 Acceptance criteria — pre-register before looking at any number

Evaluated over 512 held-out targets, 3 seeds, at the **nominal** error model unless stated.

| # | metric | bar | if it fails |
|---|---|---|---|
| 1 | settled mean EE error (last 25% of each target interval) | **≤ 2.0 cm** | reward/timing, not action space |
| 2 | `success_at_3cm` | **≥ 0.85** | (v3: 0.829 at a comparable error model) |
| 3 | **`success_at_3cm` under `ScriptedSweepLeftArm` {0.15, 0.30, 0.50} and `RandomSearchLeftArm`, ÷ static-left value** | **≥ 0.95** | **this is the inverted P0.2 gate — failing it means the decoupling did not work and the whole modular premise needs re-examination** |
| 4 | RMS `\|a\|` per joint | **≤ 0.7** | raise `action_l2` |
| 5 | `\|a_{j6}\|` mean | **≤ 0.1** | the null DOF is drifting; raise `action_l2` |
| 6 | `max_abs_action` | **= 1.0 exactly** | the clip is not live — a correctness check, not a performance one |
| 7 | `frac_steps_outside_soft_envelope` | **≤ 0.01** | re-add `joint_pos_limits` at −2.0 |
| 8 | settled-phase p95 commanded joint rate | **≤ 0.15 rad/s** | raise `action_rate_l2` |
| 9 | `action_sign_reversal_rate` | **≤ 0.05** | limit-cycle proxy; the v3 hardware failure signature |
| 10 | min `inter_arm_min_distance` over all steps, all left sources | **≥ 0.05 m** | |
| 11 | noise-envelope sweep (bias ≤ 2 cm, σ ≤ 3 cm, burst dropout) | **reported, not gated** | this is the contract the perception student must later meet |
| 12 | EE travel while `staleness = 1.0` | **reported** | if large, add the v1.1 hold term (§5.3) |

Metrics 4–9 are already implemented in `training/mdp/dual_piper_v4a_metrics.py`. Reuse it; do not
rewrite it. Note metric 6 replaces v4a's `frac_steps_over_015_rad_s`, which becomes a tautology once
the plant is clamped — the informative version is metric 8, measured in the **settled** phase only.

**Early-abort criterion, pre-registered.** v4a's failure was visible at iteration 25 and ran 1500.
Abort and diagnose if, at iteration 100: mean episode reward has not exceeded 0 **or** mean EE error
has not fallen below 20 cm.

---

## 6. C — Search student (`v5-S`)

The searcher is the harder of the two and the one where a wrong first choice costs a training run.
Everything here is a PROPOSAL; §2.4 and §2.5 are the measurements it rests on.

### 6.1 Observation — 30-D

| # | dims | term | why |
|---|---|---|---|
| 1 | 6 | `left_q_norm` | same coordinates as the action |
| 2 | 6 | `left_qdot_norm` | first ablation candidate |
| 3 | 5 | `left_last_action` | command state; 5-D because j6 is not actuated (§6.2) |
| 4 | 3 | `point_cam` (zeroed when no detection) | **camera-frame**, not world |
| 5 | 1 | `confidence` | |
| 6 | 1 | `staleness` | |
| 7 | 1 | `acquired_this_episode` | disambiguates HOLD from PRIOR — the three-regime structure of `estimator.py` collapses into an ambiguous signal without it |
| 8 | 3 | **`last_point_cam_in_current_optical_frame`** | the last valid detection, re-expressed in the *current* camera frame via FK. **This is what buys track-after-loss without any recurrence or history.** Available at deployment (stored point + FK). |
| 9 | 3 | `prior_bearing_cam` — unit vector from the camera to the centre of the search volume | replaces v3's fabricated box-centre *estimate* with an honest *input*. The policy gets a home direction without having to learn FK. |
| 10 | 1 | `inter_arm_min_distance` | **the one deliberate cross-arm coupling.** §2.4 shows the left arm has 0.1–0.5 m/rad of camera translation — it sweeps through the shared workspace. A policy that cannot observe the right arm can only learn a marginal-safe behaviour and will otherwise ride the QP. Available at deployment (FK both arms). |

**Rejected:** `left_camera_frame_pose` (7 dims, pure function of term 1); target history beyond term
8; recurrence/temporal memory for v1 — ViA achieves search, tracking and focusing at `obs_horizon:1`
(`via_diffusion_policy/config/*.yaml`), so history is an ablation that has to earn its place, not a
premise.

**Answers to your §11 questions:** (1) minimal set is the 30-D above; (2) **`point_cam`, camera-frame
— do not transform to world.** A camera-frame searcher is structurally immune to the hand-eye
calibration error and the open 5.8% `fx` defect, because it never composes `T_base_cam`. That is a
significant robustness win and it is free. (3) Yes, confidence explicit. (4) Yes, staleness
explicit, and `acquired` alongside it. (5) **No camera pose** — redundant given term 1. (6) Target
history only as term 8. (7) **No temporal memory for v1.**

### 6.2 Action — 5-D, same parameterisation as the reacher

```
a ∈ ℝ⁵ over {left_joint1 … left_joint5},  clipped to [−1, +1]
q_des = c + s ⊙ a          (same soft-envelope map)
left_joint6 held at its default
```

**`left_joint6` is excluded on measured grounds: 0.02 °/rad of bearing authority (§2.4).** It is
pure image roll. Excluding it removes a DOF from the exploration problem and removes a redundancy
no bearing reward can price. Two consequences to record: the perception student's training data must
be collected with j6 at default so the image-roll distribution matches; and if j6 is ever freed,
perception must be re-validated.

**Why not the alternatives.** Joint delta at v4a's scale: rejected — that is precisely the
configuration that produced the exploration wall, and §6.4 shows the wall is worse here than
anywhere. Cartesian camera-pose action (ViA's, and `oscbf/dual_arm/visual_track_task.py` already has
the Jacobian machinery): genuinely attractive because "look there" becomes one action instead of a
five-joint coordination problem — **record it as the designated fallback if §6.5's exploration
health check fails**, not as v1.

### 6.3 Reward — dense everywhere, privileged, and not a function of the perception net

The single most important change: **the existing pointing reward has exactly zero gradient outside
the cone** (`dual_piper_teacher_obs.py:397`, `(cos_angle − cos_half_fov).clamp(min=0.0)`). Any
rate-limited search policy dies on that.

| kind | term | shape | weight (hypothesis) |
|---|---|---|---|
| **dense shaping** | `bearing_align` | `½(1 + cos θ)`, θ = angle between optical +Z and the true target direction. **Non-zero gradient at every θ except exactly π.** | **+1.0** |
| **dense shaping** | `frustum_cone` | the existing cone shape, but keyed on the **P0.6 frustum**, not the 55° cone | **+1.0** |
| **terminal acquisition** | `acquisition_bonus` | one-shot, on the first *sustained* acquisition (confidence > τ for N consecutive steps) | **+10.0** |
| **penalty** | `time_to_acquisition` | −1 per step until first acquisition | **−0.01** |
| **penalty** | `inter_arm_collision_penalty` | v3's shape, threshold 0.05, sharpness 50 | **−10.0** |
| **regularisation** | `action_l2` | as §5.3 | **−0.01** |
| **regularisation** | `action_rate_l2` | smoothness | **−0.01** |

**All shaping terms are privileged** — computed from the true target and the true frustum, never
from `confidence`. This is a deliberate departure from `STRATEGY_V2 §9.3`, which lists "confidence
improvement" as a reward term. **Do not reward the perception network's own output.** A policy
rewarded for raising a learned model's confidence learns to find the viewpoints where that model is
falsely confident — it optimises the sensor's failure modes, and the failure is invisible in the
search metrics because the search reward went up. Confidence belongs in the observation, where the
policy may use it; the reward must be anchored to geometry.

**Deliberately omitted:** a separate "motion economy" term (subsumed by `action_l2` +
`action_rate_l2`); a view-maintenance term (`bearing_align` is already always active).

### 6.4 The exploration budget — the number that decides whether this trains

At 0.15 rad/s and 30 Hz, undirected exploration over an *n*-step episode is `√n · 0.005` rad:

| episode | steps | undirected joint travel | bearing swing (j2/j3/j5 at 57.3 °/rad) |
|---|---|---|---|
| 20 s | 600 | 0.12 rad | ~7° |
| 40 s | 1200 | 0.17 rad | ~10° |

Against a required bearing correction of up to ~100°. **Undirected exploration cannot solve this at
any episode length.** The dense `bearing_align` term is therefore not a refinement — it is the only
thing that makes the problem learnable, because it converts search from exploration into descent.

Three further measures, in the order to try them:

1. **Episode length 40 s** and a **curriculum on initial bearing error**: stage 1 ≤ 20° (inside the
   cone — verifies the reward wiring), stage 2 ≤ 60°, stage 3 ≤ 120°, stage 4 anywhere in the
   envelope. Advance on acquisition rate, not on iteration count.
2. **Raise the left-arm velocity clamp.** 0.15 rad/s is a CLI default (`--qdot-max`), not a hardware
   limit — the actuator config allows 1.5 rad/s and the URDF 5.0. At 0.15 rad/s a 90° bearing
   correction costs 7–15 s. **Proposal: 0.4 rad/s for the left arm only**, which is still 3.75×
   below the actuator limit, and re-run P0.4's random-policy safety check through the real
   `DualPiperFullConfig` before adopting it. This is a decision for you (§10, Q2); it roughly
   triples the searcher's time budget and shortens acquisition proportionally.
3. **Temporally correlated exploration noise** (OU rather than i.i.d. Gaussian). Under a
   rate-limited plant, i.i.d. noise mostly cancels; correlated noise multiplies effective
   exploration by ~√(correlation length). This is a non-default change to `rsl_rl` and is the last
   resort, not the first.

### 6.5 Training environment, critic, and acceptance

**Environment.** `DualPiperVisionEnvCfg`-derived only when pixels are in the loop; for `v5-S` v1 the
perception model is the **parametric contract**, so no rendering is needed and the env can run at
4096 envs like the reacher. Right arm: held at a **per-episode randomised posture drawn from the IK
solution set of the target box** (generated offline — the §12 script already produces it) plus noise.
That gives the collision surface the same coverage the reacher will produce, without a training-time
dependency on the reacher.

**Target distribution.** Deliberately **wider than v3's 0.15 × 0.25 × 0.20 m command box** — the
whole point of learned search is to work outside the box that v3's hardcoded prior covers. Sample
over a volume that requires bearing corrections up to the curriculum stage.

**Critic input.** `policy` (30-D) + privileged: true target position (3), true bearing `cos θ` (1),
true frustum-visibility flag (1), right-arm `q_norm` (6) ⇒ 41-D.

**Privileged in training / allowed at deployment.** Privileged: true target, true bearing, true
visibility, true occlusion, right-arm joint state (critic only). Deployment: terms 1–10 of §6.1
only — every one of them computable from encoders, FK, and the perception module's output.

**Acceptance criteria — pre-register.**

| # | metric | bar |
|---|---|---|
| 1 | acquisition rate within episode, per curriculum stage | **≥ 0.95** |
| 2 | median time-to-first-sustained-acquisition, stage 3 | **≤ 10 s** |
| 3 | false-acquisition rate (against the privileged frustum) | **≈ 0** |
| 4 | camera travel to acquisition (Σ\|Δq\|, rad) | reported |
| 5 | min `inter_arm_min_distance` | **≥ 0.05 m** |
| 6 | RMS `\|a\|` | **≤ 0.7** |
| 7 | settled-phase p95 commanded joint rate | **≤ 0.15 rad/s** (or the adopted left-arm clamp) |
| 8 | held-out target placements never trained on | acquisition rate within 0.10 of trained placements |
| 9 | **beats A′** — v3's native pointing on the same target distribution | **required**; on targets outside v3's command box this should be decisive |

**Early-abort, pre-registered — this is the v4a lesson made procedural.** Abort at iteration 100 if
`Episode_Reward/bearing_align` has not risen above 1.3× its iteration-0 value, or if
`stale_fraction` is still above 0.6. v4a showed both signals flat by iteration 25 and ran 1475 more.

---

## 7. D — Integration contract

### 7.1 What passes between modules

```
PERCEPTION  →  SEARCH
    point_cam (3)      optical frame, metres, float32
    confidence (1)     [0,1]
    valid (1)          bool — a detection happened this step
  Search derives locally: staleness, acquired, and
  last_point_cam_in_current_optical_frame (via FK over left joints).
  NO world transform is involved anywhere on this path.

PERCEPTION  →  ADAPTER  →  REACHING
    point_cam (3) + confidence (1) + valid (1)
      → T_base_optical = FK(left_q) @ T_link6_cam        [MEASURED calibration, runtime only]
      → point in left_base_link
      → + inter-base offset                              [dual_piper.urdf:10-14]
      → target_pos_rightbase (3)                         → reacher obs term 4
      → ee_to_target = target − right_link6 ORIGIN (3)    → reacher obs term 5
      → staleness (1), confidence (1)                    → reacher obs terms 6, 7

SEARCH    →  ENVIRONMENT      a_left  ∈ [−1,+1]^5 → q_des_left  = c ⊙ s map
REACHING  →  ENVIRONMENT      a_right ∈ [−1,+1]^6 → q_des_right = c ⊙ s map
BOTH      →  q_des(12) → qdot_des = K_BRIDGE·(q_des − q) → ONE 12-DOF OSCBF QP → apply_control
```

### 7.2 What deliberately does **not** pass

- No left-arm state of any kind reaches the reacher. This is the decoupling, enforced by an
  import-graph/observation-group test in the same style as the existing `training/` scan.
- No right-arm state reaches the searcher **except `inter_arm_min_distance`** (§6.1 term 10), which
  is the one justified exception and must be ablated in evaluation to confirm it earns its place.
- Neither policy sees the other's actions.

### 7.3 Contract invariants that need tests before anything trains

1. **The adapter is the only place frame composition happens**, and its round trip is asserted
   against the sim's own `estimated_target_position` computation — not against a hand-copied
   literal. This is what would have caught the §7.7 prior-frame defect
   (`DEFAULT_PRIOR_POINT_BASE = (0.325, −0.175, 0.35)` documented as a `left_base_link` quantity but
   numerically a root-frame one; two existing tests currently lock in the 0.15 m discrepancy).
2. **`ee_to_target` uses the `right_link6` origin, never `ee_position()`** (which adds a 20 cm
   gripper-TCP offset). Assert it.
3. **`c` and `s` are read from `soft_joint_pos_limits` in sim and from one shared constant module at
   deploy**, with a test asserting they agree to 1e-9. This is the successor to the
   `Q_DEFAULT`/`ACTION_SCALE` contract constants in `dual_policy_deploy.py:115-126`.
4. **Two masters, still two transforms** (`STRATEGY_V2 §16.1`): nominal `T_link6_optical` for
   sim geometry and the policy observation; measured `T_link6_cam` for the runtime estimator only.
   The frustum labeller is the third master and gets the same treatment.
5. **`τ_detect` and `N` (sustained-acquisition length) are tuned on the searcher's false-acquisition
   metric**, not guessed, and they are the *only* place confidence is thresholded.

---

## 8. E — Training order

| stage | what is trained | what is frozen | gate before the next stage | needs GPU? |
|---|---|---|---|---|
| **0** | nothing | — | contracts + adapter + the five §7.3 tests green; the soft-envelope action term written and unit-tested against `soft_joint_pos_limits`; the densified `bearing_align` reward written | no |
| **1** | **`v5-R` reacher** | left arm = scripted sources; perception = parametric contract | §5.7 metrics 1–10, **especially metric 3 (inverted P0.2)** | yes, ~30 min |
| **2** | **P1 perception student** | camera transform, frustum labeller, resolution | `STRATEGY_V2 §8.4`. Runs **in parallel with stage 1** — different bottleneck (rendering vs physics) | yes, gated on P0.5 re-run + P0.6 |
| **3** | **`v5-S` searcher** | reacher (not in the loop; right arm scripted); perception = parametric contract | §6.5 metrics 1–9 | yes |
| **4** | nothing — **contract validation** | all three | measured perception error distribution lies inside the envelope stages 1 and 3 trained against. If not: widen the contract, retrain stage 1/3 (~30 min each) | yes, short |
| **5** | nothing — **integration (P4/P6)** | all three | end-to-end reach success ≥ A′ when visible, **>** A′ when the target starts outside v3's command box | yes |

**Why the reacher first.** It has two in-repo existence proofs, no exploration risk, the shortest
path to a pre-registered pass/fail, and it is the module whose success or failure decides whether
the modular premise holds at all (metric 3). If it fails, everything downstream changes and we have
spent half an hour.

**Why perception is not a prerequisite for either policy.** Because of D5. This is the substantive
scheduling change the modular architecture buys: `STRATEGY_V2 §4.5` says "perception is trained
before search, and the ordering is not negotiable" — that was true when search's reward was a
function of the perception module's output. Under §6.3 it is not; the search reward is privileged
geometry. The ordering becomes negotiable, and stage 4 is where the two meet.

**Preserved from v3, explicitly:** the A′ baseline; the 51-D interface definition; the P0.2 harness
and its validated intervention seam (reused wholesale in stage 1 as the left-arm driver);
`teacher_compat/{contract,left_arm_sources,dropout,left_state_stats}.py`; every result in
`p02_results/`; `training/mdp/dual_piper_v4a_metrics.py`; v4a's `joint_pos_limits` /
`joint_vel_limits` terms (kept in reserve, never implicated in v4a's failure).

---

## 9. F — Minimal first implementation

**One configuration each. Build these.**

### 9.1 `v5-R` — right-arm reacher

```
observation   26-D, one "policy" group:
                right_q_norm(6) | right_qdot_norm(6) | right_last_action(6)
              | target_pos_rightbase(3) | ee_to_target(3) | staleness(1) | confidence(1)
              Unoise(±0.01) on the first two terms only. enable_corruption = True.
critic        + "critic" group: true_target(3) | true_ee_to_target(3)
                | inter_arm_min_distance(1) | left_q_norm(6)   → 39-D
action        6-D, q_des = c + s ⊙ clip(a,−1,1), c/s from soft_joint_pos_limits
              clip in the action term AND agent_cfg.clip_actions = 1.0
plant         right-arm velocity_limit_sim: 1.5 → 0.15 rad/s
reward        tracking tanh std 0.30 / 0.10 / 0.02   @ +2.0 / +3.0 / +4.0   [privileged]
              inter_arm_collision_penalty(0.05, 50)  @ −10.0                [privileged]
              action_l2                              @ −0.01                [hypothesis]
              action_rate_l2                         @ −0.01                [hypothesis]
loss          PPO, MLP [256,128] ELU, init_noise_std 1.0, entropy 0.005,
              lr 5e-4 adaptive KL(0.01), clip 0.2, 24 steps/env, 5 epochs,
              4 minibatches, γ 0.99, λ 0.95, empirical_normalization = False
env           4096 envs, 30 Hz, episode 36 s, target resample 12 s,
              left arm = ScriptedSweep / RandomSearch (randomised per episode),
              estimate = parametric contract, force_visible + independent burst dropout
budget        1500 iterations ≈ 25 min
accept        §5.7, metric 3 is the one that matters
```

### 9.2 `v5-S` — left-arm searcher

```
observation   30-D, one "policy" group:
                left_q_norm(6) | left_qdot_norm(6) | left_last_action(5)
              | point_cam(3) | confidence(1) | staleness(1) | acquired(1)
              | last_point_cam_in_current_frame(3) | prior_bearing_cam(3)
              | inter_arm_min_distance(1)
critic        + true_target(3) | true_cos_theta(1) | true_visible(1) | right_q_norm(6) → 41-D
action        5-D over left_joint1..5, same c/s map, j6 held at default
plant         left-arm velocity_limit_sim: 1.5 → 0.15 rad/s  (or 0.4, pending §10 Q2)
reward        bearing_align  = ½(1+cos θ)          @ +1.0    [privileged, DENSE EVERYWHERE]
              frustum_cone                          @ +1.0    [privileged, P0.6 frustum]
              acquisition_bonus (sustained, N steps)@ +10.0
              time_to_acquisition                   @ −0.01/step until first acquisition
              inter_arm_collision_penalty           @ −10.0   [privileged]
              action_l2 / action_rate_l2            @ −0.01 / −0.01
loss          PPO, identical optimiser to v5-R
env           4096 envs (no rendering), 30 Hz, episode 40 s,
              right arm at per-episode randomised IK-set posture,
              curriculum on initial bearing error 20° → 60° → 120° → full envelope,
              target volume WIDER than v3's command box
budget        1500 iterations, early-abort at 100
accept        §6.5, metric 9 (beats A′) is the research claim
```

### 9.3 Why these choices, in one paragraph each

**Observation.** Both sets are the smallest that keep the MDP Markov under a rate-limited plant and
that are computable at deployment from encoders, FK and the perception module. Every term that was
dropped was dropped against evidence — `inter_arm_min_distance` from the reacher on the P0.2
decomposition (0.9% of the gap), `left_camera_frame_pose` from the searcher on redundancy with FK,
history from both on the ViA `obs_horizon: 1` counter-example. The one term added beyond precedent
(`last_point_cam_in_current_optical_frame`) buys track-after-loss for 3 dims and no recurrence.

**Action.** D1 is the only parameterisation measured to (a) cover the target set, (b) stay inside
the deployment envelope by construction, and (c) preserve the instantaneous exploration that is the
one thing v3's action space got right. It is also the only one in which `Q_DEFAULT` is not special —
which matters, because §2.3 shows `Q_DEFAULT` is the wrong centre for this task.

**Reward.** The reach funnel is inherited unchanged because it is validated twice. Everything else
is either safety (privileged, weight −10) or regularisation (two terms, both starting hypotheses,
both with a pre-registered metric that tunes them). The search reward's one non-negotiable property
is a non-zero gradient everywhere, because §6.4 shows undirected exploration cannot cross the gap at
any episode length.

**Loss / training method.** PPO from scratch for both. Distillation is rejected on three independent
grounds: the target behaviour is cheap to re-derive (550–1500 iterations), the only demonstrator's
actions are not representable in the new action space, and cloning would re-import the exact
distribution the redesign exists to escape.

**Normalisation.** One affine map, shared by the action space and the joint observations, derived
from `soft_joint_pos_limits`, mirrored deploy-side from a single constant source with an equality
test. Velocities normalised by the deployment clamp. No empirical normalisation, so sim and deploy
cannot drift.

**Acceptance metrics.** Each has a number, a pre-registration, and a named consequence for failing.
The two that carry the research claim are `v5-R` metric 3 (the inverted P0.2 gate) and `v5-S`
metric 9 (beats A′).

---

## 10. Where this disagrees with the existing documents

Stated explicitly so the disagreements are decided rather than absorbed.

| # | existing position | this document | basis |
|---|---|---|---|
| 1 | 2026-08-20 §10.4: "Keep v3's absolute `JointPositionAction` semantics" + `action_l2` at −0.01 | Keep the *semantics*, **replace the scale and the anchor**. v3's scale covers 0.0% of its own target box; the anchor is off-centre | §2.2, §2.3 |
| 2 | 2026-08-20 §10.4: "*measure* clamp-legality, do not *train inside* a clamp" | Correct about the **action space**, wrong about the **plant**. Train inside the clamp on the plant side (`velocity_limit_sim = 0.15`) — otherwise the sim arm is 10× faster than the deployed one and the closed-loop timing the policy learns is wrong | §2.5, §2.6 |
| 3 | v4a's failure is attributed to the delta action space | The wall is the **0.15 rad/s clamp**, which the delta space merely expressed. Any rate limiter gives ~0.15 rad of undirected exploration per episode. The consequence is asymmetric: harmless for a dense reach reward, fatal for a sparse pointing reward | §6.4 |
| 4 | `STRATEGY_V2 §9.3`: reward "confidence improvement" | **Do not reward the perception network's own output.** All search shaping is privileged geometry. Confidence stays an observation | §6.3 |
| 5 | `STRATEGY_V2 §4.5`: "perception is trained before search, and the ordering is not negotiable" | Negotiable under D5 — the search reward is privileged geometry, not a function of the perception module, so perception and search train in parallel and meet at stage 4 | §8 |
| 6 | 2026-08-20 §9: the 25-D BC probe is "the gate" | Not required for the build; recommended for the write-up. `v5-R` acceptance metric 3 measures the same claim on the policy we will actually ship | §5.4 |
| 7 | `STRATEGY_V2 §9.2`: search action = 6-D joint delta at v4a's scale | 5-D absolute in the soft envelope. j6 has 0.02 °/rad of bearing authority and does not belong in the action space at all | §2.4, §6.2 |
| 8 | "teacher/student" throughout | The term is correct for perception only. Reaching and search have no teacher | §3 |

---

## 11. Open questions — yours to decide

1. **Does this replace the frozen-teacher programme or sit beside it?** This document assumes
   replace. `TEACHER_STUDENT_STRATEGY_V2.md` §6 still reads "there is currently no recommended
   architecture" and has not been edited. Someone has to write the amendment.
2. **Left-arm velocity clamp: keep 0.15 rad/s, or raise it to ~0.4 for the camera arm only?**
   0.15 costs 7–15 s per 90° bearing correction (§2.4) and is a CLI default, not a hardware limit.
   Raising it needs P0.4's random-policy safety run through `DualPiperFullConfig` first. This
   materially changes the searcher's episode budget, so decide it before stage 3.
3. **Does the reacher get the v1.1 "hold while unconfident" term?** §5.3 defers it behind acceptance
   metric 12. If deployment safety requires an explicit wait behaviour from day one, say so and it
   moves into v1.
4. **Frame convention for the reacher's target: right-arm base frame (recommended) or articulation
   root frame (status quo)?** The recommendation costs one adapter function and one round-trip test,
   and it is what makes the §7.3 invariants checkable. The status quo is what
   `dual_policy_deploy.py` already does.
5. **Is the asymmetric actor-critic supported by the installed `rsl_rl` 3.0.1?** If not, the fallback
   is a symmetric critic, which costs variance rather than correctness. Ten-minute check, worth doing
   in stage 0.
6. **Still open and untouched by this document:** P0.5 re-run (the settling blocker,
   `p05_results/BLOCKER_arm_settling_2026-08-20.md`), P0.6 frustum labeller, the prior-frame
   discrepancy in `estimator.py:92` and the two tests that lock it in, the camera-intrinsics `fx`
   defect, `τ_detect`, and the foliage-target distribution outside v3's command box.

---

## 12. Reproducing the new numbers

Read-only, CPU, seconds to minutes. From `/mnt/data/isaac_so_arm101`, always with `env -u PYTHONPATH`
(ROS's `PYTHONPATH` breaks the venv). Both scripts import the repo's existing, FK-validated IK
helper without modifying it.

**§2.1–2.3 — action-box sizing.** Sample the target box, solve position-only IK seeded at
`Q_DEFAULT_RIGHT`, and report per-joint travel, envelope containment, and coverage at candidate
uniform scales:

```python
import sys, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location(
    "pf", "/mnt/data/isaac_so_arm101/scripts/analysis/v4a_preflight_0a.py")
pf = importlib.util.module_from_spec(spec); sys.modules["pf"] = pf; spec.loader.exec_module(pf)
rng = np.random.default_rng(0)
chain = pf.load_chain(pf.URDF, "right_link6")
mov = [j for j in chain if not j.fixed]
lo = np.array([j.lower for j in mov]); up = np.array([j.upper for j in mov])
qdef = pf.Q_DEFAULT["right"]; B = pf.TARGET_BOX
Q = []
for _ in range(2048):
    t = np.array([rng.uniform(*B["x"]), rng.uniform(*B["y"]), rng.uniform(*B["z"])])
    t = t - np.array([0.0, -0.15, 0.0])            # root frame -> right-arm base frame
    q, r, ok = pf.ik_position(chain, t, qdef.copy(), (lo, up))
    if ok: Q.append(q)
Q = np.array(Q); d = np.abs(Q - qdef)
mid = 0.5*(lo+up); half = 0.45*(up-lo); elo, ehi = mid-half, mid+half   # 0.9 envelope
print("inside 0.9 envelope:", ((Q >= elo) & (Q <= ehi)).all(1).mean())
print("per-joint need  median", np.median(d, 0), "max", d.max(0))
c = 0.5*(elo+ehi); s = 0.5*(ehi-elo)
print("c =", c, "\ns =", s, "\nmax |a| needed =", np.abs((Q-c)/s).max(0))
for k in (0.25, 0.5, 1.0):
    print(f"uniform scale {k}: coverage {(d <= k).all(1).mean():.3f}")
```

**§2.4 — camera bearing authority.** Same chain loader, tip `left_link6`, composed with
`ZED_OPTICAL_OFFSET_POS/QUAT` from `dual_piper_teacher_env_cfg.py:64-65`; finite-difference the
optical `+Z` axis against each left joint at `Q_DEFAULT_LEFT`:

```python
import sys, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location(
    "pf", "/mnt/data/isaac_so_arm101/scripts/analysis/v4a_preflight_0a.py")
pf = importlib.util.module_from_spec(spec); sys.modules["pf"] = pf; spec.loader.exec_module(pf)

# dual_piper_teacher_env_cfg.py:64-65
ZED_P = np.array([-0.08374, 0.00111, 0.035])
ZED_Q = np.array([0.92388, 0.0, 0.0, -0.38268])          # wxyz

def quat_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])

chain = pf.load_chain(pf.URDF, "left_link6")
mov = [j for j in chain if not j.fixed]
q0 = pf.Q_DEFAULT["left"]
R_off = quat_R(ZED_Q)

def optical(q):
    T = pf.fk(chain, q)
    R = T[:3, :3] @ R_off
    return T[:3, 3] + T[:3, :3] @ ZED_P, R[:, 2]         # position, optical +Z forward

p0, f0 = optical(q0)
eps = 1e-4
for i, j in enumerate(mov):                              # bearing authority
    qp = q0.copy(); qp[i] += eps
    p1, f1 = optical(qp)
    ang = np.degrees(np.arccos(np.clip(f0 @ f1, -1, 1))) / eps
    print(f"{j.name:14s} {ang:8.2f} deg/rad   cam translation "
          f"{np.linalg.norm(p1 - p0) / eps:6.3f} m/rad")

lo = np.array([j.lower for j in mov]); up = np.array([j.upper for j in mov])
mid = 0.5 * (lo + up); half = 0.45 * (up - lo)           # 0.9 envelope
for i, j in enumerate(mov):                              # swing available, and its cost in time
    for v in (mid[i] - half[i], mid[i] + half[i]):
        qq = q0.copy(); qq[i] = v
        _, f = optical(qq)
        print(f"{j.name:14s} swing {np.degrees(np.arccos(np.clip(f0 @ f, -1, 1))):6.1f} deg "
              f"travel {abs(v - q0[i]):5.2f} rad -> {abs(v - q0[i]) / 0.15:5.1f} s at 0.15 rad/s")
```

**§2.5 — `piper_reach` action-rate magnitude.** `Episode_Reward/<t> = |w| · mean(term_value)`; the
`dt` and `n_steps` factors cancel against IsaacLab's `/max_episode_length_s` normalisation:

```bash
env -u PYTHONPATH .venv/bin/python -c "
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob
e = EventAccumulator(glob.glob('logs/rsl_rl/piper_reach/2026-06-25_13-03-02/events*')[0]); e.Reload()
r = abs(e.Scalars('Episode_Reward/action_rate')[-1].value) / 0.005
print('RMS delta-a per joint =', round((r/6)**0.5, 4))"
```

**§2.6 — deployment plant constants.** `oscbf/dual_arm/dual_policy_deploy.py:123-125` (`K_BRIDGE`,
`POLICY_DT`, `CONTROL_DT`), `:374` (`--qdot-max` default 0.15), `:447` (`joint_limit_factor=0.9`);
`oscbf/dual_arm/dual_config.py:74-77` (the QP box). Actuator limits:
`src/isaac_so_arm101/robots/dual_piper/dual_piper.py:54-97`.

---

## 13. Repository state

**No code, config, asset or tracked file was created, modified or deleted in either repository, and
nothing was trained.** Git HEAD is `c2f3e1e5e`; the 44 pre-existing dirty paths are unchanged. The
one gitignored `.pyc` that the §2 analysis runs produced was removed afterwards.

**This document is the single file added** — untracked, in `isaac_so_arm101/`, alongside
`TEACHER_STUDENT_STRATEGY_V2.md` and the `HANDOFF_*.md` series it references. Both analysis scripts
behind §2 are reproduced in full in §12, so the document is self-contained; lift them into
`scripts/analysis/` only if you want them as permanent artefacts.
