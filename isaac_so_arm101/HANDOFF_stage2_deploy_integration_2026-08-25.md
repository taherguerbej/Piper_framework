# STAGE 2 — v5-R wired into the real deployment pipeline + PyBullet rehearsal

No retraining, no checkpoint change, D1/D2/contract read-only.

Artifacts: `oscbf/dual_arm/v5r_deploy.py` (new), `oscbf/dual_arm/dual_policy_deploy.py`
(one flag + one swap + one bridge line), `oscbf/dual_arm/tests/
test_v5r_deploy_shares_action_space.py` (new, 8 tests).

Run exactly like every other deploy entry point:

```
python -m oscbf.dual_arm.dual_policy_deploy --policy-kind v5r \
    --policy .../exported/policy.pt --backend sim --mode live --q-init default \
    --target-pos 0.325 -0.175 0.35 --base-sep 0.30 --duration 12 --log run.npz
```

## 1. THE GAP — what v3's deploy assumes, quoted

| # | code | why v5-R does not fit |
|---|---|---|
| 1 | `:16-17` `a[0:6] left -> Q_DEFAULT_LEFT + 0.5*a`, `a[6:12] right -> Q_DEFAULT_RIGHT + 0.25*a` | v5-R emits **6** numbers, right arm only, and has no left-arm output at all |
| 2 | `:345-350` `to_q_des`: `q_des = Q_DEFAULT + ACTION_SCALE * a` | v5-R is D1: `q_des = c + s*clip(a,+-1)`, `c/s` from `soft_joint_pos_limits`, plus `\|a_j5\| <= 0.7` |
| 3 | `:311-322` obs = `[q_left-Q_DEFAULT_LEFT, qdot_left, last_action[:6], q_right-Q_DEFAULT_RIGHT, qdot_right, last_action[6:], target_world, est_ee_to_target, staleness, inter_dist, cam_pos, cam_quat]` = **51-D** | v5-R is **26-D** and rejects *every* left-arm term, `inter_arm_min_distance`, and the camera pose. `q` is normalised `(q-c)/s` not `q-Q_DEFAULT`; `qdot` is `/0.15`; the target is in **right_base**, not world; and there is a 7th term, `confidence`, which does not exist in v3 |
| 4 | `:117-121` `Q_DEFAULT_LEFT/RIGHT`, `ACTION_SCALE_LEFT/RIGHT` | the contract constants D1 replaces. §2.1: "This is the successor to `Q_DEFAULT`/`ACTION_SCALE`" |
| 5 | `:668` `qdot_des = K_BRIDGE * (q_des - q)` | **unclamped** -- see item 3 |

## 2. LEFT ARM — the swappable seam

`LeftArmDriver` is an ABC with one method, `step(q_left) -> q_des_left`.
`ScriptedLeftArmDriver` implements it by reusing `teacher_compat/left_arm_sources.py` --
the exact sources the reacher was trained and accepted against, so the rehearsal
exercises the disturbance metric 3 was measured under.

**This is a STAND-IN, not a design commitment.** `v5-S` replaces it by writing one
subclass and changing one line in `build_left_arm_driver`. Nothing else in the
integration knows what is behind `step()`. Selected at runtime with `--left-driver`
(`sweep_0.15|sweep_0.30|sweep_0.50|random_search|static`).

A static left arm is available but is the wrong default: the reacher was never
*evaluated* against one, so it would rehearse an untested condition.

## 3. SHARED ACTION SPACE — asserted structurally, not numerically

Deploy **imports** D1 and D2; it does not re-derive them:

```python
from isaac_so_arm101.bridge.action_space import normalised_to_q_des, q_to_normalised
from isaac_so_arm101.bridge.bridge_math   import bridge_position_target
```

Those are the identical function objects training calls. `bridge/` was built with no
`isaaclab` import precisely so this is possible from the deploy runtime, and that
property is now load-bearing rather than incidental.

`test_v5r_deploy_shares_action_space.py`, **8 tests, all passing**:

* **object identity** -- `v5r_deploy.normalised_to_q_des is action_space.normalised_to_q_des`, same for `bridge_position_target`
* **the other half** -- AST scan proving *training* still calls those same two entry points, so deploy cannot be faithful to a copy training has drifted off
* **no second implementation** -- AST scan for hand-written `c + s*a` / `(q-c)/s` in the deploy module
* **order** -- j5 is narrowed BEFORE the shared map, as `J5ClippedNormalisedJointPositionAction` does
* **§7.7 invariant 3** -- no *call* to `ee_position()` (the 20 cm gripper-TCP trap)
* **26-D and no left-arm term** leaked into the observation
* numerical agreement is included but marked explicitly as a **smoke test, not the guarantee** -- two implementations agreeing on the values you happened to test is the exact failure mode of the frame-offset and prior-point incidents

**A defect this test found in itself:** the first version scanned for the *substring*
`ee_position` and failed on the deploy module's own docstring, which names it to say it
must not be used. `test_stage0_contract.py` had already learned that lesson with
`tau_detect`; the fix is an AST call-scan, not a line scan.

## 4. THE ESTIMATE — the parametric contract, not a clean value

`ParametricTargetEstimator` supplies `estimated_target_position`, `staleness` and
`confidence` from the **same nominal model training used**: bias `U(+-0.01)` m/axis per
episode, sigma 0.01 m/axis per step, 1-step delay, and the **shared**
`teacher_compat.dropout.BurstDropout` chain (90 visible / 45 occluded steps).
`--target-pos` is the ground truth this corrupts, not what the policy sees.

**Residual duplication, stated:** the bias/noise/delay wrapper is ~10 lines re-stated in
numpy because the training version is an IsaacLab observation term and cannot be
imported without a live `SimulationApp`. The dropout chain itself IS shared. This is the
first place to look if deploy and training ever disagree on the estimate.

## 5. REHEARSAL — PyBullet, 3 targets, moving left arm, noisy estimate

| metric | PyBullet (deploy path) | Isaac Lab (same checkpoint) |
|---|---|---|
| settled EE error, mean | **2.646 cm** | 1.773 cm |
| settled EE error, p95 | 3.202 cm | — |
| success_at_3cm (settled) | **0.661** | 0.962 |
| CBF-envelope PINNED (<0.01 rad) | **0.0000** | 0.0015-0.0021 |
| measured \|qdot\| p95 | 0.1443 | 0.1493 |
| measured \|qdot\| **max** | **0.1470** | **6.89** |
| QP alters qdot by >10% of clamp | **0.4547 of ticks** | n/a (no QP in training) |

Filter decomposition after the item-3 bridge fix: saturation `|sat|` median **0.0000**
(the qdot_max box no longer binds -- the command is already legal), barrier work median
0.0263 / max 0.0649. `joint_limit`, `table`, `self_collision`, `base_keepout` and
`inter_arm` were the tightest group on **0.0%** of steps.

## 6. THE COMPARISON — two findings, one of them large

**(a) THE ISAAC-vs-PYBULLET GAP IS REAL BUT SMALLER THAN THE FIRST RUN SUGGESTED --
IT IS A CONVERGENCE-SPEED GAP, NOT A CAPABILITY GAP.**

A later 60 s single-target run (ample settle time) revises this materially:

| | 60 s/target | 12 s/target | Isaac (12 s) |
|---|---|---|---|
| settled EE error | 2.462 cm | 2.646 cm | 1.773 cm |
| success_at_3cm | **0.9627** | 0.661 | 0.962 |

Given enough time the deploy path reaches **0.963 vs Isaac's 0.962 -- indistinguishable**.
The 0.661 at 12 s/target is therefore mostly a TIMING artifact: Isaac's 12 s resample
period does not leave enough settle time on the deploy path, because the QP deflects the
command on ~50% of ticks and slows convergence. **Deploy converges slower, not worse.**

What survives is a **steady-state accuracy gap of ~0.7 cm** (2.46 vs 1.77 cm), which is
real and still unattributed. Stated this way because the first framing ("49% degradation,
31-point success drop") overstated it by conflating settle time with capability.

**I have NOT isolated its cause and am not claiming one.** Three candidates, in the
order I would test them:
1. **The QP.** §2.2 asserts "the residual sim-to-deploy gap is the QP only" and proposes
   measuring `frac_steps where the QP alters qdot by > 10%`. **That number is now
   measured for the first time: 0.4547.** The reacher was trained with no QP in the loop
   and at deployment its command is deflected on 45% of ticks, with barrier work ~7% of
   the command norm. This is the leading candidate.
2. **The plant.** PyBullet velocity control vs PhysX implicit PD.
3. **My integration.** The frame handling is tested, but see the base-separation note.

**(b) THE STAGE 1g VELOCITY BREACH DOES NOT EXIST IN PYBULLET.** Max measured `|qdot|`
is **0.1470** against the 0.15 clamp -- 0.0000 of ticks over it -- versus **6.89 rad/s**
in Isaac. This is a genuinely different engine, so its absence here is strong evidence
that the breach is a **PhysX implicit-actuator artifact, not a property of the control
law**, and it supports Stage 1g's conclusion that `maxJointVelocity` is set but not
enforced. It also means the deployed plant is *better behaved* than the training plant
on exactly the axis Stage 1g flagged as making sim margins optimistic.

## 7. TWO DEFECTS FOUND AND FIXED DURING INTEGRATION

**The deploy bridge was unclamped.** `:668` handed the QP a raw `K*(q_des-q)`, measured
at `|qdot_des|` **1.5-3.1 rad/s** against a 0.15 clamp, making `control_limit` the
tightest constraint on 100% of steps and burying the barrier work that is the QP's
actual safety job. Training's plant never saw an unclamped command. v5-R now goes
through the shared `bridge_position_target`; **v3's line is left byte-identical** and
`--policy-kind` still defaults to `v3`.

**A parallel loop is a bug factory -- confirmed the hard way.** My first attempt wrote
its own rehearsal loop and immediately reproduced a bug the real loop does not have: it
omitted `env.step()` (`dual_policy_deploy.py:666`), so PyBullet never advanced and the
arm never moved -- 39 cm error, 100% QP intervention, and a measured `|qdot|` max of
exactly 0.0000. That loop has been **deleted**; the integration now runs through
`dual_policy_deploy.py` itself, which is why `--backend sim|real`, the dry/hold/live
ladder, `RunLogger` and the abort gates all work for v5-R for free.

## 8. OPEN ITEM — a 2 cm frame discrepancy between the URDF and the deploy default

`dual_piper.urdf` places `right_base_link` at **(0, -0.15, 0)** from `base_link`
(separation **0.30 m**), and training's `target_pos_rightbase` is measured from that
link. `dual_policy_deploy.py`'s `--base-sep` defaults to **0.32 m** (the physical rig
figure recorded in project memory), giving `offset_right = (0, -0.16, 0)`.

That 1 cm per arm lands **directly in the policy's term 4**, which is a target position
in the right-base frame. I ran the rehearsal with `--base-sep 0.30` so the observation
matched training. **Which number is correct is a physical question I cannot settle from
here**, but the two must be reconciled before hardware: if the rig really is 0.32 m, then
either the URDF is wrong (and every Isaac number inherits the error) or the deployed
policy must be given a 1 cm-shifted target to see what it was trained on.

## 9. THE ADOPTED j5 CLIP IS LOAD-BEARING AT DEPLOYMENT, and now visible

Logged over the 60 s run, the RAW action the network emits for j5 is **mean -4.07,
min -5.77** -- far outside `[-1, +1]` -- and after D1's clip plus the adopted 0.7 bound
it sits **at the -0.7 bound on 100.00% of ticks**.

Two consequences worth recording:
* Stage 1e's finding ("the policy presses whatever fence it is given") reproduces on the
  deployment path, in a different engine, through a different code path.
* **D1's `clip_action` is doing real work at deployment, not acting as a formality.**
  An unclipped deploy path would command `q_des` far outside the envelope on every
  tick -- which is precisely the guarantee §2.1 says the clip buys, now with a measured
  magnitude behind it.

Suite green: isaac_so_arm101 **278 passed**, oscbf dual_arm **16 passed**.
