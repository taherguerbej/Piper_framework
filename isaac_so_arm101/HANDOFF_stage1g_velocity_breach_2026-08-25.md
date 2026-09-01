# STAGE 1g — plant velocity-limit breach: **(b) solver/constraint interaction. NO FIX APPLIED.**

Diagnosis only. Per the brief's item 4, the cause is understood but the fix is **not** a
free config value, so nothing was changed. Reproduction:
`scripts/analysis/v5r_velocity_breach_repro.py`.

## 1. The reproduction case

64 envs, Stage 1e checkpoint, 1080 steps, seed 12345.

```
max measured |qdot| = 0.4492 rad/s = 3.0x the 0.15 clamp
  at step 258, env 22, joint right_joint4
breach rate 1.31% of (step, env, joint) samples
6.87% of steps have SOME right joint over the clamp
```

The trace around it (q_cmd is the bridge's position target, qdot_cmd its velocity command):

| step | q | qdot | q_cmd | qdot_cmd | torque | outside envelope |
|---|---|---|---|---|---|---|
| 256 | −0.1868 | −0.1834 | −0.2716 | −0.1500 | −1.87 | no |
| 257 | −0.1985 | −0.3544 | −0.2766 | −0.1500 | −1.86 | no |
| **258** | −0.2121 | **−0.4492** | −0.2804 | **−0.0975** | +4.23 | **no** |
| 259 | −0.2249 | −0.4194 | −0.2755 | +0.1500 | +5.79 | no |

## 2. Classification: **(b), not (a)** — three independent checks

* **`velocity_limit_sim` DOES reach PhysX.** Queried at runtime via
  `root_physx_view.get_dof_max_velocities()`: **0.1500 rad/s on all six right joints.**
  Not a wiring bug.
* **The command was legal.** `qdot_cmd = 0.0975` at the breach step, inside ±0.15.
* **The joint was nowhere near a limit.** q = −0.212 against soft limits ±1.5705, and
  across ALL breaches, **the fraction occurring outside the soft envelope is 0.0000.**

So the plant was given a legal command, the DOF limit was set, and PhysX produced a
velocity 3x larger anyway.

**This REFUTES the documented left-arm precedent as an explanation.** That comment
attributes the behaviour to a low `velocity_limit_sim` preventing the corrective velocity
a *joint-limit violation* needs. Zero percent of these breaches involve a joint-limit
violation. The precedent describes a different failure.

## 3. What it is not, and what it is

**NOT solver iterations — hypothesis tested and refuted.** The config has
`solver_velocity_iteration_count = 0`, and since `maxJointVelocity` is a velocity-level
constraint I expected raising it to help. It makes things **worse**:

| `solver_velocity_iteration_count` | breach rate | steps affected | max \|qdot\| |
|---|---|---|---|
| **0** (current) | 1.31% | 6.87% | 0.449 |
| 1 | 2.49% | 11.66% | 0.562 |
| 4 | 2.00% | 9.55% | 0.313 |

**NOT primarily contact, though contact is real in the tail.** Inter-arm distance at
breach vs non-breach steps: median 0.279 vs 0.311 m, and the fraction below 0.08 m is
**3.31% vs 0.12% — a 28x enrichment**. So collisions do produce breaches, but >90% of
breaches happen with the arms well separated. Contact explains the extreme tail
(the 6.89 rad/s and −2.57 rad figures from Stage 1f), not the bulk.

**IT IS THE EMULATOR'S LEAD DRIVING THE PD PAST THE CLAMP.** D2 commands a POSITION
target that leads the measured position; an implicit PD chasing a constant lead settles at
`qdot = (k_p/k_d) * lead`, which has nothing to do with `maxJointVelocity`. At the
anti-windup cap (`effort_limit / stiffness`) every joint's terminal velocity exceeds the
clamp:

| joint | k_p | k_d | k_p/k_d | lead cap (rad) | qdot_term at cap | x clamp |
|---|---|---|---|---|---|---|
| right_joint1 | 200 | 100 | 2.00 | 0.1250 | 0.2500 | 1.7x |
| right_joint2 | 170 | 60 | 2.83 | 0.1471 | 0.4167 | 2.8x |
| right_joint3 | 120 | 70 | 1.71 | 0.2083 | 0.3571 | 2.4x |
| right_joint4 | 80 | 24 | 3.33 | 0.3125 | **1.0417** | 6.9x |
| right_joint5 | 50 | 20 | 2.50 | 0.5000 | **1.2500** | 8.3x |
| right_joint6 | 20 | 10 | 2.00 | 1.2500 | **2.5000** | 16.7x |

Measured at the 5 444 breach samples: **85.1%** have a predicted terminal velocity above
0.15, **81.7%** have observed <= predicted (the prediction is behaving as the upper bound
it should be), Pearson r = 0.37. Supported, and consistent with the per-joint arithmetic
above -- but r = 0.37 is moderate, so this accounts for the bulk rather than for every
sample, with contact covering part of the remainder.

**The plant's velocity legality never rested on the DOF limit.** It rests on the PD gains
and the anti-windup lead cap, and those permit 0.25-2.50 rad/s.

## 4. NO FIX APPLIED — and why that is the right call

The obvious fix is to bound the lead so `(k_p/k_d) * max_lead <= 0.15`, i.e. `max_lead <=
0.15 * k_d / k_p` = **[0.075, 0.053, 0.088, 0.045, 0.060, 0.075] rad** per joint. It is a
config value. **It is also a change to the D2 plant, which is frozen, validated
(`D2_ANTIWINDUP_2026-08-24.md`, "verified bit-identical"), and whose anti-windup cap was
chosen for a different purpose entirely** -- it is the lead at which the PD is already
torque-saturated, sized to bound integrator wind-up against a blocked joint.

Re-sizing it would (i) alter the plant every stage from 1 to 1f trained and was evaluated
against, destroying comparability, and (ii) trade one validated property for another
without re-running D2's step-response gate. The brief says stop at diagnosis if the fix
is non-trivial. **It is non-trivial. Stopped.**

Recommended for a future task, in order:
1. Re-run D2's step-response gate with the reduced `max_lead` and check the 10-90% rise
   time still matches `dual_policy_deploy.py --mode sim` within 15%.
2. If it does, adopt the per-joint cap above and re-baseline Stage 1e.
3. Separately, ask NVIDIA/PhysX why `maxJointVelocity` is set but not enforced for
   drive-actuated articulation DOFs here. That is the anomaly underneath all of this and
   it is not a Piper-specific question.

## 5. CBF-envelope pinning re-confirmed under the unchanged plant

Item 5 asked whether the 0.2% figure is itself an artifact of the plant issue. Two
independent seeds, plant unchanged:

| run | frac pinned | after 1 s | settled p95 \|qdot\| |
|---|---|---|---|
| seed 12345 | 0.0021 | 0.0022 | 0.1493 |
| seed 777 | **0.0015** | 0.0015 | 0.1493 |
| `traj_v3` (recorded) | 0.441 | — | — |
| `traj_v5` (recorded, hardware failure) | 0.777 | — | — |

**Stable.** The constrained reacher pins the CBF envelope on 0.15-0.21% of steps, ~400x
less than the trajectory that caused the v3 hardware failure. That conclusion does not
depend on the velocity breach: pinning is a POSITION measure and the breach is a VELOCITY
phenomenon that provably does not occur at the envelope (0.0000 of breaches).

## 6. ADOPTED: `|a_j5| <= 0.7` is now the standard reacher config

Not provisional. `DualPiperV5RStandardEnvCfg` and task id
**`Isaac-Dual-Piper-Reach-v5R-standard`** are registered and documented with the evidence
above. The historical stage-numbered ids still point at their historical configs, so every
prior stage remains reproducible; new work should use the standard id.

Suite green: **278 passed.**
