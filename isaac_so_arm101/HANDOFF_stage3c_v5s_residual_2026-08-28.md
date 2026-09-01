# STAGE 3c — the ~9 mrad residual is **PD SETTLING, not drift**. Not a defect.

2026-08-28. Diagnosis only, no fix applied, no training run.
Reproduction: `scripts/analysis/v5s_static_isolation.py`. Raw:
`p05_results/v5s/v5s_static_isolation.json`.

**Answer to the brief's item 1: YES, it reproduces in complete isolation — and the
isolation is what shows it is benign.** The residual survives with no left arm able to
touch the right one, no floor contact, no managers, no policy and no bridge. Under that
much removal what remains is the arm's own settling transient after the reset teleport,
and it decays to EXACTLY zero.

**Neither of the brief's two hypotheses is the answer.** It is not contact (item 3's
branch), and it is not the Stage 1g implicit-actuator mechanism (item 2's branch). It is
a third thing: Stage 3b measured too early.

## 1. What was run

A bare sim — ground, light, articulation, gravity. No command / reward / event /
observation / action managers, no policy, no D2 bridge on either arm. The right arm is
teleported to an anchor with `write_joint_state_to_sim` and
`set_joint_position_target(anchor)` is then re-asserted unchanged every step: exactly what
`ExogenousRightArmAction.set_motion(False)` produces, with nothing else that could move it.

A 2x2 on ONE physics timeline, 256 envs, 300 policy steps (10 s):

| | left arm PARKED (identical, static) | left arm at a random ANCHOR |
|---|---|---|
| self-collisions **ON** | cell A | cell C (= the v5-S condition) |
| self-collisions **OFF** | **cell B — decisive** | cell D |

The two collision settings are separate articulations 1.2 m apart in y, because
`enabled_self_collisions` is a spawn property and a second Isaac sim in one process is
unreliable. In cell B the arms **cannot** exert contact forces on each other at all.

Velocity is **finite-differenced from position**, not read from `data.joint_vel` — see §4.

## 2. The result: geometric decay to exactly zero, in every cell

Per-env max joint drift over four successive 2 s windows.

```
cell B  (self-collisions OFF, left PARKED)  -- nothing can touch the right arm
  window      median       p95       max   >10mrad   qdot_fd  qdot_read
  1-3s      8.98e-03  1.29e-02  1.03e-01     0.363  1.03e-01   7.66e-01
  3-5s      2.88e-04  4.44e-04  1.20e-01     0.004  9.37e-02   5.32e-01
  5-7s      7.63e-06  2.87e-05  4.95e-02     0.004  8.87e-02   4.18e-01
  7-9s      0.00e+00  1.29e-05  1.10e-02     0.004  8.01e-02   5.22e-01
```

Medians in the 1-3 s window, all four cells: **8.98e-03, 8.98e-03, 9.60e-03, 9.13e-03**.
Identical to two significant figures whether or not the arms can collide and whether the
left arm is parked or anchored. **The median residual is independent of the left arm and
of contact**, and Stage 3b's 9.19e-03 is reproduced exactly.

By 7-9 s the median is **0.00e+00** — machine zero, not "small".

## 3. The mechanism, quantitatively

An overdamped implicit PD settles on `tau = k_d / k_p`. For the right arm:

| joint | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| `tau = k_d/k_p` (s) | 0.500 | 0.353 | **0.583** | 0.300 | 0.400 | 0.500 |

`right_joint3` is the slowest at **0.583 s**, and it also carries the largest settled
gravity sag (median 0.0531 rad, vs 0.0297 on j2 and <= 0.005 on j1/j4/j5/j6). Two
independent predictions, both confirmed:

* **Decay ratio per 2 s window** = `e^(-2/0.583)` = **30.8x**.
  Measured: 8.98e-03 -> 2.88e-04 = **31.2x**; 2.88e-04 -> 7.63e-06 = 37.7x.
* **Median drift over [1 s, 3 s]** from an initial sag `A = 0.0531` on j3 is
  `A * (e^(-1/tau) - e^(-3/tau))` = **9.25e-03 rad**.
  Measured **8.98e-03 rad — a 3.0% error.**

**Stage 3b's window started at t = 1 s = 1.71 tau, so it necessarily contained ~17% of the
transient.** That is the whole of the residual. `eval_v5r.py`'s `after_1s` convention was
adopted for SPAWN CONTACT IMPULSES, which resolve in a few steps; it is too short for a PD
settling tail and Stage 3b inherited it without checking.

## 4. RETRACTION — Stage 3b's "peak 1.65 rad/s, 11x the deployment clamp"

**That figure is a readback artefact and does not stand.** `data.joint_vel` (`qdot_read`
above) reports **0.42-0.88 rad/s in the 7-9 s window where the finite-differenced position
drift is exactly 0.00e+00.** It is the trap `bridge_step_response.py:190` already
documents: PhysX reports a frozen non-zero DOF velocity on a drive-held joint whose
position is bit-identical step to step (0.0676 rad/s on `left_joint3` while `q` did not
move, same value from `root_physx_view` and at every `solver_velocity_iteration_count`).

Stage 3b's position measurements are unaffected — those were finite differences of `q`.

## 5. Stage 1g's mechanism does NOT apply, and the check that shows it

* **`velocity_limit_sim` reaches PhysX.** `get_dof_max_velocities()` at runtime:
  **1.5000 rad/s on all six right joints** (v5-S deliberately leaves the exogenous arm at
  1.5) and **0.1500 on all six left joints**. Config matches runtime; no wiring bug, the
  same discriminator Stage 1g used.
* **Stage 1g's `qdot_term = (k_p/k_d) * lead` needs a SUSTAINED lead from a MOVING
  target** — the D2 bridge continually re-leading the position command. Here the target is
  FROZEN, so the PD equilibrium is `qdot = 0`. That is precisely what the data shows.
  The script reports `(k_p/k_d) * settled_sag` (max 0.093 rad/s on j3) as the velocity
  that WOULD appear if the target kept moving; it never materialises.

So this is a different phenomenon from the reacher's velocity breach, and the Stage 1g
explanation should not be forced onto it.

## 6. What contact DOES explain — the tail, and only the tail

Cell C (self-collisions ON, left anchored) vs cell D (OFF, left anchored):

| | p95 @1-3s | p95 @3-5s | effort-limit frac | max \|tau\| |
|---|---|---|---|---|
| **ON** (cell C) | 4.44e-02 | 5.49e-03 | 0.0070 | **25.00 N·m** |
| **OFF** (cell D) | 1.39e-02 | 1.95e-03 | **0.0000** | 19.36 N·m |

Contact costs 3.2x on the p95 and is the **only** channel that reaches the 25 N·m
`effort_limit_sim`: with self-collisions off nothing saturates. Stage 3b's effort-limit
observation was therefore a consequence of contact, not an independent mechanism.

**Ground contact is ruled out** as a contributor: minimum right-link origin height over
every run is **0.0394 m**, no env goes below 0.02 m, and none of the late movers are low.
The anchor pool's `ANCHOR_MIN_LINK_Z = 0.08 m` screen is doing its job.

**One small tail remains unexplained**: 1-2 envs of 256 (0.4%) still move >10 mrad in the
7-9 s window of the COLLISION-FREE cell. Not inter-arm contact (impossible there), not
floor. Too small to have moved any Stage 3b conclusion; flagged, not chased.

## 7. Recommendation

**The residual needs no fix. The MEASUREMENT does, and it is one number.**

1. **Start the gate's measurement window at t >= 3 s (90 policy steps), not 1 s.**
   3.0 s = 5.1 tau. The arithmetic says 2.30 s suffices for a median below 1e-3; 3 s is
   the round number with margin, and it is measured, not extrapolated.
   **With that window the v5-S condition (cell C, the real setting) gives median
   3.26e-04 and 2.7% of envs over 10 mrad — it PASSES Stage 3b's bar as that bar stands**
   (median <= 1e-3, <= 5% over 10 mrad), with the anchor sampler untouched.
   Costs 90 steps of an 1080-step episode.

2. **Do the anchor-sampler inter-arm screening anyway, but as a SEPARATE and lower-priority
   item.** It is not needed to unblock the gate. It buys a 3.2x tighter p95 and removes the
   only path to effort saturation, both of which are worth having — and it addresses a real
   modelling gap (an episode that spawns the arms interpenetrating is one no policy can
   act on). **These two do not need to be fixed together, and the settling fix should not
   wait for the screening.**

3. Do not touch the actuator gains, `velocity_limit_sim`, or the D2 plant. Nothing here
   implicates them, and Stage 1g already records why re-sizing that plant is expensive.

**Next action: change the window in `v5s_smoke.py`, re-run it, and if Check 2 passes,
proceed to the full run** (4096 envs / 1500 iterations / ONE seed, ~45 min), then build
`scripts/rsl_rl/eval_v5s.py` with the same >= 3 s settle in its paired rollouts — the gate
and the smoke check must use the same window or they measure different things.
