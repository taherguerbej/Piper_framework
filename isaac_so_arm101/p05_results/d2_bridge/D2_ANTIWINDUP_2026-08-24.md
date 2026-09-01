# D2 anti-windup — inert in free motion, hard cap when blocked

Date: 2026-08-24 · Term: `BridgeEmulatedJointPositionAction` (`anti_windup=True` default)
Harness: `scripts/analysis/bridge_step_response.py --modes command command-noaw [--block-at]`

## Why it exists

`integrate_from="command"` makes the position reference an integrator. An integrator on a
blocked joint — contact, inter-arm collision, a transient limit — accumulates without
bound, and there is **no QP in training** to clip it the way `dual_policy_deploy`'s CBF
filter does at deployment. The stored lead is released as a slam the moment the block
clears.

## The cap, and why it costs nothing

Per joint, `effort_limit / stiffness`, read from `data.joint_effort_limits` and
`data.joint_stiffness` — the values in force in the sim, not literals. Their source for
this articulation is `robots/dual_piper/dual_piper.py:57-72` (`effort_limit_sim=25.0`,
stiffness 200…20). Resolved values:

```
joint1 0.125   joint2 0.147   joint3 0.208   joint4 0.313   joint5 0.500   joint6 1.250  rad
```

Beyond that lead the implicit PD is already commanding its full 25 N·m, so extra lead
buys **no torque** — only stored travel. That is the whole argument for the clamp being
free.

Note it clamps `q_cmd`, the stored integrator state, not just the emitted target.
Clamping the emission alone would let the integrator keep climbing behind it.

## A — Inert in free motion: bit-identical

Same 0.5 rad step on `right_joint2`, `command` (clamped) and `command-noaw` (unclamped)
run **on the same physics timeline**, 1200 physics steps. Max absolute difference per
column:

| q | qdot_fd | q_cmd | qdot_cmd | err | lead | qdot_physx |
|---|---|---|---|---|---|---|
| 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.5e-08 |

Not "within noise" — **exactly zero** on every channel that matters. (`qdot_physx` is the
unused PhysX velocity readback; 7.5e-8 is float32 noise.) Rise time, settled error and
saturation exit are therefore identical by construction, not by measurement:
2.539 s / 0.0003 mm / 0.0281 rad in both.

Headroom: the largest lead free motion ever demands is **0.0507 rad** against the
0.1471 rad cap — **2.9×**. The clamp is never approached.

## B — Engages when blocked: hard plateau vs unbounded growth

`right_joint2`'s upper position limit narrowed to 1.0 rad after settling, then the step
commands 1.3. PhysX stops the joint at the limit; the bridge keeps commanding into it.
A physical block, so nothing about the result depends on external forcing.

```
 t [s]     q_meas |  q_cmd clamped     lead |  q_cmd unclamped      lead
  1.00    0.92315 |        0.96276   0.0396 |          0.96276    0.0396
  2.00    1.00002 |        1.11276   0.1127 |          1.11276    0.1127
  5.00    1.00002 |        1.14708   0.1471 |          1.56277    0.5627
 10.00    1.00002 |        1.14708   0.1471 |          2.31279    1.3128
 15.00    1.00002 |        1.14708   0.1471 |          3.06280    2.0628
 19.97    1.00002 |        1.14708   0.1471 |          3.80782    2.8078
```

- clamped: plateaus at **0.147059 rad = 25/170** to 2.6e-7, and stays there.
- unclamped: grows at exactly **0.1500 rad/s = qdot_max**, forever. At 20 s it holds
  **2.81 rad** of stored travel — 19× the clamped value, and unbounded in time.

**What the clamp does and does not buy.** It does not reduce the peak torque on release:
0.1471 × 170 = 25.0 N·m, which is the effort limit, so both cases release at full torque.
It bounds the **stored travel**. Unclamped, the reference sits 2.8 rad beyond the joint,
so on release the arm drives at saturation until it catches up — far past `q_des`.
Clamped, the reference is 0.147 rad ahead and the joint decelerates into the 0.03 rad
proportional zone normally.

## Where the code lives

The clamp is `apply_anti_windup` in `src/isaac_so_arm101/bridge/bridge_math.py`,
called from the term's `apply_actions`. It sits in that package rather than under
`training/` so it can be unit-tested without a SimulationApp (`bridge/tests/`, 16 tests
covering both integration bases, the saturation boundary, and the clamp inert/engaged).

## Regression

With `anti_windup=True` now the default, the full four-plant run reproduces every
previously recorded number exactly — `measured` still 7.642 s / 128.5% reached /
−134.896 mrad / 85.6% saturated, `command` still 2.539 s / 0.001 mrad / 0.0281 rad. The
clamp is inert in `measured` mode too, where the lead is one increment (0.0025 rad) by
construction.
