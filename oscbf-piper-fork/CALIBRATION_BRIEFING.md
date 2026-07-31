# Dual-arm Piper calibration — briefing & request for a plan

*Paste this to Claude on the web and ask for a calibration approach. It is
self-contained: the reader has no access to our repo.*

---

## What I'm asking for

A concrete, staged plan (and a sanity-check of my assumptions) for **calibrating
two identical 6-DOF robot arms so their joint encoders agree with the kinematic
model** that both my safety filter and my trained RL policy depend on. I want to
know: what reference to calibrate against, firmware re-zero vs. software offset,
how to verify, and how to avoid breaking the safety geometry or the policy.

---

## Hardware / software stack

- **2× AgileX Piper** arms (6-DOF + gripper), firmware `1.6.post5`, on a shared
  rig: bases ~0.32 m apart, both facing +x. "LEFT" arm carries a wrist-mounted
  ZED camera (+y side); "RIGHT" arm is the reach arm (−y side).
- Driven over CAN via `piper_control` (a wrapper around AgileX's `piper_sdk`).
- **Safety layer:** an OSCBF (control-barrier-function) velocity filter in JAX.
  It uses a hand-fit **collision-sphere model** (per-arm joint limits, table
  plane, self-collision, base keep-out, and inter-arm collision) that is defined
  **in the URDF/model zero frame**. If an arm's encoder zero disagrees with the
  model, the filter protects the wrong configuration.
- **Policy:** a trained RL reach policy (`dual_piper_reach_est_v3`) whose
  observations and action-to-joint mapping assume specific per-arm default joint
  poses (`Q_DEFAULT_LEFT`, `Q_DEFAULT_RIGHT`) and action scales. It was trained
  in sim against the URDF zero, so it also depends on encoder↔model agreement.
- Joint 6 (wrist roll) URDF limit: **±2.0944 rad (±120°)**. Full range < 180°.

## The concrete problem that triggered this

- At the same commanded home pose, the RIGHT arm's end-effector *looks* rotated
  ~180° relative to the LEFT. We established this is a **camera-bracket mounting**
  difference (the bracket is bolted on the opposite side of the wrist), **not a
  joint-zero offset** — a 180° j6 miscalibration is impossible anyway since j6's
  range is only ±120°, and telemetry stayed within range. We already model the
  bracket by loading the right arm's collision spheres mirrored 180° about the
  wrist axis.
- **But** it exposed a broader open question: *do the two arms' joint zeros
  actually agree with each other and with the model?* We saw one arm briefly
  report j6 = 3.5047 rad (outside the ±2.0944 limit) while faulted — untrusted,
  but it made us realize we've never rigorously verified per-joint zeros.

## Calibration mechanisms available in the SDK (verified in `piper_control`)

- `set_joint_zero_positions([j])` → sends the AgileX firmware zero-set
  (`JointConfig(..., set_zero=0xAE)`). **Persistent** — re-zeros the joint's
  encoder at its *current physical position* in the arm's MCU. Hard to undo
  (must re-zero at the correct pose).
- `set_j0_calibration_offset(offset)` → a **software** offset, but hardcoded to
  **joint 0 only** (applied in the read/command path). Does not generalize to
  other joints.
- `set_gripper_zero_position()` → firmware gripper zero-set.
- `clear_joint_errors([j])` → clears joint driver errors.
- Read/command methods take a `raw=` flag (raw sensor vs. calibrated).

## What we've already built / decided

- A **read-only offset probe**: hand-move each arm's chosen joint to its two
  mechanical **hard stops**, average encoder reads at each, and compute the
  inter-arm offset *and* handedness (a single pose can't separate a pure offset
  from a sign flip; two references can). Not yet run to completion.
- Leaning toward **software offsets in our own control layer** (reversible,
  version-controlled) over firmware re-zero (persistent, risky, must be done at
  the true model zero or it silently shifts limits + collision geometry + the
  policy's frame). Open question whether that's the right call.
- Collision model already compensates the RIGHT arm's mirrored camera bracket.

## Constraints / preferences

- Whatever we do must keep **the CBF collision geometry** and **the trained
  policy's joint frame** valid — both assume the URDF zero.
- Prefer **reversible** steps; be cautious with persistent firmware changes.
- We have no external metrology (no CMM); references available are the arms'
  **mechanical hard stops**, gravity/leveling, and possibly simple fixtures.
- CAN interface names (`can0`/`can1`) are not stable across reboots — not a
  calibration issue per se, but it means "which arm" must be pinned reliably.

## Questions for you

1. **Reference frame:** with only hard stops / gravity / simple fixtures (no
   CMM), what's the most reliable way to establish a per-joint ground-truth zero
   that matches a URDF model? Are hard stops trustworthy references, or do they
   drift / have compliance I should worry about?
2. **Firmware re-zero vs. software offset:** for a setup where a CBF safety model
   and a sim-trained policy both assume the URDF zero, which is the right layer
   to correct at, and why? If software offsets, where should they live so *all*
   consumers (safety filter, policy obs/action, logging) see a consistent value?
3. **Per-joint vs. whole-arm:** should I calibrate all 6 joints, or is it enough
   to verify they're within some tolerance and only correct outliers? What
   tolerance is reasonable for (a) a CBF collision model and (b) an RL policy?
4. **Two-arm agreement:** the arms must agree with each other *and* the model. Is
   there a calibration order (e.g., zero each arm to the model independently)
   that avoids compounding errors?
5. **Verification:** after calibrating, how do I *prove* it worked — what
   measurements or cross-checks (e.g., commanding known poses, comparing FK
   predictions to physical measurements, mirror-in-sim overlay)?
6. **Handedness / sign conventions:** any gotchas when two "identical" arms are
   mounted facing the same direction but one has mirrored tooling — could a joint
   axis direction actually differ, and how would I detect that?
7. **Sequencing:** propose the staged, mostly-reversible procedure you'd run,
   and flag every step that's persistent or risky.
```
