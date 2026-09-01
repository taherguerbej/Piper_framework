# Advice request — hand-eye calibration prep: are we on the right track?

**Written 2026-08-17 for review before Taher runs a live capture session.**
Nothing here has touched hardware. The question is whether the plan and the tooling are
sound enough to spend a rig session on, and whether hand-eye is even the right next move.

---

## 1. Where this came from

The dual-Piper stack trains a policy in Isaac Lab and deploys it on two real arms with an
OSCBF safety filter. The left arm carries a ZED on its wrist. The policy is meant to
*find* the target with that camera, which means the `link6 -> camera` transform has to be
right in two places at once: in sim it shapes the pointing reward and the "target visible"
flag; on hardware it turns a detection into a target position.

Three weeks went into that transform. Summary of the state it is in now:

- A real bug was found and fixed 2026-08-14: `left_zed_mount_joint` was missing a
  `-1.5708` pitch, aiming the modelled lens 90.0000 deg off the gripper approach axis.
- After the fix the URDF chain reproduces the training constant
  `ZED_OPTICAL_OFFSET_POS/QUAT` to 0.0026 mm / 0.00035 deg.
- A static depth test (`scripts/analysis/static_depth_test.py`) now proves the sim camera
  renders a geometrically correct view: 5 spheres project sub-pixel (worst 0.83 px), depth
  within 0.13 cm.
- **That test's own blind spot is measured, not assumed: ~2.5 deg.** A `--place-mount`
  negative control shows the gates fire at 5 deg (9.8-12.9 px) but stay silent at 2 deg
  (3.9-5.0 px). So the mount is pinned to about two and a half degrees, no better.
- The evidence that the *constant* (not the old chain) is the physically real frame is:
  one tape measurement (60 mm on the rig; post-fix predicts 58.4 mm, pre-fix 42.4 mm), one
  GUI eyeball, and today's render showing the gripper where a wrist camera should see it.

**Hand-eye is the only thing that can do better than that.** `scripts/hw/
collect_handeye.py` has never been run — no `.npz` exists anywhere.

## 2. What was done this session (code only, no hardware)

- **Verified the SDK unit convention directly** rather than trusting the comment:
  `piper_sdk 0.6.1`, `RADIAN = 180/pi` (`kinematics/piper_fk.py:8`), so the SDK's
  `raw/(1000*RADIAN)` is exactly `raw*0.001*pi/180`. `piper_reader.RAW_TO_RAD` is correct.
- **Fixed a broken `--dry-run`.** `collect_handeye.py` imported `piper_reader` (hence
  `piper_sdk`) at module scope, so the dry run its own docstring advertises as needing
  "no ROS, no piper_sdk, no hardware" could not run in the repo venv. Now lazy.
- **Collapsed the two priors into one.** The script cross-checked results against "both"
  the analytic constant and the URDF chain. Since the 08-14 fix those are the same
  transform, and it was printing the same number twice (`rot_err 0.50 / pos_err 3.90` for
  both, all three methods). Now one nominal prior, plus a check that shouts if the constant
  and the chain ever diverge again.
- **Added a pre-flip negative control.** The solve must land far from the old 90-deg-off
  frame; if it lands nearer that than nominal, the run fails loudly rather than reporting a
  "discovery".
- **Added joint-feedback integrity guards** — the item I think matters most, see §3.
- **Added a translation-heavy advisory** to `pose_set_quality`, as a separate severity so
  `ok`/`warnings` semantics stay backward compatible.
- Verified by reading the code that the only write is `np.savez(args.out, ...)`. Nothing
  targets `geometry.py` or the training constant.

Dry run passes in both environments; perception suite still 23/23; the Jetson-env numbers
are byte-identical to before the changes (3.896 / 3.844 / 3.879 mm).

## 3. The thing I most want a second opinion on

There is an **open, unfixed bug** where `reset_arm()` leaves Piper joint feedback all-zero
or frozen at a constant post-reset pose. It broke 3 of 4 runs from one control mode and has
made runs exit 0 while lying.

`collect_handeye.py`'s only guard on joint data was `is_arm_still`: two reads 0.2 s apart,
accepted iff they differ by less than eps. **A frozen encoder passes that gate maximally** —
the failure signature is indistinguishable from a perfect sample. Every accepted sample's
`T_base_link6` is FK on those joints.

`pose_set_quality` partially covers it (needs >= 60 deg max pairwise rotation, so a *total*
freeze fails loudly), but **partial** corruption — some joints live, some stale — yields
plausible diversity and a confidently wrong `T_link6_cam`.

I added: reject all-zero `q`; reject `q` identical to an already-accepted sample; persist
raw per-sample `q` into the `.npz` so a bad session is diagnosable afterwards.

**Question: is that enough to justify running a live capture while the root cause is still
open, or should the encoder bug be closed first?** My instinct is that the guards make a
*silently* wrong result unlikely but not impossible, and that since this measurement's whole
purpose is to be the authority that overrides sim, "unlikely" may not be the right bar.

## 4. Specific questions

1. **Single marker vs ChArUco.** `detector.py` implements single-marker pose
   (`DICT_4X4_50`, `CORNER_REFINE_SUBPIX`, object points from `marker_size/2`). The task
   spec says "ArUco board". Standard hand-eye practice leans ChArUco for corner count and
   robustness to partial occlusion. Is single-marker adequate here, or is this a
   false economy that shows up as rotational error?

2. **Expected accuracy vs what we already have.** The sim depth test bounds the mount to
   ~2.5 deg. The synthetic dry run recovers to ~3.9 mm / 0.4-0.5 deg — but that is
   noiseless FK and rendered markers. **What is realistic on this rig, and does it
   actually beat 2.5 deg?** If a real session lands at ~3 deg, we will have spent a rig day
   to learn nothing. I do not have a defensible estimate and would rather know before than
   after.

3. **cv2 version sensitivity.** Same code, same seeds: cv2 4.8.1 recovers to 3.9 mm,
   cv2 4.11.0 to 8.9-11.2 mm. The Jetson runs 4.8.1 so the live path is fine, but
   `detector.py` is shared. Is that ~2.5x a real detector regression worth chasing, or an
   artifact of the synthetic renderer also being cv2-drawn?

4. **Pose set design.** Target is 15-20 poses, wrist roll/pitch about a fixed board, not
   translating past it. Is the 60 deg / 0.05 axis-diversity gate the right conditioning
   criterion, and is there a better stopping rule than "quality report says OK"?

5. **The strategic one.** Is hand-eye even the right next step? The alternative is the
   v4a training failure (reward -0.96 vs v3's +107, cause still unknown, fully offline to
   debug). Hand-eye closes a 2.5 deg geometric gap; v4a is the thing actually blocking a
   working vision policy. I have been sequencing hand-eye first because vision-policy work
   built on an unmeasured transform seems like building on sand — but that may be
   perfectionism about a gap that does not currently bind.

## 5. Constraint I am confident about, for the record

Whatever hand-eye measures goes into the **estimator's runtime TF only**. It must never be
written back into `geometry.py::T_link6_optical` or `ZED_OPTICAL_OFFSET_*` — the policy has
to keep seeing the frame it trained against, or v3 stops being reproducible. I am not
looking for a second opinion on this one; I am flagging it so a reviewer can tell me if I
am wrong.

## 6. What is left before a live session

- unit tests for the new guards (proven in the dry run, not yet in pytest; 23 -> ~27)
- resolve Q1, then write the runbook (power-up, enable/home, jogging the pose set, when to
  redo a pose, the solve command)
- decide Q3
