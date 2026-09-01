> **SUPERSEDED IN PART, 2026-08-14.** Two conclusions below were wrong and have been
> reversed. Read this box before acting on anything in this file.
>
> 1. **The URDF chain was NOT the correct offset; the analytic constant was.**
>    `left_zed_mount_joint` was missing a `-90 deg` pitch, which aimed the lens
>    90.00 deg off the gripper approach axis — sideways past the gripper. Restoring it
>    (`rpy="0 0 0.7854"` -> `rpy="0 -1.5708 0.7854"`) makes the chain reproduce
>    `ZED_OPTICAL_OFFSET_POS/QUAT` to 0.0026 mm / 0.00035 deg. Applied 2026-08-14 to all
>    three URDFs. The value was already recorded as "the correct flip" in
>    `HANDOFF_phase2_zed_renderer.md`, but had never been written to any URDF.
> 2. **"The analytic constant is wrong in TWO ways" is wrong.** There is no flipped yaw
>    sign. The two rotations share an identical image-right axis `(0.7071, -0.7071, 0)`
>    and differed by exactly one 90 deg pitch about it, nothing else.
> 3. **The "second, independent blocker" was not independent.** `trueZ = -0.275 m`
>    (target behind the camera, 0/80 in frame) was a symptom of the same 90 deg. Note
>    the table below already shows `analytic` scoring 40/80 against `urdf`'s 0/80 —
>    that was evidence against the URDF mount and was read the other way round.
>
> **Still valid:** everything about the ZED housing box. The lens-inside-housing
> geometry is internal to the ZED chain and the mount flip does not touch it; the
> 0.0250 m wall over 44.7% of frame is unchanged and hiding the housing visual is still
> required. Also still valid: the 13/255 greyscale baseline being a 98x70 artifact.
>
> Confirmed live in the Isaac Sim GUI via `scripts/analysis/live_camera_view.py`
> (`--mount preflip` reproduces the state this file describes). Still unverified against
> the physical rig — `scripts/hw/collect_handeye.py` has never been run.

# HANDOFF — sim wrist-camera render check, 2026-08-13

Scope of this session: **verify the sim wrist camera renders a correct view.** Render
check only. No policy work, no retraining, no changes to v3 or to
`perception/geometry.py`. That boundary held — see "What was NOT touched" below.

**Status: the optical-frame offset is confirmed correct, and it is NOT sufficient. The
camera is now correctly aimed but sits INSIDE the ZED housing box, which fills 44.7% of
every frame at a constant 0.0250 m. A second, independent blocker means the target
sphere cannot enter the corrected camera's view at all under a v3 policy.**

## 1. What was verified

### The URDF-composed optical offset is arithmetically correct

Recomposed the fixed-joint chain in `robots/dual_piper/dual_piper.urdf` from scratch:

| joint | line | rpy | xyz |
|---|---|---|---|
| `left_zed_mount_joint` | :374 | `0 0 0.7854` | `-0.03 -0.03 0.045` |
| `left_zed_camera_center_joint` | :321 | `0 0 0` | `0 0 0.016` |
| `left_zed_left_camera_joint` | :333 | `0 0 0` | `-0.01 0.06 0` |
| `left_zed_left_camera_joint_optical` | :345 | `-pi/2 0 -pi/2` | `0 0 0` |

- position: `(-0.03,-0.03,0.045) + Rz(45)*(0,0,0.016) + Rz(45)*(-0.01,0.06,0)`
  = `(-0.079497, 0.005355, 0.061)` -> matches `(-0.0795, 0.00536, 0.061)`
- rotation: `q_z(45) (x) q_rpy(-pi/2,0,-pi/2)` = `(0.92388,0,0,0.38268) (x) (0.5,-0.5,0.5,-0.5)`
  = `(0.65328, -0.65328, 0.27060, -0.27060)` -> matches exactly

`convention="ros"` is the correct declaration: the fourth joint *is* the ROS optical
convention (+Z forward, +X right, +Y down), so no further remap is needed.

**The values were already in the file** (`dual_piper_vision_env_cfg.py:102-103`) from the
previous session. Nothing needed changing for step 1; no edit was made.

### The analytic constant is wrong in TWO ways, not one

`ZED_OPTICAL_OFFSET_QUAT` (`dual_piper_teacher_env_cfg.py:65`) is `Rz(-45 deg)`, but the
URDF mount joint is `Rz(+45 deg)`. So it is missing the `Rx(-90 deg)` optical axis-swap
**and** has the yaw sign inverted. Prior notes only recorded the missing axis-swap.

## 2. Measurements

`scripts/analysis/render_check_wrist_cam.py`, 4 envs x 20 steps, headless, 320x240
diagnostic override, driven by the frozen v3 checkpoint
`logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/model_1499.pt`.

| Metric | analytic (before) | urdf (after) |
|---|---|---|
| max per-pixel saturation | 106 / 255 (mean 8.8) | 168 / 255 (mean 20.1) |
| depth min | 0.0107 m | 0.0102 m |
| depth 5th pct | 0.0157 m | 0.0146 m |
| depth median | 0.0285 m | 0.0250 m |
| depth max | 8.73 m | 5.51 m |
| modal near plane | 0.0290 m | 0.0250 m |
| - fraction of frame it owns | 34.9% | 44.7% |
| all pixels < 10 cm | 48.2% | 71.5% |
| pixels beyond 10 cm | ~7.2% | ~4.2% |
| target projects in frame | 40/80 | 0/80 |
| projected pixel (u,v), env 0 | (262.4, 9.4) | n/a - behind camera |
| true camera-frame Z | +0.317 m | **-0.275 m** |
| depth read at (u,v) | inf | n/a |
| sphere visible in RGB | no | no |

Images: `outputs/wrist_cam_render_check/{analytic,urdf}/`.

## 3. Root cause: the lens frame is inside the ZED housing box

`left_zed_camera_center` (`dual_piper.urdf:299-314`) carries a `0.03 x 0.163 x 0.037`
visual+collision box at `xyz 0 0 -0.016`, colour `zed_mat` = 0.25 grey. In the
camera_center frame it spans:

```
x: -0.0150 .. +0.0150
y: -0.0815 .. +0.0815
z: -0.0345 .. +0.0025
```

The left-lens frame sits at `(-0.01, 0.06, 0)` — **inside on all three axes** (inside on
z by only 2.5 mm). The composed optical +Z resolves to camera_center's **+X**, so the far
wall is at `0.015 - (-0.010)` = **0.0250 m**.

Three independent confirmations that this is what the camera is looking at:

1. the predicted 0.0250 m matches the measured modal plane to four decimals;
2. it owns 44.7% of the frame — a wall filling half the field;
3. the RGB slab is uniform dark grey, matching `zed_mat` `rgba 0.25 0.25 0.25`.

The 26.7 mm position correction did not clear the housing — it moved the camera from just
outside one face to deep inside. **The fix is to hide the housing visual for the
rendering camera, not another frame change.** A real ZED never sees its own housing.

## 4. Second, independent blocker: the sphere cannot be in view

`trueZ = -0.275 m` — the target is *behind* the corrected camera in every frame. This is
the frame mismatch the env cfg docstring already flags as deliberately left standing: the
pointing reward and the estimator's geometric `visible` flag steer link6's **+Z**, which
is 90 deg from the true optical axis. A v3-driven rollout therefore aims the camera away
from the target by construction.

**Consequence for sequencing:** hiding the housing will clear the 0.025 m plane, but the
sphere still will not appear. Confirming the sphere renders requires either a scripted
pose that aims the *true* optical axis at the target, or resolving the frame mismatch
(policy work — explicitly out of scope this session).

## 5. Correction to a premise: the "13/255 greyscale" symptom is an artifact

It does not reproduce at 320x240 — the *analytic* mount now gives 106/255, the urdf mount
168/255. The 13/255 figure came from 98x70 sampling. Do not treat it as evidence of a
dome-light, exposure, annotator, or material-binding bug; that whole branch of the
interpretation guide is moot. Colour health still cannot be positively confirmed, because
the sphere is the only saturated object in the scene and it is never in view.

One measurement that is NOT trustworthy and should not be cited: in the analytic run the
sphere projects to (262.4, 9.4) — 9 px from the top edge — and reads `inf` depth there.
Occlusion would give a small depth, not infinity, so the projection and the renderer
disagree at the extreme top edge, plausibly because the 320x240 override changes the
vertical FOV while the reported intrinsics do not track it. It does not affect any
conclusion above. Do not read that `inf` as "the sphere is missing from the scene".

## 6. What was NOT touched

`ZED_OPTICAL_OFFSET_POS/QUAT`, the pointing reward, the visibility flag, the 51D
observation, `perception/geometry.py`, v3, and every training config. No training was
launched. The frozen v3 policy still runs bit-identically in this env.

## 7. Open, in priority order

1. **Measure with the housing hidden.** Expected: the 0.0250 m plane vanishes and
   `pixels < 10 cm` drops from 71.5% to near zero.
2. **Resolve the analytic-vs-URDF frame mismatch** before any perception-student data
   collection. Pairing images from the URDF frame with the `visible` flag computed in the
   analytic frame would teach a systematically wrong mapping. Two directions: retrain the
   pointing reward against the true optical axis, or re-derive the analytic constant.
   This is policy work and was out of scope here.
3. **Only then** re-check colour and sphere rendering, once the sphere can actually be
   framed.
