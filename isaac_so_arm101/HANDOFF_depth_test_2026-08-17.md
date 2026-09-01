# HANDOFF — wrist-camera depth test, 2026-08-17

Continues `HANDOFF_wrist_cam_render_2026-08-13.md` (read its 08-14 correction box first)
and the task spec that produced `scripts/analysis/static_depth_test.py`.

**Scope of this session:** finish the depth test. Two things were open — the live window
had never worked, and the test had never been shown to *fail*. Both are now closed. No
policy work, no training, no hardware, no changes to `perception/geometry.py`, the
training constants, or any env cfg. That boundary held.

**Status: the depth test is done in sim, and its limits are now measured rather than
assumed.** Nothing here says anything about the physical rig.

---

## 1. The finding that matters most

**A PASS proves the renderer keys off the PhysX composition. It does NOT prove the mount
is correct.**

CHECK 4 places each sphere at `CAM_P + R_OPT @ p_opt` and CHECK 5 predicts the pixel from
the same `p_opt`, so **the placement -> projection loop closes for whatever mount it is
handed**. Run `--mount preflip` (the 90-deg-wrong mount) and every sphere that is cleanly
in view still scores sub-pixel: green `du 1.00`, blue `0.60`, magenta `0.67`, all
`dz <= 0.11 cm`. Identical quality to the correct mount.

That preflip run *does* report 2 problems, but only by accident of the scene — it aims the
lens into clutter (69.5% finite depth vs urdf's 7.2%, range out to 19.99 m), so red is cut
to a 16 px sliver whose hue centroid shifts 6.31 px, and yellow is occluded outright. A
different arm pose and it would pass clean. **Do not cite `--mount preflip` as evidence
the gates work.**

What a PASS is genuinely good for: it kills the CHECK 2 stale-`pos_w` worry. The USD prim
and `Camera.data.pos_w` both disagree with the PhysX composition by 344.6 mm / 78.4 deg,
and CHECK 5 landing sub-pixel proves the renderer uses the PhysX pose, not the stale one.

Mount correctness still rests on the three independent things from 08-14: the URDF
fixed-joint chain arithmetic, the live GUI view, and one 60 mm tape measurement.

## 2. `--place-mount` — the real negative control (new)

Spawns the camera prim at `--mount` while placing the spheres through a **different**
mount, injecting a known geometric error. **The verdict inverts:** the gates are then
*required* to fire, and a clean run prints `CONTROL FAILED`.

Each sphere is also re-projected through the spawn mount ("truth"), which separates *the
gates fired because of the injected error* from *the gates fired because something else
broke*. A sphere matching **neither** mount is a real `PROBLEM` in any mode and the
summary reports `CONTROL INCONCLUSIVE`.

Implementation notes for whoever edits this next:
- `SPAWN_MOUNT_NAME` / `PLACE_MOUNT_NAME` / `CONTROL_MODE` are module-level; `CAM_P/CAM_Q/
  R_OPT` is the spawn composition (CHECK 2's reference and the truth), `PLACE_P/PLACE_Q/
  R_PLACE` places the spheres. They are the same object in a normal run.
- `fail()` = a problem in any mode (never inverts: `fx != fy`, empty frame, neither-mount).
  `gate()` = a CHECK 5 firing (inverts under control mode). Keep that split.
- CHECK 6 is downgraded to informational in control mode — "behind" is defined in the
  PLACE frame, so with the mounts split the white sphere can sit legitimately *in front*
  of the spawn lens. In the preflip control it is at optical z **+0.026 m**, i.e. exactly
  that case.

**Prefer `nudge` over `preflip`.** urdf-vs-preflip is 90.0000 deg / 26.68 mm apart, which
throws everything off-frame (red's truth pixel is v = 1870 on a 240-row image; yellow and
magenta land at optical z = −0.094 m). All five come back "not found" — the gates fire, so
it passes, but only on the coarsest signal and the `act`-vs-`truth` comparison never runs.
`nudge` perturbs the spawn mount by `--nudge-deg` about optical Y and keeps everything on
screen.

### Measured, live, 2026-08-17 (`--headless --place-mount nudge`, 5 deg)

`CONTROL PASSED`. Injected 0.0000 mm / 5.0000 deg.

| sphere | miss vs `pred` (du, dv) | vs `truth` (du, dv) | dz cm | gates |
|---|---|---|---|---|
| red | 9.43, 0.51 | 0.38, 0.51 | 0.09 | PIXEL |
| green | 10.63, 1.40 | 0.02, 0.81 | 1.54 | PIXEL+DEPTH |
| blue | 9.35, 0.41 | 0.64, 0.62 | 1.00 | PIXEL |
| yellow | 12.41, 0.68 | 0.41, 0.43 | 2.60 | PIXEL+DEPTH |
| magenta | 10.94, 1.38 | 0.81, 0.52 | 2.31 | PIXEL+DEPTH |

Every sphere misses the prediction by ~10 px **and lands on the spawn-mount truth
sub-pixel** — the renderer is correct, only the injected error is wrong, and CHECK 5
caught it. DEPTH fires too on the three off-axis spheres: a Y-rotation moves an off-axis
sphere's z (yellow 0.600 -> 0.572 m), so the control trips two independent gates.

### Sensitivity — the number to remember

| `--nudge-deg` | injected | gap px (min–max) | gates |
|---|---|---|---|
| 2.0 | 1.990 deg | 3.91 – 5.00 | **silent** |
| 5.0 (default) | 4.996 deg | 9.81 – 12.87 | fire |
| 10.0 | 9.998 deg | 19.76 – 27.21 | fire |

**CHECK 5's pixel sensitivity threshold is ~2.5 deg** at these intrinsics and standoffs.
A real 2 deg mount error would sail through looking exactly like a clean pass. That is the
honest limit of what a PASS buys, and hand-eye is the only thing that closes it.

## 3. Live window — fixed, no dependency surgery

cv2 in the Isaac venv is headless: `opencv-python 4.13.0.92` and
`opencv-python-headless 4.11.0.86` are installed over each other, the headless files won,
`cv2.getBuildInformation()` reports `GUI: NONE`, and `isaacsim_core 5.1.0.0` pins the
headless build. **Do not fight this** — fixing cv2 means breaking Isaac's pin.

`matplotlib 3.10.3` + `tkinter` are already installed and **TkAgg is already matplotlib's
default backend**. So `--viewer` (default `auto`) uses cv2 when its build has a GUI and
falls back to matplotlib otherwise. `--no-window` is no longer required.

The view: RGB left with a `+` and a label at each sphere's **predicted** pixel (so CHECK
5's agreement is visible, not just tabulated); depth right in a fixed-scale turbo
colourmap with a metres colourbar, no-return pixels black, live frame counter and coverage
% in the title. Colour limits are frozen at the first frame's 2nd/98th percentile because
per-frame autoscaling twitches on render noise in a static scene.

**Tk and Kit coexist — `--headless` is NOT needed for the live window.** Confirmed by
screenshots showing the matplotlib window live at frames 12/17 with the Isaac Sim 5.1.0
GUI open right behind it. `--headless` is only worth it for measurement-only runs.

Screenshots: `~/Pictures/Screenshots/{default_,nudge-2,_nudge}*` (2026-08-17, 13:01–13:03).
They form a sensitivity ladder that reads at a glance — default: markers dead centre;
2 deg: slight offset, gates silent; 5 deg: every marker visibly left of its sphere, gates
fire. **The camera pose is identical in all three** (`T_world_optical pos [0.018482
0.122606 0.636875]` in every run); only the sphere placement differs. The 5 deg run
looking "worst" is the success criterion, not a worse configuration.

Those frames also show the **gripper bottom-right in both RGB and depth (0.05–0.15 m)** —
independent visual confirmation the mount looks along the approach axis.

## 4. Offline predictor (new, no GPU)

`scripts/analysis/predict_mount_error.py` reproduces CHECK 1/4/5's arithmetic in plain
numpy in ~50 ms. Use it to size a control before spending 2 minutes of GPU. Validated
against two live runs: composed poses match their CHECK 1 to 1e-6 m and the predicted
truth pixels matched the live 5 deg control to **0.01 px**.

It knows nothing about occlusion, exposure or the annotator — which is exactly what sank
the preflip control — so it sizes runs, it does not replace them.

## 5. Commands

```bash
cd /mnt/data/isaac_so_arm101
# normal run + live window (Kit GUI also opens; that is fine)
.venv/bin/python -u scripts/analysis/static_depth_test.py
.venv/bin/python -u scripts/analysis/static_depth_test.py --duration 0   # until you press q
# measurement only
.venv/bin/python -u scripts/analysis/static_depth_test.py --headless --no-window
# controls
.venv/bin/python -u scripts/analysis/static_depth_test.py --place-mount nudge
.venv/bin/python -u scripts/analysis/static_depth_test.py --place-mount nudge --nudge-deg 2
.venv/bin/python -u scripts/analysis/static_depth_test.py --place-mount preflip
# offline, no GPU
.venv/bin/python scripts/analysis/predict_mount_error.py
# eyeball the scene in the Kit viewport (no depth, cannot run headless)
.venv/bin/python -u scripts/analysis/live_camera_view.py
```

Always `python -u` — logs truncate silently otherwise.

## 6. Which script to reach for

They are not competitors. `live_camera_view.py` is the better tool for *"does this look
like a wrist camera"*: full RTX viewport, 640x480, resizable, and you can orbit outside to
see the arm and the ZED body marker. That is what settled the mount question on 08-14.
`static_depth_test.py` is the only one with **depth**, gates, and predicted-pixel
overlays — i.e. what the policy actually receives, at the sensor's real 320x240.

## 7. Open, in priority order

0. **PREREQUISITE, found 2026-08-17: settle the all-zero / constant joint-feedback bug
   BEFORE running hand-eye.** `collect_handeye.py`'s only guard on joint data is
   `is_arm_still` (`:83-90`): two `read_joints_rad` calls 0.2 s apart, accepted iff
   `|q1 - q0| < eps`. **A frozen encoder read passes that gate maximally** — the open
   bug's signature is exactly what this check treats as an ideal sample. Every accepted
   sample's `T_base_link6` is then FK on those joints.
   Partial backstop: `calibration.pose_set_quality` demands max pairwise rotation >= 60 deg
   and axis diversity >= 0.05, so a TOTAL freeze (every pose identical) is caught loudly.
   What is NOT caught is partial corruption — some joints live, some stale — which yields
   plausible pose diversity and a confidently wrong `T_link6_cam`. Since the whole point of
   hand-eye here is to be the authority that overrides sim, a silently wrong result is
   worse than no result.
   Cheap mitigation if the root cause stays open: reject an all-zero `q`, and require `q`
   to actually differ between accepted samples. ~10 lines in `try_capture`.

1. **Hand-eye calibration.** `scripts/hw/collect_handeye.py` has still NEVER been run — no
   `.npz` anywhere. Everything above is sim-only; one tape measurement of one standoff is
   not a 6-DOF calibration, and the ~2.5 deg blind spot in section 2 cannot be closed any
   other way. Needs the Jetson, the ZED wrapper, and the left arm on can0 — and item 0
   first.
2. **v4a training.** The run failed to converge (reward −0.96 vs v3's +107). The next
   check was never done: whether the pointing reward's weight/shape survived the port into
   `DualPiperDeltaV4aEnvCfg` unchanged (verify directly, do not assume), and whether the
   bounded 0.15 rad/s action makes the pointing motion physically unreachable within the
   episode. Note the mount being 90 deg off is NOT the explanation: the reward, the
   visibility flag and the render camera all read the SAME `ZED_OPTICAL_OFFSET_*`
   (call sites in §7b), that constant is a pure Rz(-45 deg) so its +Z is link6 +Z, and it
   was correct all along — the pre-fix URDF chain was the thing 90 deg off. §7b has the
   arithmetic; do not re-derive it from the stale docstrings, which are now fixed.
3. **Phase 3 of the ZED renderer** (`oscbf-piper-fork/HANDOFF_phase2_zed_renderer.md`):
   wire `ZedCamera` into `dual_env`, replace the stale `realsense_link` block in
   `run_dual_cam.py`.
4. Optional: guard the mount constant against the URDF. It is duplicated in 7 places and
   only `ZED_OPTICAL_OFFSET_*` / `geometry.LEFT_LINK6_TO_OPTICAL_*` are tested, by exact
   tuple equality — nothing checks any of them against the URDF chain.

## 7b. Stale docs that asserted the REVERSED claim — corrected

A reviewer hit a genuine contradiction: `dual_piper_vision_env_cfg.py` argued with itself.
Its module docstring (lines 12-16) still carried the pre-08-14 claim — *"that constant
omits the optical axis-swap and points 90 deg away, into the arm"* — while the HISTORY
block at lines ~99-118 of the same file carried the correction. The 08-14 fix patched the
block and missed the docstring.

**The values were never wrong anywhere; only the prose was.** `URDF_OPTICAL_OFFSET_*`
(`:119-120`) already equals `ZED_OPTICAL_OFFSET_*`. Verified arithmetic:

| | `ZED_OPTICAL_OFFSET_QUAT` | pre-flip URDF chain |
|---|---|---|
| rotation | 44.9999 deg about **(0, 0, −1)**, pure link6-Z | 98.4210 deg about (−0.8629, 0.3574, −0.3574) |
| optical +Z in link6 | **(0, 0, 1)** | (0.7071, 0.7071, 0) |
| angle to link6 +Z | **0.0000 deg** | **90.0000 deg** |
| image-right in link6 | (0.7071, −0.7071, 0) | (0.7071, −0.7071, 0) — **identical** |

The shared image-right axis is the point: the two differ by exactly one 90 deg pitch about
it, nothing else. There is no second discrepancy and no flipped yaw.

**But note what that arithmetic does and does not settle.** It proves the two frames are
90 deg apart. It does NOT, on its own, say which one is the physical lens — read it
cold, "the constant is 90 deg off the chain" and "the chain is 90 deg off the constant" are
the same sentence. That symmetry is exactly why the stale docstring was able to survive
review for three days, and why "the constant's +Z is link6 +Z, where an eye-in-hand lens
belongs" is a plausibility argument, not proof. Three pieces of *physical* evidence break
the tie, all pointing the same way:

1. **Tape measure (the only hardware evidence, recorded in
   `static_depth_test_report.md:36-37`).** The perpendicular standoff between the ZED
   baseline axis and the gripper jaw-travel axis measures **60 mm** on the rig. Post-flip
   the URDF predicts 58.4 mm (**1.6 mm** off); pre-flip it predicts 42.4 mm (**17.6 mm**
   off). One measurement of one standoff — not a 6-DOF calibration — but a 10x error
   ratio is not ambiguous about which frame is real.
2. **The 2026-08-14 GUI view.** With the fix the horizon is level and the arm's own
   fingers sit at 38.7 deg right / 35.0 deg down; without it the gripper is jammed against
   the frame edge at 48.9 deg. A wrist camera that cannot see its own gripper sensibly is
   not mounted the way the pre-flip chain claims.
3. **The 2026-08-17 render.** The gripper appears bottom-right in BOTH the RGB and the
   depth panel at 0.05-0.15 m (screenshots, §3). Consistent with 1 and 2.

So the constant's +Z is link6 +Z, that is the real approach axis, and the pre-flip chain
was the bug. **Do not "fix" the reward to match the old chain.**

If you want to re-check this yourself in one command:
`.venv/bin/python scripts/analysis/predict_mount_error.py --place preflip` prints the
90 deg separation and where each sphere lands under each frame.

Also settled, since the docs never said so plainly: **the pointing reward has no private
frame definition.** `left_camera_pointing_cone` takes `offset_pos`/`offset_quat` as params
and the cfg passes the shared constant — `dual_piper_teacher_env_cfg.py:257-258` (reward,
weight 0.15, `half_fov_deg=55.0`), `:168-169` (the estimator's `visible` flag), `:192-193`
(the `left_camera_frame_pose` obs). Reward, flag, observation and render camera all key off
the same constant, so a claim about one IS a claim about the render.

Corrected in four places (comments/docstrings only, zero behaviour change):
`dual_piper_vision_env_cfg.py:12-16`, `render_check_wrist_cam.py`,
`render_check_wrist_cam_static.py`, `scripts/vision/diag_optical_frame_geometry.py:92-93`.

One consequence worth knowing: `render_check_wrist_cam{,_static}.py` offered
`--mount analytic` vs `--mount urdf` as a before/after. Post-fix **both presets resolve to
the same frame**, so those scripts can no longer render a "before" at all. Only
`static_depth_test.py --mount preflip` and `live_camera_view.py --mount preflip` can —
they carry the pre-fix transform as a literal.

## 8. What was NOT touched

`perception/geometry.py`, `ZED_OPTICAL_OFFSET_POS/QUAT` and every other constant, the
pointing reward's behaviour, the visibility flag, the 51D observation, v3, all URDFs. No
training was launched. `test_geometry.py` still passes 8/8.

Changed this session:
- `scripts/analysis/static_depth_test.py` — live window + `--place-mount`
- `scripts/analysis/static_depth_test_report.md`
- `scripts/analysis/predict_mount_error.py` (new)
- the four **doc-only** corrections in §7b, one of which is inside a training env cfg
  (`dual_piper_vision_env_cfg.py`) — a docstring, no executable change

Nothing is committed — `scripts/analysis/` is still untracked, deliberately.

## 9. Working notes

- Taher drives the GPU. **Hand back the exact run command rather than launching Isaac
  yourself**, unless explicitly told to run it. Build and verify offline first
  (`py_compile`, synthetic-data probes of the display path, `predict_mount_error.py`).
- Any render-differencing check needs an **A/A control**. An identical scene rendered
  twice still churns ~195 px of depth; without the control that noise reads as a real
  finding, and it produced a false "the behind-camera sphere is rendering" verdict twice.
- Judge exposure on **finite-depth pixels only**. Whole-frame `rgb.mean()` is ~240 because
  ~93% of a wrist-cam frame is dome background, while 0.00% of geometry is saturated.
- `Camera.data.pos_w` and the camera prim's USD transform are **stale** (link6 rest pose).
  Never place anything through them; compose `body_pos_w/body_quat_w[link6]` (x) mount.
