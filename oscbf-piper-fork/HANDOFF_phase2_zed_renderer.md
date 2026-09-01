> **FOLLOW-UP, 2026-08-14.** Section 1 below was right, but the edit it describes never
> reached any URDF — `git log --all -S'-1.5708 0.7854'` finds that string only in this
> document, in every commit. All three URDFs still said `rpy="0 0 0.7854"` until today.
>
> The missing pitch was rediscovered the long way (a sideways wrist-camera view in the
> Isaac Sim GUI) and has now been applied to all three:
> `oscbf/assets/piper/piper.urdf`, `isaac_so_arm101/.../piper_description/piper.urdf`,
> and `isaac_so_arm101/.../dual_piper/dual_piper.urdf`. The chain now composes to
> `pos (-0.08374, 0.001113, 0.035)` / `quat (0.92388, 0, 0, -0.382683)`, which equals
> `ZED_OPTICAL_OFFSET_POS/QUAT` to 0.0026 mm and 0.00035 deg.
>
> - The "re-run this after the URDF flip" note in section 3 is now due: `zed_smoke.py`'s
>   recorded ground-truth poses predate the flip and are stale.
> - The section-1 worry about the 5 "ZED Hyp-B" collision spheres on link6 is
>   **unfounded** — they run along the ZED's baseline axis, and this pitch is about that
>   same axis, so their occupancy is unchanged. No re-derivation needed.
> - Still unverified against hardware: `isaac_so_arm101/scripts/hw/collect_handeye.py`
>   measures `T_link6_cam` by eye-in-hand calibration and has never been run.

# Phase 2 handoff — ZED renderer on Piper wrist

## Status: smoke test + live demo working

## What was done

### 1. URDF mount orientation finalized
`oscbf/assets/piper/piper.urdf` — `zed_mount_joint`:
```xml
<joint name="zed_mount_joint" type="fixed">
  <parent link="link6"/>
  <child link="zed_camera_link"/>
  <origin rpy="0 -1.5708 0.7854" xyz="-0.03 -0.03 0.045"/>
</joint>
```
Pitch −90° about the camera's long (baseline) axis was the correct flip.
This **does** override the Phase 1 "URDF locked" rule — flag for review:
the 5 "ZED Hyp-B" collision spheres on link6 (placed along the original
camera-Y baseline) may now be misaligned with the actual camera body and
need to be re-derived.

### 2. ZED renderer — `oscbf/dual_arm/zed_render.py`
`ZedCamera(p, body_id, frame="zed_left_camera_frame_optical")`
- Looks up link index by name on the given PyBullet body.
- Builds the view matrix in REP-103 optical convention (+Z out the lens,
  +Y down, +X right) — world-up for PyBullet is `-R @ [0,1,0]`.
- ZED X intrinsics: HFOV 110°, native 1920×1200, rendered at 384×240
  (16:10), near 0.05 m, far 5.0 m.
- Uses `ER_BULLET_HARDWARE_OPENGL`.
- Returns `(rgb uint8 HxWx3, depth float32 HxW in meters)` —
  depth linearized from the GL z-buffer: `(far*near) / (far - (far-near)*z)`.

### 3. Standalone smoke test — `oscbf/dual_arm/zed_smoke.py`
Loads ONE Piper in DIRECT mode, sets `q = [0, 1.2, -1.2, 0, 0.5, 0]`,
spawns a red cube 0.30 m along the optical +Z, grabs one frame, writes
`/tmp/zed_smoke_rgb.png` and `/tmp/zed_smoke_depth.png`.

Verified output (at the time, mount was still `rpy="0 0 0.7854"`):
```
link index for zed_left_camera_frame_optical: 13
optical pos (world): [0.3526, 0.0054, 0.4557]
optical fwd (+Z) w : [-0.2837, 0.7071, -0.6477]
cube pos    (world): [0.2675, 0.2175, 0.2614]
depth at center px : 0.2434 m   (cube near face ≈ 0.26 m → ✓)
depth min/max      : 0.050 / 5.000 m
```
**Re-run this after the URDF flip** to capture new ground-truth poses.

### 4. Live GUI demo — `oscbf/dual_arm/zed_live.py` (new)
PyBullet GUI with 6 joint sliders + an OpenCV window showing live RGB |
depth from `zed_left_camera_frame_optical`. Press `q` to quit.

### 5. `run_dual_cam.py` review
Still uses the **old** `realsense_link` and a link-frame (not REP-103)
view matrix. Not migrated. Should be replaced with `ZedCamera` once the
renderer is wired into `dual_env`.

## Environment notes
- Conda env `oscbf` already has the deps.
- `opencv-python` 4.11.0.86 works; do NOT `pip install --upgrade
  opencv-python` — it drags in numpy 2.x and breaks `cbfpy`/`oscbf`
  (both require `numpy<2`). If broken:
  `pip install "numpy<2" "opencv-python==4.11.0.86" --force-reinstall`

## How to reproduce
```bash
conda activate oscbf
cd /mnt/data/oscbf-piper-fork
python -m oscbf.dual_arm.zed_smoke   # writes /tmp/zed_smoke_*.png
python -m oscbf.dual_arm.zed_live    # interactive jog + live feed
```

## Next (Phase 3)
1. Re-run smoke test, save updated poses + screenshots.
2. Re-derive the 5 ZED Hyp-B collision spheres on link6 for the new
   baseline orientation (was: camera-Y → now: camera body rotated −90°
   about its long axis).
3. Wire `ZedCamera` into `dual_env` for both arms; expose
   `env.render_zed_left()` / `render_zed_right()`.
4. Replace the live-cam block in `run_dual_cam.py` with calls to the
   new env method.
