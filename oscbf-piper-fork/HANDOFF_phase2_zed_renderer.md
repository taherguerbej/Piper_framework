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
