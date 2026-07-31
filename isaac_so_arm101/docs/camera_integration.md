# ZED Camera Integration in Isaac Lab

How the ZED stereo camera on the Piper arm is wired into the Isaac Lab sim,
end-to-end. Reference implementation: `zed_live_isaac.py`.

## 1. URDF: optical frame must survive

The Piper URDF (`src/isaac_so_arm101/robots/piper_description/piper.urdf`)
defines the ZED chain:

```
zed_camera_link
  └── zed_camera_center               (zed_camera_center_joint, fixed)
        ├── zed_left_camera_frame     (zed_left_camera_joint, fixed)
        │     └── zed_left_camera_frame_optical   ← camera mounts here
        └── zed_right_camera_frame
              └── zed_right_camera_frame_optical
```

The `*_optical` link applies the standard ROS optical rotation
(x-right, y-down, z-forward) so that an Isaac `Camera` with `convention="ros"`
and identity offset already looks down the optical axis. No extra rotation
math in code.

### Gotcha: `merge_fixed_joints`

By default `UrdfFileCfg` merges fixed joints during URDF→USD conversion,
which collapses the entire ZED chain into the parent link and **deletes the
optical frame prim**. The camera then has nothing to attach to.

Fix (see `zed_live_isaac.py:80`):

```python
robot_cfg = PIPER_CFG.copy()
robot_cfg.prim_path = "/World/Robot"
robot_cfg.spawn.merge_fixed_joints = False
```

Disabling the merge keeps every fixed-joint child as its own Xform prim,
so `zed_left_camera_frame_optical` exists in the USD stage and is
addressable by prim path.

## 2. Resolving the optical prim path

Because Isaac Lab namespaces prims under the articulation root, the full
path is not known statically — we search for it:

```python
optical_matches = sim_utils.find_matching_prim_paths(
    f"/World/Robot/.*{OPTICAL_FRAME}"
)
optical_path = optical_matches[0]
```

If this list is empty, `merge_fixed_joints` is still on (or the URDF
changed) — fail loudly rather than silently mounting the camera at the
wrong frame.

## 3. Camera config

```python
cam_cfg = CameraCfg(
    prim_path=f"{optical_path}/front_cam",
    update_period=0.0,                  # render every sim step
    height=120, width=192,              # cheap during iteration
    data_types=["rgb", "distance_to_camera"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=7.34,              # cm (USD units)
        horizontal_aperture=20.955,     # mm
        clipping_range=(0.05, 5.0),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),       # identity — optical frame handles rotation
        convention="ros",
    ),
)
camera = Camera(cam_cfg)
```

Intrinsics match `test_zed_camera.py` so RGB/depth captures are consistent
across scripts. The resolution is deliberately low for fast iteration; bump
it for golden-pair capture or eval.

## 4. App launcher flag

Camera rendering requires:

```bash
uv run python zed_live_isaac.py --enable_cameras
```

The script also force-sets `args_cli.enable_cameras = True` so a forgotten
flag does not give a black viewport.

## 5. Live viewport (GUI only)

A second Omniverse viewport is opened and pointed at the camera prim, so
the operator sees the robot's first-person view alongside the scene view:

```python
from omni.kit.viewport.utility import create_viewport_window

zed_viewport = create_viewport_window("ZED Left Camera", width=384, height=240)
zed_viewport.viewport_api.set_active_camera(f"{optical_path}/front_cam")
```

This is purely a visualization aid — RL/policy code reads tensors from
`camera.data` and does not depend on the viewport.

## 6. Per-step update

The camera must be ticked every sim step to refresh its tensors:

```python
sim.step()
robot.update(dt)
camera.update(dt)        # required, otherwise camera.data is stale
```

## 7. Headless capture path

`test_zed_camera.py` uses the same mount logic without the viewport — it
reads `camera.data.output["rgb"]` and `camera.data.output["distance_to_camera"]`
and writes PNGs to `logs/`. Use that as the template for any offline
dataset capture (e.g. `capture_golden_pairs.py`).

## 8. When the URDF changes

We're still iterating on the URDF (mount rpy, collisions, etc.). Because
`PIPER_CFG` uses `UrdfFileCfg`, Isaac Lab auto-converts URDF→USD on each
spawn and caches the result under `/tmp/IsaacLab/usd_*`. If the cache goes
stale (old USD reused after a URDF edit), clear it:

```bash
rm -rf /tmp/IsaacLab/usd_*
```

Switch to a frozen USD only once the URDF is locked for a long training
run.
