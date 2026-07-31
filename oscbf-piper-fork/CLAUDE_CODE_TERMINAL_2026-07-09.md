# Claude Code Terminal Output - 2026-07-09

Source transcript: `/home/guerbej/.claude/projects/-mnt-data-isaac-so-arm101/23c29bad-42bb-417c-a9db-805cc52b356d.jsonl`

This file contains visible assistant text from the recent Claude Code session. Tool JSON, internal thinking records, and raw command outputs were omitted.

## 2026-07-09T11:00:32.150Z

I'll read the actual perception package definitions and the test script.

## 2026-07-09T11:01:29.752Z

Now the callback itself — try/except wrapper, guarded depth route, and the field-name fix:

## 2026-07-09T11:01:51.756Z

Now verifying with system python3: compile check, then the offline synthetic-image run through the script's own `img_to_np`/`depth_to_np` + detect path.

## 2026-07-09T11:02:00.698Z

System `python3` here is 3.11 — let me check for a python3.10 since ROS Humble targets that.

## 2026-07-09T11:02:08.831Z

`python3` in my PATH is miniconda's 3.11; the ROS-relevant interpreter is `/usr/bin/python3.10`. Re-running both checks with it:

## 2026-07-09T11:02:49.533Z

The synthetic marker wasn't detected at the pose I picked — let me check the package's own tests for a known-good `T_cam_marker` convention.

## 2026-07-09T11:03:27.695Z

Fixed and verified. The only real API mismatch left in `live_detect_test.py` was `det.reproj_error` — the actual `DetectionResult` field is `reprojection_error_px`. Everything else the script referenced was already correct against the package: `marker_id`, `center_px`, `T_cam_marker` all exist with the expected shapes, the `detect_marker(img, K, dist, marker_size)` call matches the real signature `(rgb, K, dist, marker_size_m, dictionary=...)` (right order, meters), and `backproject(det.center_px, z, self.K)` matches `(uv, depth_m, K)`.

Changes to the script (perception/ package untouched):

- **`det.reproj_error` → `det.reprojection_error_px`** in the log line.
- **`on_rgb` is now a thin try/except wrapper** around a new `_process_rgb`; any per-frame exception is logged with a traceback and the node keeps spinning.
- **Depth route hardened**: it snapshots `self.depth` locally (so `on_depth` swapping it mid-frame can't race), keeps the None/bounds/NaN/≤0 guards, and is additionally wrapped in its own try/except that logs a warning and degrades to `d_depth=nan` — so a depth failure still prints the PnP result instead of aborting the frame. The nan-aware `routes diff` computation was also pulled out of the f-string into a plain variable.
- **Run-environment fixes**: the header docstring claimed `.venv/bin/python scripts/live_detect_test.py` — wrong on both counts; it now says system `python3` with the real path (rclpy lives in ROS Humble's python3.10, not the .venv). And `sys.path.insert(0, "src")` only worked from the repo root; it now anchors on `__file__` so the script imports the package from any cwd.

Verification, all under `/usr/bin/python3.10` (note: bare `python3` on this box is miniconda 3.11, so the real ROS interpreter needs the explicit path):

- `py_compile` passes.
- Offline check (no ROS): rendered a synthetic marker via `synthetic.sample_camera_marker_pose` + `render_marker_view`, packed it into fake `Image` messages, and ran it through the script's own `img_to_np`/`depth_to_np` and the exact `_process_rgb` detect logic. Output:

```
id=0 center=(193,60) PnP dist=0.932 m | depth dist=0.930 m | routes diff=0.2 cm | reproj=0.10px
```

PnP distance agrees with the ground-truth pose to <1 cm, both routes agree to 0.2 cm, and the NaN-depth guard was exercised (an all-NaN depth map degrades cleanly instead of crashing). One thing my first attempt surfaced: a marker pose with identity rotation renders mirrored (facing away) and won't detect — if the live test ever shows 0% detection, that's a sign of the marker orientation, not the script.

## 2026-07-09T12:04:30.659Z

I'll start with the script instrumentation, then move to the live ROS graph and the Jetson.

## Task 1: debug print in the test script

## 2026-07-09T12:04:49.705Z

Add the `info_size` init so the debug line can never hit an AttributeError, and compile-check:

## 2026-07-09T12:05:12.758Z

## Task 2: inspect the live ROS graph from the laptop

## 2026-07-09T12:09:42.118Z

The daemon got wedged. Restart it and call the parameter service directly:

## 2026-07-09T12:13:25.955Z

Search results were thin on specific issue numbers — let me query the GitHub issue tracker directly:

## 2026-07-09T12:14:11.053Z

`gh` isn't installed, but the public GitHub search API works unauthenticated:

## 2026-07-09T12:15:05.938Z

A couple more targeted searches, then I'll write up the analysis:

## 2026-07-09T12:15:35.680Z

Now the actual camera_info-filling code and the zedx.yaml grab options:

## 2026-07-09T12:15:52.267Z

One more source check — how `mMatResol` (the publish resolution) is derived:

## 2026-07-09T12:18:20.379Z

Both file tasks are done. Here's the full picture.

## 1. Script patched and verified

`live_detect_test.py` now logs, on every detected frame:

```
[intrinsics] image=WxH camera_info=WxH | marker side=NN.Npx | implied_fx=NNN.N (Z=0.NNN m) vs camera_info fx=NNN.NN
```

`implied_fx = side_px * Z_depth / marker_size`, where `Z_depth` is the depth-route distance when finite and positive, falling back to the tape-measured 0.736 m; NaN side lengths or a zero marker size yield `nan` instead of raising. Verified: `py_compile` passes under `/usr/bin/python3.10`, and the synthetic offline path prints `implied_fx=649.1 (Z=0.930 m) vs true fx=600.00` — the ~8% synthetic gap is expected (the sampled marker is far off-center, where euclidean distance exceeds z, and tilted), so treat the tool as a detector of scale-factor errors, not a calibrator. The div-by-zero guard is exercised in the check too.

## 2. Static analysis of the received K

**What K describes.** fx=fy=183.23, cx=240.9, cy=139.4 → a **480x270** image (2·cx≈482, 2·cy≈279). That's exactly **1920x1080 ÷ 4** — and note 480x270 is *unreachable* from the ZED X native 1920x1200 by any single uniform factor (1200/4 = 300).

**How the wrapper derives publish resolution** (current master, `zed_camera_component_main.cpp`): `pub_w = round(grab_w / pub_downscale_factor)`, same for height — always uniform. And `fillCamInfo` gets intrinsics from `zed->getCameraInformation(mMatResol)`, i.e. the **ZED SDK itself** scales the factory calibration to the publish resolution. So the config that produces this K is:

- `general.grab_resolution: 'HD1080'` (zedx.yaml ships `'HD1200'` as default — so this was changed, or overridden at launch)
- `general.pub_resolution: 'CUSTOM'`
- `general.pub_downscale_factor: 4.0`

and the image that SHOULD accompany this K is 480x270 — which is what we measured live last session. **Dims and principal point are consistent; the discrepancy is in the fx value itself.** ZED X standard-lens fx at 1920-wide is ~730–740, so 183.23 = fx_factory/4 is exactly what the SDK would publish. But the physics (PnP 0.695 vs depth/tape 0.735) implies the received pixels really have fx ≈ 193.8 (≈775 at 1920-wide). Crucially, the depth route being correct means the SDK's *internal* focal length (depth = fx·baseline/disparity) is right — so the error lives in the grab-calibration → published-camera_info path, or the factory calibration entry for the configured mode is stale while depth uses a different (self-calibrated) value. The measured ratio 1.058 is notably *not* a clean 1200/1080 (1.111), 2 or 4 — which argues against a simple crop-vs-scale bug and toward a calibration-entry problem.

**Config keys that matter** — `zed_wrapper/config/common_stereo.yaml` (named `common.yaml` on older 4.x): `general.grab_resolution` (overridden per-model in `zedx.yaml`), `general.pub_resolution`, `general.pub_downscale_factor`, `general.optional_opencv_calibration_file` (if set, published K comes from that file — prime suspect), `general.self_calib`. `region_of_interest` only masks depth/tracking processing; it does not crop or rescale published images.

**Known issues found** (GitHub search + release notes): no ros2-wrapper issue exactly matching "camera_info not scaled with CUSTOM downscale" — the closest are the [Humble-v4.2.x release note](https://github.com/stereolabs/zed-ros2-wrapper/releases) "Fixed wrong range check for `general.pub_downscale_factor`", [PR #391](https://github.com/stereolabs/zed-ros2-wrapper/issues/391) fixing camera_info publishing when no image topic is subscribed, and in the ROS1 wrapper the historical [issue #479 "Intrinsic camera info"](https://github.com/stereolabs/zed-ros-wrapper/issues/479) — published K disagreeing with the calibration file, same defect class as ours.

## Jetson inspection checklist

1. **Wrapper version**: `git -C ~/zed_ws/src/zed-ros2-wrapper describe --tags`. If older than Humble-v4.2.x, the downscale-factor handling predates the range-check fix; anything 4.x-era derives pub size the same way but is worth diffing against master.
2. **Installed config, not src**: read `~/zed_ws/install/zed_wrapper/share/zed_wrapper/config/{common_stereo,zedx}.yaml` (a non-symlink install can diverge from `src`). Record `grab_resolution`, `pub_resolution`, `pub_downscale_factor`.
   - If `grab_resolution: 'HD1200'` → **smoking gun**: 480x270 can't come from 1200p uniformly, so the published pixels went through a crop/scale that K doesn't describe.
   - If `'HD1080'` + `CUSTOM` + `4.0` → config is self-consistent and the suspect shifts to the calibration file (step 5).
3. **Startup log**: the node prints `* Camera grab size -> WxH` and `* Color/Depth publishing size -> WxH` at launch — grab it from the journal/tmux to confirm what actually ran.
4. **Launch overrides**: check how `zed_camera.launch.py camera_model:=zedx` is actually invoked (systemd unit, alias, extra `ros2 launch` args) for parameter overrides that shadow the yaml.
5. **Factory calibration**: `/usr/local/zed/settings/SN<serial>.conf` — compare `[LEFT_CAM_HD1080]` and `[LEFT_CAM_HD1200]` fx against the physics-implied ~775. If the file says ~733 for the mode in use, the calibration entry disagrees with the actual optics (depth stays correct because runtime self-calibration refines it internally) → recalibrate with ZED Calibration, or as an interim measure scale K in *our* estimator by `implied_fx/183.23` via a documented override hook (perception package logic untouched).
6. **Cross-check with the new debug line**: run the patched script at 2–3 distances. A stable `implied_fx ≈ 194` at all distances confirms a pure fx scale error and gives you the exact override factor; if it drifts with distance, the problem is elsewhere (marker size, depth alignment).

Sources: [zed-ros2-wrapper releases](https://github.com/stereolabs/zed-ros2-wrapper/releases), [zed-ros2-wrapper repo/source](https://github.com/stereolabs/zed-ros2-wrapper), [zed-ros-wrapper #479](https://github.com/stereolabs/zed-ros-wrapper/issues/479), [zed-ros2-wrapper #391](https://github.com/stereolabs/zed-ros2-wrapper/issues/391)
