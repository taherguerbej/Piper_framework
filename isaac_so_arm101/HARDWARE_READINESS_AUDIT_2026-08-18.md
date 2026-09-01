# Camera/perception hardware-readiness audit — 2026-08-18

**Question answered:** are the camera/perception scripts and software we will use on the
real hardware READY for the first hardware session?

**Method:** read-only audit of the current tree. Offline checks only — `pytest`,
`pyflakes`, and one offline `.npz` round-trip written to a scratchpad directory. Nothing
touched CAN, the Piper, the ZED, ROS nodes, or training. No source file was modified.

**This is a snapshot.** It goes stale the moment C-1 below is fixed. The executable part
lives separately in `RUNBOOK_first_hardware_session.md`.

---

## A. READY TO EXECUTE

Code-complete with all offline tests/dry-runs passing.

| Item | Evidence |
|---|---|
| Perception library (`detector`, `geometry`, `fk`, `calibration`, `estimator`, `runtime_calibration`, `synthetic`) | **78 tests pass** — `env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/perception/tests/ -q` |
| Deploy-seam unit tests (`EstimatorTargetSource`) | **8 pass** — conda `oscbf` python, `oscbf/dual_arm/tests/` |
| `collect_handeye.py --dry-run` | PASSED end-to-end: accept/reject + quality report + solve + LOO + persistence + re-solve, 12/12 folds |
| `--solve-from` offline re-solve | Exercised by the dry run and by `test_collect_handeye_loo.py` |
| **Calibration artifact -> runtime consumer** | Proved offline this session: solved `.npz` -> `load_handeye_npz` -> `TargetEstimator` uses the measured transform; `geometry.T_link6_optical()` unchanged; a default estimator still nominal |
| Static integrity of `live_detect_test.py`, `camera_source.py`, `piper_reader.py` | `pyflakes` clean — no undefined names |

## B. READY BUT HARDWARE-UNVALIDATED

Software is prepared; only the rig can confirm the behaviour.

| Item | What only hardware can confirm |
|---|---|
| `camera_source.py` | That the real wrapper publishes those three topics with those encodings. `latest()` has never seen a real frame |
| `live_detect_test.py` | Detection rate, real `implied_fx`, real route disagreement |
| `piper_reader.py` | The 0.001-deg unit convention is verified against SDK *source*, never against a moving arm |
| `TargetEstimator` on real frames | Never run against a camera |
| A2 quality signal | No real-rig distribution for `quality_counts`; the 1 cm threshold is the contract's number, unmeasured here |
| ZED frame rate vs the 15 Hz contract floor | `CAMERA_STATUS_REVIEW_2026-08-18.md` section 3.6 records 10 Hz; unconfirmed |

## C. NOT READY — requires a code change before the first session

### C-1. `collect_handeye.py:925` calls `_make_read_only(piper)`, undefined in that module

```
$ python3 -m pyflakes scripts/hw/*.py src/isaac_so_arm101/perception/*.py
scripts/hw/collect_handeye.py:925:5 undefined name '_make_read_only'
```

It is the **only** undefined name in the entire `scripts/hw/` + `perception/` tree. The
function is defined in `piper_reader.py:56`. `collect_handeye` reaches that module
elsewhere through its own lazy helper `_piper_reader()` (used correctly by `is_arm_still`,
line 165); line 925 does not use it.

**Consequence:** `run_live()` raises `NameError` immediately after `ConnectPort()` succeeds,
before any sample can be captured. The live hand-eye path has never executed on any
machine. Neither `--dry-run` nor any of the 78 tests reaches line 925 — this is exactly the
class of defect a dry-run cannot cover.

**Secondary consequence:** the read-only monkey-patch guard is never installed for the
hand-eye session. The script never calls a motion method, so this is defence-in-depth
rather than an active motion risk.

One-line change. **Deliberately not applied** — this audit was requested read-only.

### C-2. `save_session()` does not create parent directories

`save_session` opens `path.parent / (name + ".tmp")` directly, and `run_live` calls it
*before* the solve with no `try`. `--out some/missing/dir/x.npz` therefore destroys the
entire capture at the moment of saving. Mitigable from the runbook (keep the cwd default,
or `mkdir -p` first) rather than requiring a code change.

## D. BLOCKED BY HARDWARE — no more code needed

- Intrinsics measurement (`implied_fx` at 2-3 distances) — gates everything else.
- Confirming `camera_info.D` is zeros on `image_rect_color`.
- Real PnP/depth route disagreement.
- Joint-feedback liveness after any enable/reset (the open all-zero bug).
- The hand-eye capture itself and its LOO / consistency verdicts.
- Deciding `focal_scale` from the measured ratio.

---

## Component audits

### 1. `live_detect_test.py`

- **Path / command:** `python3 src/isaac_so_arm101/perception/live_detect_test.py --marker-size <m>`
  (system python3 + ROS; `--marker-size` is **required**).
- **Topics:** `/zed/zed_node/rgb/camera_info`, `/zed/zed_node/rgb/image_rect_color`,
  `/zed/zed_node/depth/depth_registered`.
- **Measures:** detection rate, centre pixel, PnP distance, depth-route distance,
  `routes diff`, reprojection px, and the `[intrinsics] ... implied_fx` line.
- **Read-only:** yes, camera-only. No robot import at all — safe with the arms unpowered.
- **Runs without moving the robot:** yes.
- **Hidden assumption, important:** `z_ref` falls back to a **hardcoded 0.736 m** when depth
  is unavailable (`:113-118`). With depth absent, `implied_fx` is computed against a tape
  measurement from a previous session and is meaningless while looking authoritative.
  Confirm `depth dist=` is a real number before trusting any `implied_fx`.
- **Known wart:** catches only `KeyboardInterrupt`, then calls `rclpy.shutdown()`
  unconditionally. A real Ctrl-C surfaces as `ExternalShutdownException` -> traceback plus a
  double shutdown. Cosmetic; measurements are printed live as they are taken.
- **Gap:** logs `K` but never logs `D`. The D-is-zeros check must be done separately.

### 2. `camera_source.py`

- **Topics/types:** as above, `sensor_msgs/Image` + `CameraInfo`.
- **RGB encodings:** `bgra8`/`rgba8` (alpha dropped), `bgr8`/`rgb8` (rgb->bgr flip).
  Anything else raises.
- **Depth:** `32FC1` only, **metres**, no conversion. Anything else raises.
- **camera_info:** K latched on the **first message only**; `dist = msg.d` when non-empty,
  else zeros. `latest()` returns `None` until K *and* rgb have arrived; depth may still be
  `None` afterwards.
- **Exercised against the real wrapper:** **no.**
- **Hidden assumption / real inconsistency:** `collect_handeye` passes `cam.dist` (i.e.
  `camera_info.D`) into `solvePnP`, while `EstimatorTargetSource` deliberately forces
  `dist = zeros` on the rectified topic. **If D is ever non-zero, calibration and deployment
  run different lens models**, and hand-eye banks the difference into the mount.

### 3. `piper_reader.py`

- **Environment:** imports `piper_sdk` at module scope -> system python3, never the `.venv`.
- **Units:** raw ints in 0.001 deg -> `rad = raw * 0.001 * pi/180`, verified against SDK
  source in both directions. Correct.
- **Read-only:** strong. `ConnectPort()` (read-only `Search*` queries) plus `Get*Msgs()`
  getters only, and `_make_read_only()` hard-fails 9 motion/enable/gripper methods.
- **CAN assumption — the biggest silent risk.** `--can` defaults to `can0` for left.
  `DUAL_ARM_CHEATSHEET.md:11,24` records that `canN` follows USB enumeration order, has
  swapped repeatedly, and at last resolution was **LEFT=can1, RIGHT=can0**. `scripts/hw/`
  does **not** use `oscbf/dual_arm/can_ports.py`'s adapter-serial resolution. Reading the
  wrong arm during hand-eye feeds inconsistent (A, B) pairs. It would most likely be caught
  — the duplicate-`q` guard fires when the untouched arm keeps reporting the same pose — but
  the message reads "the encoders are frozen", pointing the operator at the wrong problem.

### 4. `collect_handeye.py`

- **Hardware dependencies:** `rclpy`, `piper_sdk`, `camera_source` (bare import — resolves
  only because the script's own directory lands on `sys.path[0]`), the perception package,
  cv2.
- **Capture sequence:** ENTER -> `is_arm_still` (two reads 0.2 s apart, eps **1e-3 rad**) ->
  `check_joint_reading` (all-zero reject, duplicate-pose reject) -> `detect_marker` ->
  reprojection <= 1.0 px -> accept. `q` -> solve. Samples are written **before** the solve.
- **Guards:** stillness; all-zero `q`; duplicate `q`; reprojection; `pose_set_quality`
  (>= 60 deg max pairwise rotation, axis diversity); pre-flip negative control; method
  disagreement <= 2.5 deg / 10 mm; leave-one-out (evidence only, never a gate).
- **Detector / solver:** the shared `detector.detect_marker` on a single `DICT_4X4_50`
  marker — **first marker found, no ID filter** (`detector.py:79-80`); `park`
  (`CHOSEN_METHOD`, a module constant, not a CLI flag).
- **Save format:** one atomic schema-v1 `.npz` (temp file + `os.replace`) carrying samples,
  raw `q`, the chosen transform, per-method transforms, the verdict, pose quality, the LOO
  block, the report verbatim, and capture/solve provenance kept separate.
- **Consumable by `RuntimeCalibration`:** **yes — proved offline this session.**
- **Blocked by C-1.** Also: `select.select([sys.stdin], ...)` requires an interactive TTY
  (no pipes, no `nohup`), and **the script never moves the arm** — repositioning between
  poses needs a separate motion path.

### 5. `perception/runtime_calibration.py`

Confirmed by reading and by the test suite: `load_handeye_npz` refuses capture-only files,
`usable=False` solves, files with no verdict, malformed transforms, and non-`.npz` files —
each naming the file and a remedy. `focal_scale` touches `fx`/`fy` only. Defaults are exact
no-ops. **Nothing in this module mutates `geometry`, writes a file, or changes what
`T_link6_optical()` returns** — verified by live execution, not only by reading.

### 6. `perception/estimator.py`

- **Depth route:** single centre pixel -> `geometry.backproject` -> base frame.
- **PnP route:** `det.T_cam_marker[:3,3]` -> base frame.
- **Route selection:** depth wins when valid, PnP is the fallback — **unchanged by the
  quality signal**.
- **A2 semantics:** `ok` / `suspect` / `unchecked`, counted in `quality_counts`; reports,
  never rejects; a hold carries the held estimate's quality forward.
- **`focal_scale`** applies to both 3D routes (K resolved once in `__init__`).
- **Limitations acceptable for a first session:** single-pixel depth read; no marker-ID
  filter; no temporal filter (deliberate — the policy trained against unfiltered noise).

### 7. Deployment seam

`EstimatorTargetSource` exists, is documented, and is unit-tested (8 tests) — and has **no
production call site**. `grep` finds only the class definition; `load_handeye_npz` and
`RuntimeCalibration` have **zero non-test callers**.

- Implemented: the class, its calibration parameter, prior/staleness semantics, the frame
  conversion, and the required `offset_left`.
- Designed only: any CLI path that selects it.

`CAMERA_STATUS_REVIEW_2026-08-18.md` section 3.7 ("nothing consumes a hand-eye result") is
now **half stale** — the estimator does follow a measured mount. What is missing is the
wiring that hands it one.

---

## Dependency check

| Risk | Finding |
|---|---|
| Missing package | None. System python3.10 on this host has `rclpy`, `piper_sdk`, `cv2 4.8.1`, `sensor_msgs`, `numpy`, `scipy`; `/opt/ros/humble` present |
| Wrong Python environment | **Docstrings conflict**: `piper_reader` / `collect_handeye` say "run on the Jetson", `live_detect_test` says "the laptop". This host (x86_64, `guerbej-Crosshair`) has the full stack. Confirm where `canN` actually appears |
| Missing `piper_sdk` | Present in system python3 only, not the `.venv` — as designed |
| Wrong ROS topic | Names hardcoded and consistent across all three scripts; unverified against the live wrapper |
| Wrong image encoding | bgra8/rgba8/bgr8/rgb8 handled, anything else raises |
| Wrong depth units | `32FC1` metres assumed, anything else raises |
| camera_info assumptions | K latched on first message; **D forwarded into PnP by the calibration path but forced to zeros by the deploy path** |
| Missing output directory | **Real hazard** — see C-2 |
| Saved but not loadable | **Disproved** — full round-trip verified offline |
| Result produced but no consumer | **Partly true** — the loader and target source work and are tested, but nothing in production constructs them |
| Module unavailable in the intended environment | `camera_source` imported bare — fine as `python3 scripts/hw/collect_handeye.py`, would break under `-m` or an unusual cwd |
| Safety prompt / reset that could move or enable the arm | **None in the perception scripts.** `collect_handeye` and `piper_reader` never command motion. C-1 means the monkey-patch guard is not installed in `collect_handeye` (inert, but noted). All motion risk sits in the separate `robot_ops` repositioning path |

---

## Architectural invariants — all seven preserved

1. `LEFT_LINK6_TO_OPTICAL_POS/QUAT` unchanged; `T_link6_optical()` still returns the
   training constant — verified by live execution.
2. `DualPolicyObsBuilder._left_camera_pose_world` uses `_geometry.T_link6_optical()` —
   nominal.
3. A measured transform reaches only `TargetEstimator.T_link6_cam`, parameter-passed.
4. `RuntimeCalibration()` defaults to `T_link6_cam=None`, `focal_scale=1.0`; the nominal
   path is byte-identical while a calibration is live (asserted by tests).
5. A2 reports; route selection and `valid` untouched; `quality_counts` accumulates.
6. No EMA/Kalman anywhere in `estimator.py`.
7. Deployment and calibration detectors remain separate — structurally, not merely by
   convention: `DetectionResult` is single-marker shaped and the estimator needs
   `center_px`, which no board detector can supply.

---

## HARDWARE READINESS

- **Overall: NOT READY** — one line of code stands between this stack and a session (C-1).
  Everything else is READY WITH HARDWARE VALIDATION.
- **First safe action:** ZED-only topic check with the arms unpowered
  (`ros2 topic hz` + `scripts/hw/camera_source.py`). Zero robot involvement.
- **First hardware-dependent unknown:** whether `implied_fx / camera_info fx` is a stable
  ~1.058 or drifts with distance — that answer decides whether hand-eye measures a mount or
  a mount plus a lens.
- **Biggest remaining software blocker:** `collect_handeye.py:925`
  `NameError: _make_read_only` — the live capture path aborts right after `ConnectPort()`
  and has never run.
- **Biggest remaining physical/calibration risk:** capturing against the **wrong CAN port**.
  `--can` defaults to `can0`; the rig's own cheatsheet last resolved LEFT to `can1`, and
  `scripts/hw/` does not use the serial-based resolver. The failure surfaces as a misleading
  "encoders are frozen" rejection.

| Component | Status | Evidence | Hardware needed? | Blocking? |
|---|---|---|---|---|
| perception library | READY | 78 tests pass | no | no |
| `live_detect_test.py` | READY, unvalidated | pyflakes clean; never run live | yes | no |
| `camera_source.py` | READY, unvalidated | pyflakes clean; never seen a real frame | yes | no |
| `piper_reader.py` | READY, unvalidated | read-only guard + SDK-source unit check | yes | no |
| `collect_handeye.py --dry-run` / `--solve-from` | READY | dry run PASSED; C1 tests | no | no |
| `collect_handeye.py` live capture | **NOT READY** | `:925` undefined `_make_read_only` | yes | **YES** |
| CAN port selection | **NOT READY (procedural)** | default `can0`; cheatsheet LEFT=`can1`; no serial resolution in `scripts/hw/` | yes | **YES** |
| `runtime_calibration.py` | READY | npz -> estimator round-trip proved offline | no | no |
| `estimator.py` | READY, unvalidated | 78 tests; never seen a camera | yes | no |
| deploy seam wiring | DESIGNED ONLY | class tested (8), zero production callers | no | not for this session |
| intrinsics (review 3.1) | BLOCKED BY HARDWARE | only record is a 5.8 % defect | yes | **YES (gates hand-eye)** |
| `camera_info.D` handling | UNRESOLVED | calibration forwards D, deploy forces zeros | yes | no (check on the day) |
