# Runbook — first camera/perception hardware session

Read this at the rig. Written 2026-08-18 against the tree as it stands.
Companion snapshot with the reasoning and evidence:
`HARDWARE_READINESS_AUDIT_2026-08-18.md`.

Tags on every step: **RO** read-only · **CAM** camera-only · **RR** robot-read ·
**MOTION** commands that move the arm.

---

## READ BEFORE POWERING ANYTHING

1. **Step 6 cannot run yet.** `scripts/hw/collect_handeye.py:925` calls
   `_make_read_only(piper)`, which is not defined in that module (it lives in
   `piper_reader.py:56`). `run_live()` raises `NameError` immediately after
   `ConnectPort()`. One-line fix, deliberately not applied. Steps 0-5 are unaffected and
   are worth running on their own.
2. **Never assume `can0`.** `canN` follows USB enumeration order and has swapped
   repeatedly; at last resolution the camera/LEFT arm was on **`can1`**. Resolve the port
   in step 4 and pass it explicitly everywhere after that.
3. **Run in a real interactive terminal.** `collect_handeye` polls `sys.stdin` with
   `select`; pipes, `nohup` and non-TTY sessions will not work.
4. **Keep `--out` in the current directory.** `save_session` does not create parent
   directories, and the pre-solve write is the first one — pointing `--out` at a
   non-existent directory destroys the whole capture. `mkdir -p` first if you must.
5. **Do not touch** `geometry.py`, `ZED_OPTICAL_OFFSET_*`, or the training constants. The
   hand-eye result goes to the estimator's runtime path only.

---

## Step 0 — power up / do not touch  (no command)

Power the ZED and its host; start the ZED wrapper. Power the Piper arms but **do not
enable, home, reset, or `off`** them yet. Do not start training.

---

## Step 1 — ZED only  (CAM)

```bash
source /opt/ros/humble/setup.bash
ros2 topic hz /zed/zed_node/rgb/image_rect_color
ros2 topic echo --once /zed/zed_node/rgb/camera_info
cd /mnt/data/isaac_so_arm101
python3 scripts/hw/camera_source.py
```

**Success:** all three topics alive; record the publish rate (contract floor is 15 Hz, the
status review recorded 10 Hz); `K` printed; **`d:` field all zeros**; `camera_source`
prints `rgb=WxH`, `K`, and a finite `center depth`.

**If it fails:**
- Topic names differ -> fix them in the runbook and report it; do not edit code mid-session.
- **Non-zero `D`** -> stop and record it. `collect_handeye` forwards `D` into `solvePnP`
  while the deploy path forces zeros, so a non-zero `D` means calibration and deployment
  would use different lens models.
- Depth missing -> do not proceed to step 2, which silently depends on it.

---

## Step 2 — real intrinsics  (CAM)

```bash
python3 src/isaac_so_arm101/perception/live_detect_test.py --marker-size <measured_side_m>
```

Hold the marker roughly fronto-parallel at three tape-measured distances: ~0.3 m, ~0.5 m,
~0.7 m. Read the line:

```
[intrinsics] image=WxH camera_info=WxH | marker side=NN.Npx | implied_fx=NNN.N (Z=0.NNN m) vs camera_info fx=NNN.NN
```

**Check `depth dist=` is a real number first.** If depth is unavailable the script falls
back to a hardcoded `Z = 0.736 m` and `implied_fx` becomes meaningless while still looking
authoritative.

**Success:** `implied_fx / camera_info fx` is **stable across all three distances**. A
stable ratio (~1.058 was the 2026-07-09 figure) is a pure focal-scale error and that ratio
is your `focal_scale`.

**If it fails:** a ratio that **drifts with distance** is not a focal-scale error — suspect
the marker size measurement or depth alignment. Do not proceed to hand-eye; a scale error
cannot be absorbed into a rigid mount and would be banked as one.

**Expect a traceback on Ctrl-C.** Known and harmless (rclpy's own SIGINT handler).

---

## Step 3 — PnP / depth disagreement  (CAM)

Same run as step 2. Read `routes diff=` at each distance.

**Success:** < 1 cm (the A2 threshold from the perception contract).

**If it fails:** ~4 cm means the 2026-07-09 intrinsics defect is still live. Settle step 2
before capturing anything.

---

## Step 4 — Piper joint-feedback liveness  (RR)

Resolve the ports first — this is read-only:

```bash
cd /mnt/data/oscbf-piper-fork
python -m oscbf.robot_ops status
# read the line: [can_ports] resolved by adapter serial: LEFT=canX, RIGHT=canY
```

Then read the camera arm's joints:

```bash
cd /mnt/data/isaac_so_arm101
python3 scripts/hw/piper_reader.py --arm left --can canX
```

**Success:** six non-zero values that **change when you move the left arm by hand**. No
all-zero vector, no frozen constant.

**If it fails:** all-zero or frozen feedback is the open `reset_arm` bug. Power-cycle /
re-home and re-verify here. **Do not capture against it** — the frozen form passes a
stillness check maximally and produces a confidently wrong calibration.

---

## Step 5 — calibration target  (no command)

- **150 mm** `DICT_4X4_50` marker, ID **distinct from the deployment target marker**.
- Rigid flat stock (foam board, or laminate on ply). Paper taped to a table is not flat,
  and every mm of bow becomes a rotation error the solve will bank as a mount.
- White quiet zone at least one marker-cell wide around it.
- **Measure the printed side with calipers to ~0.5 mm** and pass that measured value — not
  the nominal one — as `--marker-size`. A mis-measured side is a pure scale error on every
  translation and is invisible to every gate in the pipeline.
- Place it so 15-20 rotationally diverse wrist poses at **0.20-0.30 m** are reachable
  without approaching a joint limit, the LEFT j6 clamp, or a wall.

---

## Step 6 — hand-eye capture  (RR, plus MOTION for repositioning)

**Blocked until the `_make_read_only` fix is applied — see the top of this file.**

```bash
cd /mnt/data/isaac_so_arm101
python3 scripts/hw/collect_handeye.py --marker-size 0.150 --can canX --out handeye_samples.npz
```

`ENTER` captures a sample. `q` + `ENTER` solves and quits.

**Repositioning between poses is not done by this script** — it never commands motion.
Two options:

- **Physical mode button -> TEACH_MODE -> hand-move.** No motion commands at all, but a
  back-drivable arm may sag past the stillness gate (1e-3 rad over 0.2 s, i.e. 0.057 deg).
  Let go and let it settle before pressing ENTER.
- **`robot_ops jog`.** Rigid holds make the stillness gate trivial, but each jog is a gated
  enable, and the enable path carries the open encoder-zero bug. **Re-run step 4 after
  every enable.**

---

## Step 7 — online checks during capture  (RO)

After each accepted sample the script prints the pose-set quality line. Rotate the wrist
about the fixed marker; do **not** translate the camera across the workspace — the solve
wants rotation diversity, and translating trades detection quality for it.

Rejection messages and what to do:

| Message | Meaning | Action |
|---|---|---|
| `arm moving` | joints moved between the two reads | let it settle, retry |
| `no marker detected` | out of frame, too far, too oblique | move closer / reduce tilt |
| `reprojection error N px > 1.0` | blurred or extremely oblique view | re-take the pose |
| `joint reading is all-zero` | encoder bug | **stop**, return to step 4 |
| `identical to accepted sample N` | arm did not move, encoders frozen — **or you are reading the wrong CAN port** | **stop**, return to step 4 |

Stop at 15-20 poses with `pose set: OK`.

---

## Step 8 — solve  (RO)

`q` + `ENTER`. The solve runs automatically and prints the full report.

**Success:** the verdict block reads `USABLE:`.

**If `NOT USABLE`:** read which axis failed — pre-flip negative control, pose-set
conditioning, or method disagreement (> 2.5 deg / 10 mm) — and re-capture. The transform is
still stored, flagged `usable=False`, and `load_handeye_npz` will refuse to deploy it.
Remember this is a **consistency** verdict, never an accuracy claim.

---

## Step 9 — leave-one-out validation  (RO)

Printed automatically as:

```
--- leave-one-out validation (park, N folds) ---
    held-out translation mm : mean ... median ... max ...
    held-out rotation deg   : mean ... median ... max ...
    worst pose #i: ... (Nx the median); influence ...
    NOTE: evidence, not a gate — this does not feed the usable verdict below.
```

**How to read it:** a worst pose far above the median flags a suspect pose worth
re-capturing. There is deliberately **no threshold** — no acceptance figure for held-out
residual exists for this rig yet, and inventing one would freeze a guess into the pipeline.

---

## Step 10 — save the calibration  (RO)

Automatic, and written twice: samples before the solve, solve merged in after. A solve-side
crash therefore costs a re-solve, never the capture.

Re-solve or inspect offline at any time, with no hardware:

```bash
python3 scripts/hw/collect_handeye.py --solve-from handeye_samples.npz --no-write
python3 -c "import numpy as np; d=np.load('handeye_samples.npz'); print(d['report']); print(d['T_link6_cam'])"
```

---

## Step 11 — leave the session with

- `handeye_samples.npz` — samples, raw `q`, chosen transform, per-method transforms,
  verdict, pose quality, LOO block, report verbatim, capture and solve provenance.
- The `implied_fx` readings at each distance, with the tape values used.
- The measured marker side length.
- The resolved LEFT CAN port.
- The `routes diff` figures.
- The detection rate and the ZED topic publish rate.
- The full terminal log.

---

## Step 12 — what is still NOT validated after this session

- The deployment estimator against a real camera (`TargetEstimator` has never seen one).
- `focal_scale` applied end to end.
- The acceptance spec (`|bias| <= 2 cm/axis`, `sigma <= 3 cm`, detection >= 90 %) — hand-eye
  returns a consistency verdict, not an accuracy one.
- The deploy wiring: no CLI path constructs `EstimatorTargetSource` or calls
  `load_handeye_npz`, so a successful calibration still has nowhere to go automatically.
- The 15 Hz contract floor.
- The single-pixel depth read.
