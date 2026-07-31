# HANDOFF — Real Dual-Arm RL Deployment Pipeline (Sim→Real→OSCBF)

Scope: everything this conversation established about going from the trained sim policy
to safe execution on the real dual Pipers. A parallel handoff from the OSCBF conversation
should be merged with this one; sections marked [OSCBF-CONV] are where that detail lives.

---

## 1. Hardware & connection state (verified live)

```
ZED X ──GMSL2──► Jetson Orin ──GbE──► Laptop ──USB-CAN (can0)──► Piper arms
```

- **Jetson:** frl-husky-orin-2204, `frlagx@10.42.0.63` (pwd frl2023), JetPack R36.4.0,
  ZED X driver v1.3.1 + zed_x_daemon running, zedlink QUAD carrier. Network: laptop
  NetworkManager "jetson-link" shared mode (laptop 10.42.0.1, Jetson via DHCP).
- **Camera:** ZED X via zed-ros2-wrapper (humble-v4.2.5-178) in `~/zed_ws`, launched
  `ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zedx`.
  **Locked config: grab HD1080, `pub_resolution: CUSTOM`, `pub_downscale_factor: 2.0`
  → 960×540, fx≈366.** Validated: reproj 0.07–0.17 px, PnP/depth agreement 0.4–0.6 cm,
  ~10 Hz publish, ~20 MB/s. camera_info K is trustworthy (implied-fx residual proved to
  be diagnostic noise — sign flips across modes).
- **CAN:** can0 UP at 1 Mbps; arm broadcasts feedback continuously (IDs 0x2A1–0x2A8
  joint/status block + 0x251/0x252 motor feedback). Reading joints = passive, no enable.
- **Environment landmine:** conda (base) hijacks python3 → ROS code MUST run under
  `/usr/bin/python3` (3.10). piper_sdk 0.6.1 + piper_control 1.5.0 currently live in the
  oscbf conda env (3.11); piper_sdk is being installed into system 3.10 so camera (rclpy)
  and robot (piper_sdk) can share ONE process.

## 2. Existing robot-control stacks (discovered by inventory — do not duplicate)

- **`/mnt/data/oscbf-piper-fork/oscbf/robot_ops/`** — the operator package: gated enable,
  homing, safe run loops. **Validated on hardware 2026-07-07.** Safety invariant: `.enable()`
  lives ONLY in safety.py; every real-motion loop is gated. Any deployment code must go
  through this path — never raw piper_sdk motion calls, never vendor ROS control nodes.
- **`/mnt/data/isaac_so_arm101/deploy/`** — RL deployment backend already scaffolded:
  `piper_real_env.py`, `piper_deploy_policy.py`, etc., importing
  `piper_control.piper_interface` / `piper_init`. [OSCBF-CONV] likely documents its
  safety-layer header and current completeness — merge that here.
- **`/mnt/data/piper_control`** — Google DeepMind's wrapper over AgileX piper_sdk.
- **URDFs:** `/mnt/data/agx_arm_urdf/piper*` (AgileX official, incl. ROS packaging);
  the sim's dual-Piper URDF lives in isaac_so_arm101 (left camera arm + right task arm,
  0.3 m apart on Y).

## 3. The trained policy and its exact deployment contract

- **Checkpoint:** `dual_piper_reach_est_v3` (logs/rsl_rl/…), rsl_rl PPO ActorCritic,
  MLP 51→256→128→12, ELU. Deploy with the DETERMINISTIC mean action.
- **Performance:** 1.25 cm mean / 1.58 cm p95 error to true target (deterministic eval),
  100% success@3cm at trained noise. Envelope (24-cell sweep): passes success@5cm>0.9 up
  to σ=5 cm, bias=3 cm, 10% dropout.
- **Perception acceptance spec (the sim→real contract):** |bias| ≤ 2 cm/axis after
  calibration, σ ≤ 3 cm/axis, detection ≥ 90% while in FOV. Meet this and the checkpoint
  deploys UNMODIFIED.
- **Obs vector (51D, order matters, all deployable):**
  1–6 left joint_pos_rel · 7–12 left joint_vel_rel · 13–18 left last_action ·
  19–24 right joint_pos_rel · 25–30 right joint_vel_rel · 31–36 right last_action ·
  37–39 estimated_target_position (base frame) · 40–42 est_EE_to_target (estimate −
  right_link6 pos, SAME estimate not truth) · 43 estimate_staleness = min(n,30)/30 ·
  44 inter_arm_min_distance · 45–51 left camera optical frame pose (pos+quat wxyz, from
  FK + ANALYTIC offset — see §5 frame rule).
  joint_pos_rel = measured − default pose (left_joint1 default −1.0 rad; other defaults
  in the env cfg). last_action = previous policy output (pre-scaling), maintained by the
  runtime, zeros at start.
- **Actions (12D):** joint-position OFFSETS. target_joints = defaults + action × scale,
  scale 0.5 left / 0.25 right. Policy rate 30 Hz (sim dt 1/60, decimation 2).
- **Estimator semantics the runtime MUST reproduce (sim-identical):** fresh detection →
  estimate = measured point, staleness 0; miss → hold last estimate, staleness +1;
  before first-ever detection → prior = command-box CENTER (workspace prior), staleness
  pinned 30. Trained with 1-step delay and FOV-gated dropout; ~10 Hz camera against
  30 Hz policy ≈ every-3rd-step updates — inside tolerance (dropout was free in the
  sweep) but the DELAY axis was never swept: if behavior looks sluggish, measure
  glass-to-estimate latency; fix = 200–300-iter fine-tune with measured delay.

## 4. The deployment loop (target design, single process, /usr/bin/python3)

```
CameraSource (rclpy subs: rgb/depth/camera_info @ ~10 Hz)   ← ROS kept for camera only
PiperReader  (piper_sdk on can0, passive read, both arms)   ← NO ROS on robot side
     │
 30 Hz loop:
   est = TargetEstimator.update(rgb, depth, left_joints)    ← perception package
   obs = build_obs(...)  # exact §3 layout
   action = policy.mean(obs)                                # torch, deterministic
   safe = OSCBF.filter(action → joint targets)              # [OSCBF-CONV] interface
   robot_ops-gated command path → both arms
```

- Depth route is primary for the estimate (patch-median around detected pixel);
  PnP route = cross-check + calibration only.
- Staged rollout: right arm only at low speed first (camera arm held at default), then
  both arms; speed-up only after clean runs.

## 5. Calibration & frame rules (critical, easy to get wrong)

- **Two transforms coexist, different masters:** the policy's camera-pose OBS (dims
  45–51) uses FK + the ANALYTIC offset the policy trained with —
  `T_link6_optical`: pos **(−0.08374, 0.00111, 0.035)** (X NEGATIVE — a sign bug in an
  early prompt was caught by the repo cross-check), quat wxyz (0.92388, 0, 0, −0.38268).
  The ESTIMATOR's camera→base transform uses the HAND-EYE CALIBRATED value. Never mix.
- Known: the URDF's own mount chain disagrees with the analytic offset (~26 mm Z +
  rotation) — hand-eye is the referee; after solving, check the angle between calibrated
  and analytic optical axes (< 10–15° = pointing behavior safe, else review).
- Calibration corrections go into the estimator TF ONLY — URDF and sim stay nominal.

## 6. Milestone position (H1 ladder) and tooling in flight

- **H1.1 ✅** camera/intrinsics resolved (CUSTOM×2 locked).
- **H1.2–H1.5 in flight:** Claude Code is building `scripts/hw/`:
  `piper_reader.py` (passive joints + radians conversion — VERIFY SDK units, most
  versions 0.001-degree; `--fk` prints T_base_link6 via perception.fk),
  `camera_source.py` (thin class over the ZED topics, pattern from live_detect_test.py),
  `collect_handeye.py` (interactive: ENTER=sample with stillness+reproj gates, live
  pose_set_quality report, 'q'=solve 3 methods + compare vs both priors).
- **H1.3 procedure:** jog left arm to 3–4 poses, fk.py vs tape measure on link6 —
  hunting sign/convention errors (tens of cm), not mm.
- **H1.4:** mount ZED on left arm; world-fixed test = log estimates to CSV while jogging
  the camera arm; the estimated point must not swim (σ over the jog < a few cm).
- **H1.6 bench:** ≥5 markers surveyed by touching with RIGHT arm EE (the robot is the
  ruler), ≥500 samples each, bench.py PASS vs the §3 spec → policy deploys.
- Physical prep needed: rigid ArUco board (DICT_4X4_50, verified 10.0 cm) fixed in
  workspace; hand-eye poses must be ROTATIONALLY diverse (wrist roll/pitch around the
  board, not translations past it).

## 7. OSCBF integration (to merge from the other conversation)

Known from this side: OSCBF is deployment-only (never in training); the policy learned
soft collision avoidance via reward (−10 inter-arm penalty, collisions ≈ 0 in sim); the
filter provides the hard guarantee on: inter-arm collision, self-collision, joint
limits/workspace. Lives in /mnt/data/oscbf-piper-fork (PyBullet-based). Smooth commands
matter for the QP (action_rate penalty was raised partly for this).
[OSCBF-CONV] should supply: the filter's exact input/output interface (joint targets vs
velocities), its rate, how it composes with robot_ops gating, dual-arm configuration
status, and validated-on-hardware state.

## 8. Decisions log (so the other conversation doesn't relitigate)

- ROS2 for CAMERA transport only (wrapper already validated); Piper side = piper_sdk
  direct, no piper_ros — preserves robot_ops safety invariant. ROS-for-Piper can be
  added later without rework (perception package is ROS-free by design).
- CUSTOM×2 (960×540) camera mode locked; NATIVE reserved for future detail-hungry tasks.
- Depth route primary / PnP auditor; no temporal filtering (the policy IS the filter —
  proven by the envelope sweep's σ column).
- Deterministic (mean) actions at deployment; entropy lesson (std grew to 1.35 in
  training) means training metrics UNDERSTATE the deployed policy.
