# Workspace Ground Truth — Piper sim-to-real RL + OSCBF deployment stack

Audit date: 2026-07-16. Read-only static audit — no hardware, no GPU/sim launch, no CAN.
Every claim below is cited `file:line`. Where the files don't resolve a question it is marked
**UNKNOWN — needs live check**.

## Note on scope discovery

`/mnt/data` itself is the git repository root (`git rev-parse --show-toplevel` from both
`/mnt/data/oscbf-piper-fork` and `/mnt/data/isaac_so_arm101` returns `/mnt/data`). There is one
commit, `a02eb56 "Initial commit: Piper sim-to-real RL + OSCBF deployment stack"`, remote
`https://github.com/taherguerbej/Piper_framework.git`, branch `main`. `oscbf-piper-fork` and
`isaac_so_arm101` are **not** independent repos — they are subdirectories of one monorepo. This
directly confirms `SESSION_NOTES_2026-07-07_robot_ops.md:76-78` ("the fork directory isn't its
own git repo — git resolves to a repo rooted at /mnt/data"), which was itself flagging this as a
problem to fix; a single commit was made afterward but the tree is still almost entirely
uncommitted (see Q8).

Four handoff-style documents were found and cross-referenced (the task brief named three; a
fourth, older, more specific one exists and was included since it directly bears on Q1/Q3):
- `/mnt/data/oscbf-piper-fork/HANDOFF_real_robot_control.md`
- `/mnt/data/oscbf-piper-fork/SESSION_NOTES_2026-07-07_robot_ops.md`
- `/mnt/data/oscbf-piper-fork/EXPLORATION_hw_stack.md`
- `/mnt/data/oscbf-piper-fork/CLAUDE_CODE_TERMINAL_2026-07-09.md`
- `/mnt/data/oscbf-piper-fork/oscbf/HANDOFF_dual_arm_oscbf.md` (extra, in-scope: lives under
  `oscbf/`, is the direct predecessor of `HANDOFF_real_robot_control.md`)

---

## 1. Verdict table

| # | Question | Verdict |
|---|---|---|
| Q1 | Policy contract | RESOLVED |
| Q2 | Action-space bridge gap | RESOLVED |
| Q3 | Dual-arm real env | RESOLVED |
| Q4 | robot_ops state | RESOLVED |
| Q5 | OSCBF dual config | RESOLVED |
| Q6 | Perception / hand-eye tooling | RESOLVED |
| Q7 | Environments & interpreters | PARTIAL (one item UNKNOWN — see below) |
| Q8 | Orphans & surprises | RESOLVED |

---

## 2. Q1 — Policy contract

### Checkpoint
Directory: `/mnt/data/isaac_so_arm101/logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/`
- Iteration checkpoints `model_0.pt` … `model_1499.pt` (final), each ≈1,145,147–1,145,205 bytes,
  last write `model_1499.pt` Jul 3 13:15.
- Exported deployment artifacts (built later than training): `exported/policy.pt` (201,586 B,
  Jul 14 13:22) and `exported/policy.onnx` (191,944 B, Jul 14 13:22).
- `params/agent.yaml`: `experiment_name: dual_piper_reach_est_v3`, `max_iterations: 1500`.
- Loaded `model_1499.pt` with `torch.load(..., map_location='cpu')` (CPU-only, no `.eval()`/
  forward pass) purely to print `state_dict` shapes: `actor.0.weight (256, 51)` … `actor.4.weight
  (12, 128)` → **input dim 51, output dim 12**, confirming the 51D obs / 12D action contract
  below by direct inspection of the trained weights.

### Action space
`/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/dual_piper_teacher_joint_pos_env_cfg.py:59-70`:
```
self.actions.left_arm_action = base_mdp.JointPositionActionCfg(
    asset_name="robot", joint_names=["left_joint.*"], scale=0.5, use_default_offset=True)
self.actions.right_arm_action = base_mdp.JointPositionActionCfg(
    asset_name="robot", joint_names=["right_joint.*"], scale=0.25, use_default_offset=True)
```
**Joint-position offsets**, `target = default + action * scale`, scale **0.5 left / 0.25 right** —
confirmed. (Note: the sibling task `dual_piper_visual_reach_env_cfg`/`dual_piper_joint_pos_env_cfg.py:70-77`
uses scale 0.5 for **both** arms — that is a *different* gym env (`Isaac-Dual-Piper-Visual-Reach-v0`,
camera-in-the-loop CNN variant), not the v3 checkpoint's env. Do not confuse the two.)

Gym registration for the v3 env: `/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/__init__.py:9-19`,
id `Isaac-Dual-Piper-Teacher-Reach-v0` → `dual_piper_teacher_joint_pos_env_cfg:DualPiperTeacherJointPosEnvCfg`.

### Observation layout (51D, verbatim from cfg)
`/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/dual_piper_teacher_env_cfg.py:128-201`
(`ObservationsCfg.PolicyCfg`), in declaration order:
1. `left_joint_pos_rel` (6) — `reach_mdp.joint_pos_rel`, Unoise ±0.01 (line 133-137)
2. `left_joint_vel_rel` (6) — Unoise ±0.01 (138-142)
3. `left_last_action` (6) (143-145)
4. `right_joint_pos_rel` (6), Unoise ±0.01 (147-151)
5. `right_joint_vel_rel` (6), Unoise ±0.01 (152-156)
6. `right_last_action` (6) (157-159)
   — items 1-6 sum to 36D "both arms: joint_pos_rel, joint_vel_rel, last_action"
7. `estimated_target_position` (3) — `teacher_mdp.estimated_target_position` (163-175)
8. `est_ee_to_target` (3) — `teacher_mdp.estimated_ee_to_target` (176-179)
9. `estimate_staleness` (1) (180)
10. `inter_arm_min_distance` (1) (181-187)
11. `left_camera_frame_pose` (7) (188-195)

36+3+3+1+1+7 = **51**, matches the checkpoint's actor input dim (51) exactly.

`left_joint1 = -1.0` default: set in
`/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/dual_piper_teacher_joint_pos_env_cfg.py:34-41`
(`joint_pos["left_joint1"] = -1.0`), and randomized at reset over `(-0.6, 0.6)` offset from that
default at `:75-83`.

### Policy rate
`sim.dt = 1.0/60.0`, `decimation = 2` →
`/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/dual_piper_teacher_env_cfg.py:312,316`
and confirmed in the trained run's own `params/env.yaml:80` (`decimation: 2`) and the sim
config block (`dt: 0.016666666666666666`). **Effective control rate = 1/(1/60 × 2) = 30 Hz.**

### Deployment-side obs builder / policy loader
`/mnt/data/isaac_so_arm101/deploy/` — file-by-file:
- `piper_deploy_policy.py` (283 lines) — real-robot RL deploy node for the **single-arm 7-DOF
  LIFT** policy (25D obs, 7D action incl. gripper); contains the position→velocity bridge
  (see Q2).
- `piper_deploy_reach.py` (250 lines) — real-robot RL deploy node for the **single-arm 6-DOF
  REACH** policy (29D obs incl. `joint_vel_rel`, 6D action, no gripper); docstring flags it as
  **sim-only** because real Piper velocity readout is unreliable.
- `piper_real_env.py` (288 lines) — hardware backend (v2) for the single arm; mirrors the sim
  env interface (`get_joint_state/apply_control/enable/disable/emergency_stop`).
- `capture_golden_pairs.py` (102 lines) — dumps (obs, action) pairs from Isaac for
  `Isaac-Piper-Reach-v0` to bit-verify the standalone loader.
- `cbf_smoke_test.py` (68 lines) — builds `oscbf.core.manipulator.load_piper()` + a CBF config
  and smoke-tests the filter at the default pose.
- `reach_policy_smoke_test.py` (108 lines) — loads
  `.../piper_reach/2026-06-11_14-13-41/exported/policy.pt` and replays it against a fixed target.

**None of these six files reference `dual_piper`, `dual_arm`, the 51D obs contract, or
`dual_piper_reach_est_v3`** (`grep -rln "dual_piper\|dual_arm\|51\b\|est_v3" deploy/*.py` →
no hits). **There is no deployment-side obs builder or policy loader for the v3 dual-arm
checkpoint anywhere in scope.** This is the single largest finding of this audit — see Gap List.

### Old single-arm checkpoint (run `2026-06-11_14-13-41`, pitch=90 quirk)
Still actively referenced, not dead:
- `/mnt/data/isaac_so_arm101/deploy/reach_policy_smoke_test.py:37` — hardcodes
  `"2026-06-11_14-13-41/exported/policy.pt"`.
- `/mnt/data/oscbf-piper-fork/SESSION_NOTES_2026-07-07_robot_ops.md:85` and
  `/mnt/data/oscbf-piper-fork/HANDOFF_real_robot_control.md:330-331` both cite it as the
  policy to plug into `robot_ops` (not yet done — `run policy` subcommand doesn't exist, see Q4).
- `/mnt/data/oscbf-piper-fork/oscbf/HANDOFF_dual_arm_oscbf.md:76-77,371-372` — same quirk,
  same instruction (`--goal-pitch 90.0`).
This checkpoint and the v3 dual-arm checkpoint are **two entirely different policies** (single
6-DOF arm, 29D obs / 6D act vs dual 12-DOF, 51D obs / 12D act) — none of the handoffs conflate
them, but a future reader easily could; flagged explicitly.

---

## 3. Q2 — Action-space bridge gap

The OSCBF safety filter (`cbfpy.CBF.safety_filter`) takes `qdot_des`; every RL policy in this
repo (old single-arm and new v3 dual-arm) outputs joint-**position** offsets. A bridge already
exists — twice — but only for the **single arm**:

1. `/mnt/data/isaac_so_arm101/deploy/piper_deploy_policy.py:59,62,244`:
   ```
   # Velocity bridge gain: qdot_des = K_BRIDGE * (q_des - q).
   K_BRIDGE = 5.0
   ...
   qdot_des = K_BRIDGE * (q_des_arm - q)
   ```
   Rates: `POLICY_DT = 0.02` (50 Hz, line 54) / `CONTROL_DT = 0.01` (100 Hz, line 55) —
   `policy_every = int(round(POLICY_DT/CONTROL_DT))` = 2 (line 230). This is a fixed-gain P
   bridge running the CBF filter at 2× the policy rate.
2. `/mnt/data/oscbf-piper-fork/oscbf/sim_to_real/control_loop.py:118-130`, generic
   `joint_space_p_controller(q_target, kp=1.0, qdot_clip=None)`:
   `qdot_des = kp * (q_target - q)`, optionally clipped — used for a single constant target
   (e.g. `run_real.py:101-108`), not for a per-timestep policy output stream.
   `homing.py:51` reuses this exact function for the HOME move.

**What exists:** a validated single-arm position→velocity P-bridge pattern (two independent
implementations, same math, `K=5.0` / configurable `kp`).
**What must be built:** a 12-DOF (two-arm) version of this bridge, hung off two `PiperRealEnv`-
like backends (one per CAN bus — see Q3), reading the v3 policy's 12D position-offset output at
30 Hz and driving `DualPiperFullConfig.safety_filter` (12-DOF CBF, Q5) at some higher rate. No
code doing this exists anywhere in scope.

---

## 4. Q3 — Dual-arm real env

`/mnt/data/oscbf-piper-fork/oscbf/dual_arm/dual_env.py:139-146`:
```python
def make_dual_env(backend="sim", **kwargs):
    """Factory mirroring make_env. 'real' will load DualPiperRealEnv later."""
    if backend == "sim":
        return DualSimPiperEnv(**kwargs)
    elif backend == "real":
        raise NotImplementedError(
            "DualPiperRealEnv (two CAN buses) not built yet - sim first.")
    raise ValueError(f"unknown backend '{backend}'")
```
Confirmed: `backend="real"` still raises `NotImplementedError`. `DualSimPiperEnv` (line 25) is a
PyBullet-backed dual-arm sim env (used by `dual_arm/zed_live.py`, `run_dual_smoketest.py`,
`run_dual_filtered.py`, `run_dual_cam.py`).

`oscbf/robot_ops/dual_env.py` **does not exist** (`find ... -maxdepth 1 -name "dual_env.py"` under
`robot_ops/` → no result). `robot_ops` is single-arm only end to end (see Q4).

No code anywhere in scope handles two CAN buses or instantiates two `PiperInterface`s
simultaneously. `grep -rln "PiperInterface(" oscbf/` hits only single-instance construction sites
in `core/piper_real_env.py`, `sim_to_real/piper_real_env*.py`, `robot_ops/config.py` (default
`CAN_PORT_DEFAULT = "can0"`, `/mnt/data/oscbf-piper-fork/oscbf/robot_ops/config.py:53`),
`robot_ops/preflight.py`, `robot_ops/mirror.py`, `sim_to_real/mirror_real_in_sim.py`,
`startup.py`, `first_motion.py`. `SESSION_NOTES_2026-07-07_robot_ops.md:79-82` names this
explicitly as backlog item 6: *"CAN topology (can0+can1 vs node IDs) still undecided."*
Confirms current code state — nothing has been built since that note.

`piper_connect.find_ports()` — `/mnt/data/piper_control/src/piper_control/piper_connect.py:17-20`:
```python
def find_ports() -> list[tuple[str, str]]:
  """Return a list of (interface, usb_address) pairs."""
  _check_dependencies()
  return _get_can_interfaces()
```
Structurally: **a `list[tuple[str, str]]`**, each tuple `(iface_name, usb_bus_address)`, built by
`_get_can_interfaces()` (`piper_connect.py:112-131`) via `ip -br link show type can` +
`ethtool -i <iface>` (parsing `bus-info`). Static read only — not executed.

---

## 5. Q4 — robot_ops state

### `.enable(` invariant
`grep -rn "\.enable(" oscbf/` (excluding `__pycache__`) hits:
- **Inside `robot_ops/`**: only `safety.py:44,76` (both inside `gated_enable`), plus a
  docstring comment at `safety.py:1,12-13` stating the invariant. **Invariant holds.**
- **Everywhere else** (all flagged as archive, per instructions): `sim_to_real/startup.py:64`,
  `sim_to_real/run_filtered_box_self_ext_col_v3.py:156`,
  `sim_to_real/run_filtered_random_self_ext_col_v2.py:211`,
  `sim_to_real/piper_real_env_v0.py:111` (string only, not a call),
  `sim_to_real/run_filtered_random.py:142`, `run_filtered_random_table.py:156`,
  `first_motion.py:64`, `run_filtered_random_self_ext_col_v4.py:153`,
  `"run_filtered_random (copy).py":124`, `run_filtered_sinusoidal_self_ext_col_v3.py:143`,
  `run_filtered_smooth.py:227`, `run_filtered_random_self_ext_col_v0.py:162`,
  `run_filtered_random_self_ext_col_v3.py:140`, `run_real.py:95`,
  `run_filtered_random_self_ext_col.py:211`, `run_filtered_smooth_v0.py:225`,
  and `core/piper_real_env.py:100`, `sim_to_real/piper_real_env.py:117` (both are error-message
  *strings* mentioning `.enable()`, not calls). All are under `sim_to_real/` or `core/`, matching
  `README_OPERATIONS.md`/`SESSION_NOTES_2026-07-07_robot_ops.md:81-82`'s framing of `sim_to_real/`
  as a "read-only archive."

### Three pending patches
(a) **safety.py TimeoutError handling** — APPLIED.
`/mnt/data/oscbf-piper-fork/oscbf/robot_ops/safety.py:75-88`: `gated_enable` wraps `env.enable()`
in `try/except TimeoutError`, falls back to `_streamed_enable_recovery(env)` (lines 91-143,
firmware-1.6 streamed mode-switch workaround), matches the exact bug description in
`SESSION_NOTES_2026-07-07_robot_ops.md:39-46` ("streamed recovery added, untested" per user's own
memory note — code confirms it exists; hardware validation status remains
**UNKNOWN — needs live check**, consistent with backlog item 2 at
`SESSION_NOTES_2026-07-07_robot_ops.md:66-69`).

(b) **homing.py per-joint residual printout on shortfall** — APPLIED.
`/mnt/data/oscbf-piper-fork/oscbf/robot_ops/homing.py:78-87`: on failure to reach home within
`tol`, prints `mean per-joint filter deflection`, `per-joint residual (home - actual)`, and
`most-stalled joint: j{n}` with its residual and mean deflection.

(c) **Intervention report separating accel-limiter clips from CBF deflection** — APPLIED.
`/mnt/data/oscbf-piper-fork/oscbf/robot_ops/runners.py:70-174`: docstring explicitly
distinguishes `qdot_safe - qdot_des` ("the barrier's own intervention") from
`qdot_cmd - qdot_safe` ("the H7 slew clamp's intervention"); tracks `cbf_deflections` and
`accel_clips` as separate lists (lines 77, 98, 102), reports median/p95/max for each
independently (lines 147-174, `"=== filter intervention report ==="`).

### `_q_setpoint` count
`grep -c "_q_setpoint" /mnt/data/oscbf-piper-fork/oscbf/sim_to_real/piper_real_env.py` → **11**.
This matches `SESSION_NOTES_2026-07-07_robot_ops.md:19-20`'s own claim
("`PiperRealEnv`... verified current (`grep -c "_q_setpoint"` = 11)") — not stale.

---

## 6. Q5 — OSCBF dual config

### Alpha (class-K gain)
- Dual config: `/mnt/data/oscbf-piper-fork/oscbf/dual_arm/dual_config.py:47`:
  `alpha_gain=15.0` (constructor default). Confirms expected **15**.
- Single-arm hardware config: `/mnt/data/oscbf-piper-fork/oscbf/robot_ops/config.py:32,40,48`:
  `BarrierSet.alpha_gain: float = 10.0` (dataclass default, line 32); `SMOOTH_BARRIERS`
  (line 37-41) uses `alpha_gain=10.0`; `RANDOM_BARRIERS` (line 45-49) — the one flagged
  "Handoff tuning study: alpha ~ 4 (3-8 acceptable band) for hardware" (line 44) — uses
  **`alpha_gain=4.0`**. Confirms expected **~4** (the RANDOM_BARRIERS/hardware-tuned value,
  not the default dataclass value of 10, which is the smooth-demo value).

### ZED X collision spheres
Present and integrated, not "in progress." `/mnt/data/oscbf-piper-fork/oscbf/core/piper_collision_model.py`:
- Dense (obstacle-avoidance) model: `link6_pos` (lines 49-58) has 7 spheres total per arm —
  2 gripper spheres + **5 "ZED bar" spheres** (radius 0.022, lines 53-57, 60-68), commented
  "Spheres 4-6: wrist/gripper... Spheres 7-11: ZED bar along the mount diagonal" (lines 142-145,
  in the reduced-model section, describing the analogous split).
- Reduced self-collision model: `link6_pos_sc` (lines 147-157) mirrors this with 8 spheres
  (3 gripper + 5 ZED, radius 0.031, lines 159-169).
- Total dense spheres per arm: link1(1)+link2(3)+link3(3)+link4(1)+link5(2)+link6(7) = **17**.

URDF camera link: `/mnt/data/isaac_so_arm101/src/isaac_so_arm101/robots/piper_description/piper.urdf:296-376`
has a `zed_camera_link` → `zed_camera_center` → `zed_left/right_camera_frame[_optical]` chain
(link names literally say "zed", not "realsense"); the dual-arm URDF
`/mnt/data/isaac_so_arm101/src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf:292-369` has the
equivalent `left_zed_*` chain. **The URDF camera link is switched to ZED**, consistent with the
collision-model comments. (Whether it is specifically "ZED **X**" vs another ZED SKU is not
determinable from link names alone — the intrinsics used in
`dual_piper_visual_reach_env_cfg.py`/training cfg, e.g. `focal_length=7.34,
horizontal_aperture=20.955` — **UNKNOWN which physical ZED SKU these correspond to without a
datasheet cross-check**, flagged but not blocking.)

### Inter-arm barrier count and margin
`/mnt/data/oscbf-piper-fork/oscbf/dual_arm/dual_config.py:38`: `INTER_ARM_SAFETY_MARGIN = 0.03`
(3 cm). `h_inter` computed at lines 109-116: every left dense sphere vs every right dense sphere,
world frame — `d = jnp.linalg.norm(pL[:,None,:] - pR[None,:,:], axis=-1)` then
`.reshape(-1)`. With 17 dense spheres per arm (see above): **17 × 17 = 289 inter-arm barrier
constraints**, each `h = |pL-pR| - (rL+rR) - 0.03`.

---

## 7. Q6 — Perception / hand-eye tooling (H1 ladder)

### scripts/hw/
All three exist under `/mnt/data/isaac_so_arm101/scripts/hw/`, all **complete with CLI**
(not stubs):
- `piper_reader.py` (130 lines) — "H1.2 — passive Piper joint reader. READ ONLY, never sends a
  motion command" (line 1). Has `argparse` CLI (`main()` at line 84), `--arm`, `--can`, `--fk`
  flags. Documents SDK raw-unit conversion (`RAW_TO_RAD = 0.001 * math.pi / 180.0`, line 27) and
  a `_make_read_only()` guard that monkey-patches motion/enable/gripper methods to hard-fail.
- `camera_source.py` (115 lines) — "H1.2 — thin ROS2 subscriber over the existing ZED wrapper
  topics" (line 1). `CameraSource(Node)` class (line 36) subscribing rgb/depth/camera_info
  topics; `main()` at line 80 with a standalone 2 Hz test mode.
- `collect_handeye.py` (312 lines) — "H1.5 — interactive hand-eye calibration data collection
  (eye-in-hand, left arm)" (line 1). Full interactive capture loop (`run_live` at line 226),
  AX=XB solve via tsai/daniilidis/park, `--dry-run` mode against synthetic renders
  (`run_dry_run`), `main()`/argparse at line 296.

### TargetEstimator
Lives at `/mnt/data/isaac_so_arm101/src/isaac_so_arm101/perception/estimator.py`. Implements the
sim-identical semantics exactly as specified:
- fresh detection → `staleness = 0` (`estimator.py:115-117`, `Estimate(..., valid=True,
  staleness=0, ...)` at 119-127)
- miss after first detection → hold last valid estimate, `staleness += 1`
  (`estimator.py:73-77`: `if self._acquired: self._staleness += 1; point = self._last_point_base;
  route = "hold"`)
- pre-first-detection (miss, never yet acquired) → box-center/configurable prior point,
  staleness **pinned** at `STALENESS_CAP` (`estimator.py:46,63-66,78-81`:
  `STALENESS_CAP = 30`; `reset()` sets `self._staleness = self.STALENESS_CAP`; the `else` branch
  on a miss before acquisition re-pins `self._staleness = self.STALENESS_CAP`, `point =
  self.prior_point_base`, `route = "prior"`).
Docstring (`estimator.py:1-20`) explicitly states it mirrors
`isaac_so_arm101.training.mdp.dual_piper_teacher_obs.estimated_target_position`'s staleness
semantics, and explicitly does NOT replicate the sim's 1-step observation delay (deliberate,
explained at lines 12-16) and does NOT add temporal filtering (deliberate, lines 18-20).

### Two camera transforms
1. **Analytic `T_link6_optical`**: constant defined in two places that a CI test
   (`perception/tests/test_geometry.py`) keeps in sync —
   - `/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/dual_piper_teacher_env_cfg.py:64-65`:
     `ZED_OPTICAL_OFFSET_POS = (-0.08374, 0.00111, 0.035)`,
     `ZED_OPTICAL_OFFSET_QUAT = (0.92388, 0.0, 0.0, -0.38268)` — the training-authoritative
     source, consumed by the obs term at `dual_piper_teacher_env_cfg.py:163-175` (which feeds
     the checkpoint currently deployed... nowhere, per Q1).
   - `/mnt/data/isaac_so_arm101/src/isaac_so_arm101/perception/geometry.py:53-54`:
     `LEFT_LINK6_TO_OPTICAL_POS = (-0.08374, 0.00111, 0.035)`,
     `LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ = (0.92388, 0.0, 0.0, -0.38268)` — copied from the above
     and declared authoritative for the real perception stack (`geometry.py:180`,
     `T_link6_optical()`), consumed by `estimator.py:92-93`
     (`T_base_optical = T_base_link6 @ geometry.T_link6_optical()`).
   `geometry.py:36-39` self-documents a resolved discrepancy: an earlier spec (a "CC_Prompt")
   said `+0.08374` (positive X); the actual training constant is `-0.08374`X; "repo wins."
2. **URDF-composed chain** (a second, independent, NOT bit-identical estimate): composing
   `dual_piper.urdf`'s fixed-joint chain `left_link6 → left_zed_mount_joint →
   left_zed_camera_center_joint → left_zed_left_camera_joint →
   left_zed_left_camera_joint_optical` gives `pos ≈ (-0.0795, 0.0054, 0.061)` per
   `geometry.py:41-49` — ~4-5 mm off in X/Y and **~26 mm off in Z** from the analytic constant,
   with a different rotation (the URDF chain includes an optical-axis-swap rotation the
   analytic constant lacks). `geometry.py:49-50` flags this gap as "worth a hardware sanity
   check once the real ZED mount is measured" — **not yet done, UNKNOWN — needs live check.**
3. **Calibrated hand-eye transform on disk**: **does not exist**. `collect_handeye.py` would
   write `handeye_samples.npz` / a solved `T_link6_cam` on a live run, but
   `find / -iname "handeye_samples*" -o -iname "*handeye_result*"` (within permission) and a
   `find /mnt/data -iname "*.npz"` filtered for hand/eye/calib terms returned nothing. Hand-eye
   calibration has not yet been run and captured in this workspace.

---

## 8. Q7 — Environments & interpreters

### Conda envs under `/mnt/data/miniconda3/envs/`
Two: `env_isaaclab`, `oscbf`.
- `oscbf` (python 3.11, `lib/python3.11`): has `piper_sdk` and
  `piper_control-1.5.0.dist-info` installed
  (`/mnt/data/miniconda3/envs/oscbf/lib/python3.11/site-packages/piper_sdk`,
  `.../piper_control-1.5.0.dist-info`), plus `cbfpy-0.0.1`, `jax-0.4.30`, `jaxlib-0.4.30`,
  `oscbf-0.0.1` (the OSCBF package itself, editable-installed). This is the env the deploy
  docstrings mean by "conda activate oscbf" (`piper_deploy_policy.py:27` etc.). No `rclpy` in
  this env.
- `env_isaaclab` (python 3.11, `lib/python3.11`): has `isaaclab-0.54.3` (editable),
  `isaaclab_assets-0.2.4`, `isaaclab_contrib-0.0.2`, `isaaclab_mimic-1.0.16`, `isaaclab_rl-0.5.1`
  — a **different, older** IsaacLab version (0.54.3) than the one `isaac_so_arm101` actually
  uses (2.3.0, see below). `grep -rln "env_isaaclab"` across both `oscbf-piper-fork` and
  `isaac_so_arm101` returns **no hits** — nothing in scope references this env by name; it
  appears to be an orphaned/earlier setup. Not used by the current training pipeline.

### `isaac_so_arm101`'s actual interpreter
`/mnt/data/isaac_so_arm101/.venv` (uv-managed venv, **not** a conda env), Python 3.11.15
(confirmed via `.venv/bin/python3 --version`). Has `isaaclab-2.3.0.dist-info`,
`isaacsim-5.1.0.0` and friends installed, editable-sourced per
`/mnt/data/isaac_so_arm101/pyproject.toml:46-47`:
```
isaaclab-tasks = { path = "../IsaacLab-v2.3.0/source/isaaclab_tasks", editable = true }
isaaclab-rl = { path = "../IsaacLab-v2.3.0/source/isaaclab_rl", editable = true }
```
i.e. **`isaac_so_arm101` trains against `/mnt/data/IsaacLab-v2.3.0/`, not
`/mnt/data/IsaacLab/`**. `/mnt/data/IsaacLab/` (no version suffix; git remote
`isaac-sim/IsaacLab`, top commit `84d0ff05a6`, newer/mainline) and
`/mnt/data/IsaacLab-v2.3.0/` (same remote, top commit `3cf5406c7a`, pinned older release) are
two independent checkouts of the upstream IsaacLab repo — the `-v2.3.0` one is load-bearing for
this project's `.venv`, the un-suffixed one is not referenced by `isaac_so_arm101/pyproject.toml`
and appears to be a spare/newer checkout not currently wired to anything in scope.
`isaac_so_arm101/.venv` has **no** `piper_sdk`/`piper_control`/`rclpy` — confirms deploy scripts
are meant to run outside this venv, in the `oscbf` conda env or system python, matching their own
docstrings ("conda activate oscbf" in `piper_deploy_policy.py`, `piper_deploy_reach.py`).

### System / user python3.10 (Jetson-style path)
- `/usr/bin/python3` → `/usr/bin/python3.10` (3.10.12). `/usr/lib/python3/dist-packages` has
  **no** piper/rclpy packages — confirms piper_sdk is **not** installed at the apt/system
  dist-packages level.
- `~/.local/lib/python3.10/site-packages/` **does** have `piper_sdk` (0.6.1) installed
  (user `pip install --user`) — this is what `scripts/hw/piper_reader.py`'s docstring means by
  "Run on the Jetson with the system python3.10 (piper_sdk ... installed there, not the repo
  .venv)" (`piper_reader.py:2-3`). No `piper_control` under this path anywhere (only in the
  `oscbf` conda env, python 3.11) — `piper_reader.py` only needs raw `piper_sdk` (it is
  READ-ONLY), consistent with this split.
- `rclpy` is available via `/opt/ros/humble/local/lib/python3.10/dist-packages/rclpy` (ROS
  Humble apt install), not via pip — needed by `camera_source.py`/`collect_handeye.py`.
- Note: the sandboxed shell's bare `python3` resolves to `isaac_so_arm101/.venv/bin/python3`
  (3.11.15) because that venv is first on `PATH` here — this exact gotcha is independently
  documented in `CLAUDE_CODE_TERMINAL_2026-07-09.md` ("System `python3` here is 3.11 ... the
  ROS-relevant interpreter is `/usr/bin/python3.10`"). Confirms a live, previously-hit footgun,
  not resolved by any config change (still true today).

**UNKNOWN — needs live check**: whether the *actual Jetson* (the real deployment target
mentioned in the docstrings) has the same package layout as this dev workstation. Everything
above was verified on `guerbej-Crosshair` (the dev workstation named in
`HANDOFF_real_robot_control.md:11`), not the Jetson itself; this audit had no way to inspect the
Jetson's filesystem.

---

## 9. Q8 — Orphans & surprises

### Files modified in the last 2 weeks (`-mtime -14` from 2026-07-16, i.e. since ~2026-07-02)
Excluding `__pycache__`/`.pyc`/`logs/rsl_rl/`/`outputs/`, touches almost the entire perception
package, the entire `training/` package, and the entire `robot_ops/` package — i.e. **the bulk
of the substantive work in this workspace is unreleased/uncommitted and happened in the last two
weeks**: `isaac_so_arm101/src/isaac_so_arm101/perception/*` (all files),
`isaac_so_arm101/src/isaac_so_arm101/training/*` (all files, including
`dual_piper_teacher_env_cfg.py`, `dual_piper_teacher_joint_pos_env_cfg.py`,
`mdp/dual_piper_teacher_obs.py`), `isaac_so_arm101/scripts/hw/*`,
`oscbf-piper-fork/oscbf/robot_ops/*` (all files), plus the four/five handoff markdown docs
themselves (all written 2026-07-07 through 2026-07-09).

### TODO/FIXME/XXX markers
`grep -rn "TODO\|FIXME\|XXX" oscbf/robot_ops/*.py deploy/*.py` → **zero hits**. Clean of inline
debt markers (backlog is tracked in the markdown handoffs instead, see Q4).

### Duplicate copies of the same module
- `/mnt/data/oscbf-piper-fork/oscbf/dual_arm/"dual_env (copy).py"` (alongside `dual_env.py`)
- `/mnt/data/oscbf-piper-fork/oscbf/core/piper_collision_copy.py`,
  `/mnt/data/oscbf-piper-fork/oscbf/core/piper_collision_2.py` (alongside the live
  `piper_collision_model.py` used by `dual_config.py`)
- `/mnt/data/oscbf-piper-fork/oscbf/core/oscbf_configs_copy.py` (alongside `oscbf_configs.py`)
- `/mnt/data/oscbf-piper-fork/oscbf/sim_to_real/"run_filtered_random (copy).py"`
- `/mnt/data/oscbf-piper-fork/oscbf/assets/piper/"piper (copy).urdf"`
None of these `*copy*`/`*_2*` files are imported by `robot_ops/` or `dual_arm/dual_config.py`
(spot-checked via the earlier greps) — they read as abandoned scratch copies, safe-to-delete
clutter, not live alternates.

### Broken git worktrees
`/mnt/data/oscbf-piper-fork.worktrees/agents-no-file-changes-required` and
`.../agents-file-inspection-request` both have a `.git` file pointing to
`gitdir: /mnt/data/oscbf-piper-fork/.git/worktrees/<name>` — but `/mnt/data/oscbf-piper-fork/.git`
**does not exist** (confirmed: `ls /mnt/data/oscbf-piper-fork/.git` → "No such file or
directory"; the real `.git` is at `/mnt/data/.git`, per the scope note above). Running any git
command inside either worktree directory fails with `fatal: not a git repository`. These are
**orphaned, non-functional worktrees**, left over from a time when `oscbf-piper-fork` had its own
independent `.git` before that history was folded into the `/mnt/data` monorepo. `git worktree
list` from `/mnt/data/oscbf-piper-fork` shows only the main `/mnt/data [main]` — git itself has
no record of these worktrees any more; they are pure filesystem debris.

### `oscbf_robots/` standalone directory
`/mnt/data/oscbf_robots/piper/piper_with_fixed_gripper.urdf` — a single URDF file, no code, no
`.git`. Not referenced by any Python file found via
`grep -rln "oscbf_robots" oscbf-piper-fork isaac_so_arm101` (no hits) — **appears to be an
unused/orphaned asset drop, unrelated to `oscbf-piper-fork/oscbf/`** despite the similar name.

### `piper_control` version drift
`/mnt/data/piper_control` (upstream, Reimagine Robotics) checked out at commit `2a7362a`
("Merge pull request #78 from Reimagine-Robotics/fix_limits"), `git describe` =
`1.5.0-8-g2a7362a` — **8 commits ahead of the `1.5.0` tag**. The `oscbf` conda env's installed
`piper_control-1.5.0.dist-info` reports plain version `1.5.0` with no git suffix in its
`METADATA`, consistent with having been installed from the `1.5.0` tag rather than the current
checkout HEAD — i.e. **the installed package may be missing the last 8 upstream commits**
(including a j4/j6 joint-limit fix per `piper_control`'s own log:
`26e8712 "update the piper limits for j4..."`, `fea9610 "update the piper j6 joint limits..."`).
**UNKNOWN — needs live check**: whether those 8 commits' joint-limit changes matter for the
safety filter's `u_min`/`u_max` (`dual_config.py:57-62`, `robot_ops` single-arm equivalent) —
worth a diff before the next hardware session.

### Git status of each "repo"
Since all three (`oscbf-piper-fork`, `isaac_so_arm101`, `piper_control`) are separate
directories but only `piper_control` is an actual independent git repo:
- `/mnt/data` (covers both `oscbf-piper-fork` and `isaac_so_arm101`): branch `main`, 1 commit,
  **7 modified tracked files** (all under `isaac_so_arm101/src/isaac_so_arm101/`) +
  **dozens of untracked paths**, including entire new packages (`perception/`, `training/`,
  `robot_ops/`, `scripts/hw/`) and unrelated large clutter (`.Trash-1000/`, `.pip_cache/`,
  `IsaacLab/`, `IsaacLab-v2.3.0/`, `isaac-sim-5.1.0.zip`, `miniconda3/`, `uv/`, `cbfpy/`,
  `zed_ros2_ws/`, `Dual_arm_deployment/`, `agx_arm_urdf/`, `robotics-agent-skills/`) sitting
  directly in the repo root because `/mnt/data` (a shared multi-project data volume) was git-init'd
  in place rather than a dedicated project directory.
- `piper_control`: independent repo, branch `main`, up to date with `origin/main`, has its own
  uncommitted changes (`git status` showed a non-empty "Changes not staged" section; not
  enumerated further as it is explicitly read-only upstream per scope).

---

## 10. Contradiction rulings

**(a) Action space: velocity vs. position offset.**
The code is unambiguous and self-consistent: the RL policy (both the old single-arm and the
v3 dual-arm checkpoints) outputs **joint-position offsets** (`JointPositionActionCfg`,
`target = default + action*scale`). The OSCBF safety filter, downstream, wants **velocities**
(`qdot_des`). Nothing in the trained policies or their gym envs outputs velocity directly. Any
handoff text that reads as "the policy outputs velocities" is describing the *filter's* input,
not the *policy's* output — the bridge between them (`K_BRIDGE * (q_des - q)`, Q2) is precisely
what reconciles the two, and it only exists for the single arm today.

**(b) Which policy checkpoint is current.**
There are two live, non-interchangeable checkpoints, serving different purposes, and the
workspace has **no single "current" one** — it depends on which stack you mean:
- For the **real hardware CBF/robot_ops stack today**: the *old single-arm* checkpoint
  (`piper_reach/2026-06-11_14-13-41`) is what the handoffs point at for eventual `robot_ops run
  policy` integration (not yet built), and it's the one `deploy/` actually has working
  smoke-test/replay code for.
- For **the newest, most-recently-trained, best-documented policy**: `dual_piper_reach_est_v3`
  (`2026-07-03_12-42-50`, exported `policy.pt`/`policy.onnx` as of Jul 14) is unambiguously the
  latest RL asset in the repo — but it has **zero** deployment-side code (Q1/Q2). Calling it
  "the current policy" without qualification is misleading: current-as-of-training-date, not
  current-as-of-what's-wired-to-hardware.

**(c) Loop rates: 200 Hz vs 30 Hz.**
Both numbers are real and refer to **disjoint parts of the system that are not yet connected**:
- **200 Hz** (`HANDOFF_real_robot_control.md:258-263`, `robot_ops/config.py:55`
  `SMOOTH_DT = 0.005`, confirmed live in `SESSION_NOTES_2026-07-07_robot_ops.md:55`
  "3000 steps @200 Hz") is the **`robot_ops` CBF-safety-filter control loop rate on real
  hardware** — but the "brain" feeding it is a synthetic motion generator (`brains.py`:
  `ou_random_policy`, `waypoint_minjerk_policy`, `AccelLimiter` — grepped, **no RL/torch policy
  loading anywhere in `robot_ops/`**), not an RL policy.
- **30 Hz** (`dual_piper_teacher_env_cfg.py:312,316`: `decimation=2`, `dt=1/60`) is the **RL
  policy's own inference/action rate inside Isaac Lab simulation**, for the `dual_piper_reach_est_v3`
  checkpoint.
There is currently no code path where the 30 Hz dual-arm policy output feeds the 200 Hz robot_ops
loop — that integration (`run policy` subcommand, explicitly listed as backlog item 7 in
`SESSION_NOTES_2026-07-07_robot_ops.md:83-85`) does not exist. The single-arm deploy scripts use
a third, intermediate pair of rates (50 Hz policy / 100 Hz filter,
`piper_deploy_policy.py:54-55`) that also isn't 200 Hz or 30 Hz — a third data point, not a
resolution of the "contradiction."

---

## 11. Gap list (must be BUILT, ordered by dependency)

1. **Dual-arm real hardware backend** — `DualPiperRealEnv` (two `PiperInterface`/CAN-bus
   instances, e.g. can0+can1). Currently `make_dual_env(backend="real")` raises
   `NotImplementedError` (`dual_arm/dual_env.py:143-146`); `oscbf/robot_ops/dual_env.py` doesn't
   exist. CAN topology is explicitly "still undecided"
   (`SESSION_NOTES_2026-07-07_robot_ops.md:82`). Blocks everything below.
2. **12-DOF position→velocity bridge** for the dual-arm policy, generalizing the validated
   single-arm `K_BRIDGE * (q_des - q)` pattern (`piper_deploy_policy.py:244`,
   `control_loop.py:118-130`) to two arms / 12 joints, running against
   `DualPiperFullConfig.safety_filter` (`dual_config.py`, alpha=15, 289 inter-arm constraints).
   Depends on (1).
3. **51D real-world observation builder** for `dual_piper_reach_est_v3` — must assemble, at
   30 Hz on real hardware: both arms' `joint_pos_rel`/`joint_vel_rel`/`last_action` (36D, and
   note `piper_deploy_reach.py`'s own docstring already flags real Piper joint-velocity readout
   as unreliable — this needs a resolution, e.g. finite-difference or drop reliance on it),
   the live `TargetEstimator` output (`perception/estimator.py`, already built, Q6) mapped into
   `estimated_target_position`/`est_ee_to_target`/`estimate_staleness` (7D), `inter_arm_min_distance`
   (1D, FK-only, deployable today), and `left_camera_frame_pose` (7D, FK-only, deployable
   today). No such builder exists in `deploy/` (Q1). Depends on (1) for the joint state half.
4. **`robot_ops run policy` subcommand** — wiring the exported `policy.pt`/`.onnx` (or the old
   single-arm one, per the handoffs' nearer-term plan) into the `robot_ops/__main__.py` CLI
   (currently: `connect|status|mirror|enable|home|off|run{smooth,random}`, no `policy` verb).
   Explicit backlog item (`SESSION_NOTES_2026-07-07_robot_ops.md:83-85`). Depends on (2) and,
   for the dual-arm variant, (1) and (3).
5. **Hand-eye calibration run + saved result** — `collect_handeye.py` is complete and ready
   (Q6) but has never been run against real hardware; no `handeye_samples.npz` or solved
   `T_link6_cam` exists on disk. Needed to resolve the ~2.6 cm Z / rotation gap between the
   analytic `T_link6_optical` and the URDF-composed chain (`geometry.py:41-50`).
6. **Hardware validation of `_streamed_enable_recovery`** (patch (a), Q4) — implemented but
   untested on hardware (state hasn't recurred since 2026-07-07); backlog item 2 in
   `SESSION_NOTES_2026-07-07_robot_ops.md:66-69`.
7. **Homing stall root-cause fix** (joint j4, 0.458 rad short) — backlog item 1,
   `SESSION_NOTES_2026-07-07_robot_ops.md:60-65`; the new per-joint residual printout (patch
   (b)) gives the diagnostic, but the underlying filter/gain issue is not yet fixed.
8. **`piper_control` version bump** in the `oscbf` conda env (installed `1.5.0` tag is 8 commits
   behind the checked-out upstream HEAD `2a7362a`, including joint-limit fixes) — low effort,
   should precede any further hardware work that touches j4/j6 limits.

---

## 12. Staleness list (handoff claims the code contradicts or has moved past)

- `SESSION_NOTES_2026-07-07_robot_ops.md:76-78` ("NOTHING is committed... the fork directory
  isn't its own git repo") — **partially stale**: a single commit (`a02eb56`) now exists at the
  `/mnt/data` root, but the note's underlying diagnosis (repo rooted at `/mnt/data`, not at the
  project directories) remains exactly correct today, and the tree is still almost entirely
  uncommitted on top of that one commit.
- `SESSION_NOTES_2026-07-07_robot_ops.md:66-69` / `HANDOFF_real_robot_control.md` framing of
  `_streamed_enable_recovery` as a to-be-written fix — **stale in direction, not content**: the
  fix has since been written (`safety.py:75-88`) and is exactly as described; only the
  hardware-validation step remains open, matching the user's own memory note
  ("streamed recovery added, untested").
- Nothing in `HANDOFF_real_robot_control.md`, `SESSION_NOTES_2026-07-07_robot_ops.md`,
  `EXPLORATION_hw_stack.md`, or `CLAUDE_CODE_TERMINAL_2026-07-09.md` mentions
  `dual_piper_reach_est_v3`, its 51D observation contract, or the `training/` package at all —
  these documents predate that training run (all dated 2026-07-07/07-09; the v3 run completed
  2026-07-03 but its `training/` package sources show later mtimes, i.e. `training/` was
  substantially edited/finalized *after* these handoffs were written). They are not wrong about
  it, they are simply **silent on the newest and most complex part of the stack** — a reader
  relying on them alone would not know the v3 dual-arm policy or its perception package exist.
- `oscbf/HANDOFF_dual_arm_oscbf.md`'s single-arm pitch=90 quirk instructions
  (lines 76-77, 371-372) and `HANDOFF_real_robot_control.md:330-331`'s identical instructions —
  **not stale**: still exactly matches live code (`reach_policy_smoke_test.py:37`).
- No handoff claims `robot_ops` already has a `run policy` subcommand or dual-arm hardware
  support — all three/four documents correctly describe both as future work, consistent with
  current code. No contradiction found here, only confirmation.

---

## Files touched by this audit
None modified. Only this report (`/mnt/data/WORKSPACE_GROUND_TRUTH.md`) was written.
