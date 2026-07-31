# EXPLORATION_hw_stack.md — read-only inventory of the Piper hardware control stack

Generated 2026-07-07 by static reading only. No file in the two explored folders was
modified; no hardware-touching code was executed. Companion to
`HANDOFF_real_robot_control.md` (found at `/home/guerbej/Downloads/HANDOFF_real_robot_control.md`,
NOT in the fork root as the handoff assumes).

---

## 1. Trees

### 1a. `/mnt/data/oscbf-piper-fork/oscbf/sim_to_real/` (size bytes, mtime)

| File | Size | Modified |
|---|---:|---|
| `__init__.py` | 455 | 2026-06-19 |
| `control_loop.py` | 5,230 | 2026-06-19 |
| `diagnose_qp_floor.py` | 4,692 | 2026-06-19 |
| `env_factory.py` | 5,133 | 2026-06-19 |
| `env_factory_table.py` | 6,144 | 2026-06-19 |
| `first_motion.py` | 5,462 | 2026-06-19 |
| `mirror_real_in_sim.py` | 2,321 | 2026-06-19 |
| `piper_real_env.py` | 14,569 | 2026-06-19 |
| `piper_real_env_v0.py` | 12,521 | 2026-06-19 |
| `plot_filter_actions.py` | 5,047 | 2026-06-19 |
| `qp_floor_minimal.py` | 1,858 | 2026-06-19 |
| `run_filtered_box_self_ext_col_v3.py` | 9,594 | 2026-06-19 |
| `run_filtered_random (copy).py` | 6,491 | 2026-06-19 |
| `run_filtered_random.py` | 7,559 | 2026-06-19 |
| `run_filtered_random_self_ext_col.py` | 11,340 | 2026-06-19 |
| `run_filtered_random_self_ext_col_v0.py` | 8,835 | 2026-06-19 |
| `run_filtered_random_self_ext_col_v2.py` | 11,668 | 2026-06-19 |
| `run_filtered_random_self_ext_col_v3.py` | 9,075 | 2026-06-19 |
| `run_filtered_random_self_ext_col_v4.py` | 9,786 | 2026-06-19 |
| `run_filtered_random_table.py` | 8,482 | 2026-06-19 |
| `run_filtered_sinusoidal_self_ext_col_v3.py` | 8,519 | 2026-06-19 |
| `run_filtered_smooth.py` | 16,573 | 2026-06-19 |
| `run_filtered_smooth_v0.py` | 16,441 | 2026-06-19 |
| `run_real.py` | 5,080 | 2026-06-19 |
| `startup.py` | 2,734 | 2026-06-19 |
| `actions.png` | 711,638 | 2026-06-16 |
| `actions_true.png` | 668,265 | 2026-06-16 |
| `tracking.png` | 352,683 | 2026-06-16 |
| `tracking_true.png` | 541,254 | 2026-06-16 |
| `run_log.npz` | 289,008 | 2026-06-19 |
| `run_log2.npz` | 289,008 | 2026-06-19 |
| `run_log_true.npz` | 289,008 | 2026-06-19 |
| `smooth.npz` | 769,260 | 2026-06-19 |
| `.vscode/settings.json` | 31 | 2026-06-12 (`{"ROS2.distro": "humble"}`) |
| `__pycache__/` (19 .pyc) | — | see note |

**Note — `__pycache__` timestamps indicate imports EARLIER TODAY (2026-07-07,
10:46–11:16):** `first_motion`, `startup`, `piper_real_env`, `control_loop`,
`env_factory`, `mirror_real_in_sim`, `run_filtered_random_self_ext_col`,
`run_filtered_random_self_ext_col_v3` (11:01), `run_filtered_random_table` (11:16),
under both cpython-311 and cpython-313. Someone ran or imported these modules today.

### 1b. `/mnt/data/piper_control/` (git checkout, v1.5.0, git hash 2a7362a)

```
CHANGELOG.md 1,890 | LICENSE 1,075 | MANIFEST.in 79 | README.md 10,680
conda_env.sh 1,010 | piper_control.yaml 143 | pyproject.toml 1,207
ruff.toml 469 | setup.cfg 62 | tutorial.ipynb 8,502 | uv.lock 329,297
.pre-commit-config.yaml | .gitignore | .github/workflows/ci.yaml
_custom_build_backend/backend.py 1,616
scripts/
  piper-generate-udev-rule 6,021
  record_trajectories.py 14,361
  set_as_leader.py 1,411
  simple_move.py 2,351          (modified 2026-06-08 13:37, later than the rest)
  simple_move (copy).py 2,217
src/piper_control/
  __init__.py 410               (exports __version__="1.5.0", __git_hash__)
  _version.py 59 | _git_hash.py 58
  collision_checking.py 1,778
  gravity_compensation.py 3,102
  models/piper_grav_comp.xml 4,565
  piper_connect.py 5,192
  piper_connect_main.py 513
  piper_control.py 12,935
  piper_init.py 5,640
  piper_interface.py 32,883
  scripts/
    __init__.py 0
    generate_samples.py 5,206
    run_gravity_compensation.py 3,039
    set_collision_protection.py 1,787
.vscode/ (settings, pylintrc) | .pytest_cache/ (pyc caches 2026-06-08)
```
All source mtimes 2026-06-08 (except `simple_move.py`, `_git_hash.py` 13:37–13:38).

---

## 2. `sim_to_real/` file-by-file inventory

Legend: **MOTION** = can command the arm / trigger reset; **READ-ONLY** = connects
to CAN but never enables/commands; **SIM-ONLY** = never touches CAN.

### `piper_real_env.py` — MOTION (as library) / READ-ONLY (as `__main__`) — handoff §2 Layer 2, §3
The hardware body plug, "(v2)" per docstring. Class `PiperRealEnv(can_port="can0",
qdot_max=0.3, dt=0.01, q_min=None, q_max=None, collision_protection_level=3,
installation_pos=None, verbose=True)`.
- `get_joint_state() -> (6,) rad` (:133); `estimated_velocity()` FD, logging-only (:137).
- `apply_control(qdot_safe, dt=None)` (:146) — the setpoint bridge exactly as handoff §3/§9:
  NaN guard, clamp to `qdot_max`, anchor `_q_setpoint` to measured q on first call (:174),
  integrate setpoint (:178), leash clamp ±`setpoint_leash` (:182), joint-limit clip (:189),
  `command_joint_positions` (:191). `setpoint_leash = 0.05` (:108).
- `reset_setpoint()` (:194) re-anchors to measured q.
- `is_ready()` (:202) = `is_arm_enabled() and control_mode == ControlMode.CAN_COMMAND`.
- `enable(force_reset=False)` (:218) — conditional: skips reset if ready ("NO drop", :236);
  else `piper_init.reset_arm(POSITION_VELOCITY, JOINT)` (:243) then
  `set_collision_protection([3]*6)` (:250).
- `hold()` (:272) commands measured q, re-anchors `_q_setpoint` (:284). `emergency_stop()`
  (:288), `power_off()` (:297, only depower path). Context manager exits via `hold()` (:314).
- Constructor expands joint limits to include actual pose ±0.01 (:97–99).
- `__main__` = `_readonly_selftest()` (:326): connect, 10 reads, read timing; never enables.

### `piper_real_env_v0.py` — MOTION (library) — UNDOCUMENTED (superseded)
Old version, same class name/docstring "(v2)" but **no setpoint bridge**:
`apply_control` integrates from MEASURED q (`q_cmd = clip(q + qdot*dt)` :154–155) — the
exact bug of handoff §3/H3. Zero `_q_setpoint` occurrences. Kept as dead code; importing
`piper_real_env_v0` instead of `piper_real_env` would reintroduce the 10×-slow-creep bug.

### `control_loop.py` — motion only via the env passed in — §2 Layer 3
`run_oscbf_loop(env, cbf, compute_nominal, dt=0.01, max_steps=None, is_real=False,
rate_limit=True, on_step=None, verbose_every=100)` (:23) — read q → brain → filter →
`apply_control`; sim calls `env.step()`; hold-on-exit if `is_real` (:91); returns timing stats.
`joint_space_p_controller(q_target, kp=1.0, qdot_clip=None)` (:118); `zero_controller()` (:138).

### `env_factory.py` — SIM-ONLY (sim class) + factory that can build the real env — §2
`make_env(backend, **kwargs)` (:21): "sim" → `SimPiperEnv`, "real" → lazy-imports
`PiperRealEnv`. `SimPiperEnv` (:31): PyBullet, true velocity control, plug contract
(`get_joint_state`, `apply_control`, `step`, `hold`), mirror mode via `set_mirror_q` (:124).

### `env_factory_table.py` — SIM-ONLY — UNDOCUMENTED
Same as `env_factory.py` plus `load_table`/`table_z` kwargs and
`TABLE_TOP_OFFSET = 0.626` for loading PyBullet's `table/table.urdf` with the surface at
`table_z`. Imported by `run_filtered_random_table.py`. Its `make_env("real")` also loads
`PiperRealEnv`.

### `startup.py` — MOTION (one gated reset) — §4 ladder B
`main()`: `piper_connect.find_ports()/activate()`, build `PiperRealEnv` (no enable),
prompt (`input()` :60) BEFORE `env.enable()` (:64). Gated correctly. Docstring says
`python3 -i -m oscbf.sim_to_real.startup`; handoff §4 says `python3 -i oscbf/sim_to_real/startup.py`
— both work (`if __name__ == "__main__"` keeps `env`).

### `first_motion.py` — MOTION — §4 ladder C
CLI: `--joint`(0–5) `--delta`(≤0.3 rad, default 0.05) `--steps`(50) `--dt`(0.01).
Conditional enable (:61–64: prints warning if not ready but **calls `enable()` without an
input gate** — the confirm `input()` at :82 gates the MOTION, not the reset). Linear ramp
commanding `env.robot.command_joint_positions` directly (:99) — **bypasses the CBF filter
and the setpoint bridge** (consistent with handoff §6.7). Holds on exit.

### `run_real.py` — MOTION — §4 ladder D
Closed-loop OSCBF to a nearby joint target (`q1+0.10`, `q2−0.10`). CLI: `--kp`(0.8)
`--dt`(0.01) `--steps`(500) `--qdot_max`(0.3). Config: joint limits + EE box
(0.10..0.65, ±0.35, 0.05..0.75), `alpha=10h` (:59). Enable is conditional but **ungated**
(:92–95: print-only before `env.enable()`); the `input()` at :116 gates loop start only.

### `mirror_real_in_sim.py` — READ-ONLY — §4 ladder E
Digital twin: `PiperRealEnv(verbose=False)` never enabled, mirrors q into
`SimPiperEnv(mirror=True)` at 50 Hz. No CLI args (rate is a function default).

### `run_filtered_random_self_ext_col_v3.py` — MOTION — §4 "the demo runs"
The validated demo runner. CLI: `--backend`(sim/real) `--steps`(2000) `--dt`(0.01)
`--qdot_max`(0.3) `--sigma`(0.25) `--seed` `--home-first` `--log` `--active_thresh`(0.01)
`--objective`(task/identity).
Full barrier set in `h_1` (:39–58): joint limits + EE box ((−0.42,−0.36,−0.05)..(0.42,0.36,0.6))
+ table (dense spheres, margin 0.05) + self-collision pairs + base keep-out. `alpha = 4.0h`
(:61). QP bounds `self.u_min/u_max = ∓qdot_max` (:36–37). OU random brain (:64).
**BUT (see §4/§5 below): `env.enable()` at :140 is NOT gated by an `input()`** (first
`input()` is :143/:148, after enable); `HOME_POSE` is the OLD tucked pose
`[-0.1281,-0.0224,-0.0673,0,0.262,-0.5089]` (:21); `go_home` (:74) uses the FULL filter
(no relaxed homing config) with `max_steps=400`.

### `run_filtered_smooth.py` — MOTION — §4 smooth demo, §5 H5/H6/H7
The most current runner; only file fully matching handoff H5+H6.
CLI: `--backend --brain(ou/waypoint, default waypoint) --steps(4000) --dt(0.005)
--qdot_max(0.25) --accel_max(0.5) --sigma(0.12) --seg_time(3.0) --seed --home-first --log`.
- `HOME_POSE = [0, 0.5, -0.5, 0, 0.1, 0]` (:44) — the OPEN pose (H6 FIX 2). ✔
- Gated reset (:216–227): `is_ready()` check → loud warning → `input()` → `enable()` (H5). ✔
- `_HomingConfig` relaxed filter, limits+table only (:322–349) (H6 FIX 1). ✔
- `_go_home(..., max_steps=2400, tol=0.03)` (:352), kp=0.8, re-anchors setpoint before/after
  (H6 FIX 3). ✔
- `AccelLimiter` (:149) + post-filter slew clamp in a custom loop (:279–281) (H7);
  full barrier set, `alpha=10h` (:88); EE box (0.05,−0.36,0.05)..(0.32,0.20,0.5).

### `run_filtered_smooth_v0.py` — MOTION — UNDOCUMENTED (superseded)
Prior smooth version. Gated reset present (:221–225) but OLD tucked HOME_POSE (:42) and
`_go_home max_steps=1200` (:350) — the pre-H6-fix state the handoff describes.

### `run_filtered_random.py` — MOTION — UNDOCUMENTED (early version)
OU brain, joint limits + EE box only (no table/self/base). dt default 0.005. Ungated
`env.enable()` (:142). `run_filtered_random (copy).py` — near-identical duplicate,
dt=0.01, no `--log`; ungated enable (:124).

### `run_filtered_random_self_ext_col.py`, `_v0.py`, `_v2.py` — MOTION — UNDOCUMENTED (lineage)
Full-barrier OU runners preceding v3. All: tucked HOME_POSE, `go_home max_steps=400`
(no relaxed homing), ungated `env.enable()` (:211 / :162 / :211). v0 lacks `--home-first`;
v2 adds `_q_setpoint` logging. `alpha=10h`.

### `run_filtered_random_self_ext_col_v4.py` — MOTION — UNDOCUMENTED
Post-v3 experiment: adds `--alpha_gain` (default 10) and `--box tight|wide`. Tucked
HOME_POSE (:21), `go_home max_steps=400` (:76), ungated `env.enable()` (:153).
(The handoff's demo commands use v3, not v4.)

### `run_filtered_box_self_ext_col_v3.py` — MOTION — UNDOCUMENTED
Sinusoidal brain + virtual obstacle box at (−0.30,0,0.20), half-extents 0.20; joint
limits + sphere-vs-box only; `alpha=15h`; default objective identity; `--no_filter` flag;
HOME `[0,1.5,-1.5,0,0,0]`. Ungated `env.enable()` (:156). Port of the dual-arm Genesis demo.

### `run_filtered_sinusoidal_self_ext_col_v3.py` — MOTION — UNDOCUMENTED
Sinusoidal brain, JOINT-LIMITS-ONLY filter ("all table and self-collision constraints
removed", :40–49), `alpha=15h`, qdot_max default 1.0. Ungated `env.enable()` (:143).
Despite the filename, has NO self/ext collision barriers.

### `run_filtered_random_table.py` — MOTION — UNDOCUMENTED
OU brain over a table; imports `env_factory_table`. Barriers: self + base + optional
sphere obstacles + table + joint limits + a singularity term (`h_sing`, :98). `--table_z`
arg. Ungated `env.enable()` (:156). (.pyc shows it was imported today 11:16.)

### `plot_filter_actions.py` — SIM-ONLY (matplotlib; no robot imports) — §4 plots
CLI: `log`(npz) `--view velocity|position` `--save` `--dt`(0.01) `--leash`(0.05).
`reconstruct_setpoint(q_meas, qdot_safe, dt, leash=0.05)` (:27) rebuilds the setpoint for
logs missing `q_setpoint`; note :51 default dt=0.01 must be overridden for 200 Hz logs.

### `diagnose_qp_floor.py` / `qp_floor_minimal.py` — SIM-ONLY — UNDOCUMENTED
QP-only diagnostics (no env, no CAN): which constraints bind at the deflection floor /
does the QP return `qdot_des` unconstrained. Import only `oscbf.core` + cbfpy.

### `__init__.py` — docstring module list only; mentions 5 modules (piper_real_env,
control_loop, startup, first_motion, run_real) — predates all the runners.

---

## 3. `piper_control` inventory (`src/piper_control/`)

### `piper_init.py` — MOTION (all functions drive enable/disable)
- `disable_arm(piper, timeout_seconds=10)` (:85) — loops `set_emergency_stop(RESUME)`
  until `control_mode==STANDBY and arm_status==NORMAL and teach_status==OFF`.
  Docstring WARNING: powers down, arm drops.
- `enable_arm(piper, arm_controller=POSITION_VELOCITY, move_mode=JOINT, timeout_seconds=10)`
  (:111) — loops `piper.enable_arm()` until `is_arm_enabled()`, then ONE
  `MotionCtrl_2(ControlMode.CAN_COMMAND, move_mode, 100, arm_controller)` (:146,
  deliberately not looped; comment explains teach-mode-exit failure needs a full reset).
- **`reset_arm(piper, arm_controller=POSITION_VELOCITY, move_mode=JOINT, timeout_seconds=10)`
  (:182): `while True: disable_arm(); enable_arm(); if control_mode == CAN_COMMAND: break`
  with a 10 s timeout. NO home/position command anywhere. ✔ MATCHES the handoff §2
  description exactly (disable→enable loop, loop reason = first rounds can fail coming
  out of teach mode, :212–215).**
- `clear_joint_errors(piper, joint=None)` (:155) — lighter than reset, no power cycle.
- Gripper: `enable_gripper` (:49), `disable_gripper` (:30), `reset_gripper` (:70).

### `piper_interface.py` — MOTION (command methods) + rich read-only API
`PiperInterface(can_port="can0", piper_arm_type=PIPER, piper_gripper_type=V2,
j0_calibration_offset=0.0)` (:335) wrapping `piper_sdk.C_PiperInterface_V2`.
Exact enums/constants (all confirmed present):
- `ControlMode` (:185): STANDBY=0x00, **CAN_COMMAND=0x01**, TEACH_MODE=0x02, … OFFLINE_TRAJECTORY=0x07.
- `MoveMode` (:213): POSITION=0x00, **JOINT=0x01**, LINEAR, CIRCULAR, **MIT=0x04**.
- `ArmController` (:236): **POSITION_VELOCITY=0x00, MIT=0xAD**, INVALID=0xFF.
- `ArmStatus` (:259) incl. COLLISION=0x07; `TeachStatus` (:285); `MotionStatus` (:298);
  `EmergencyStop` (:172) STOP=0x01/RESUME=0x02; `GripperCode` (:303);
  `ArmInstallationPos` (:310) UPRIGHT/LEFT/RIGHT.
- Reads: `get_joint_positions(raw=False)` (:532, millideg→rad, j0 offset),
  `get_joint_velocities` (:560), `get_joint_efforts` (:580), `get_end_effector_pose` (:516),
  `is_arm_enabled` (:693, all 6 motors' driver_enable_status), `control_mode` property (:494),
  `move_mode` property (:436, from arm_status.mode_feed; notes GetArmModeCtrl unreliable),
  `arm_controller` property (:446, inferred from move_mode), `format_status`/`show_status`,
  `get_motor_errors` (:614).
- Commands: `command_joint_positions(positions, raw=False)` (:800, clips to per-arm-type
  limits, rad→millideg, `JointCtrl`), **`command_joint_position_mit`** (:835, per-motor
  MIT pos/kp/kd/torque_ff/vel), **`command_joint_torque_mit`** (:871), 
  `command_cartesian_position` (:889), `command_gripper` (:909).
- **`set_collision_protection(levels)` (:993): 6 ints, each 0–8, → `CrashProtectionConfig`.
  ✔** `get_collision_protection` (:1025).
- Misc: `set_installation_pos` (:393), `set_joint_zero_positions` (:399),
  `set_emergency_stop` (:469), `standby` (:749), `set_arm_mode` (:770),
  `hard_reset` (:984), firmware/SDK version getters. Joint limits per arm type
  (`get_joint_limits`, :101): PIPER min [−2.687, 0, −3.054, −1.85, −1.309, −2.967].

### `piper_connect.py` — system-level CAN config (runs `sudo ip link`), no arm motion
`find_ports()` (:17) → (iface, usb_addr) pairs; `active_ports()` (:23); `activate(ports,
default_bitrate=1_000_000, timeout=None)` (:33) — skips already-configured ifaces, else
`sudo ip link set <if> down / type can bitrate ... / up` (:165–181);
`get_can_adapter_serial(can_port)` (:76). Requires `ethtool`, `can-utils`.
`piper_connect_main.py` — CLI wrapper: find + activate all ports.

### `piper_control.py` — MOTION — high-level controllers (NOT used by the sim_to_real stack)
`ArmOrientation`/`ArmOrientations` (upright/left/right rest poses),
`JointPositionController` ABC (context manager that **parks the arm to rest position on
exit** — different exit semantics than PiperRealEnv's hold), `BuiltinJointPositionController`
(:178, JointCtrl path), `MitJointPositionController` (:214, MIT mode; `relax_joints`,
`command_torques`, smooth-move helper), `GripperController` (:407).

### Others
- `collision_checking.py` — MuJoCo contact counting (`get_body_contact_counts`,
  `has_collision`). SIM-ONLY.
- `gravity_compensation.py` — MuJoCo-based `GravityCompensationModel.predict(qpos)` +
  `models/piper_grav_comp.xml`. SIM-ONLY (used by MIT scripts).
- `src/piper_control/scripts/`: `run_gravity_compensation.py` (MOTION, MIT torque),
  `generate_samples.py` (offline sample gen), `set_collision_protection.py` (CLI setter).
- `scripts/` (repo root): `record_trajectories.py` (MOTION, record/replay incl.
  reset_arm), `set_as_leader.py` (MOTION — sets TEACHING/leader mode via
  `MasterSlaveConfig(0xFA, 0, 0, 0)` :35), `simple_move.py` + `(copy)` (MOTION, MIT
  controller demo).
- `tutorial.ipynb`, `README.md`, `CHANGELOG.md` (v1.5.0), `conda_env.sh`,
  `piper_control.yaml`, udev-rule generator.

---

## 4. Staleness cross-checks (PASS/FAIL)

| # | Check | Expected | Found | Verdict |
|---|---|---|---|---|
| 1 | `grep -c "_q_setpoint" piper_real_env.py` | 11 | **11** | **PASS** |
| 2 | `self.u_min` in `run_filtered_random_self_ext_col_v3.py` | present | `:36` (`u_max` :37) | **PASS** |
| 3 | `h_self / h_base / link_self_collision_data` in v3 | present | `:44, :47, :52, :58` | **PASS** |
| 4 | Gated reset (`is_ready()` → warning → `input()` → `enable()`) in `run_filtered_smooth.py` | present | `:216–227` exactly the §9 pattern | **PASS** |
| 5 | Gated reset in the v3 runner(s) | present | **ABSENT.** `run_filtered_random_self_ext_col_v3.py`: `env.enable()` at `:140` fires BEFORE the first `input()` (`:143`/`:148`); only a print at `:139`. Same ungated pattern in `run_filtered_box_self_ext_col_v3.py:156`, `run_filtered_sinusoidal_self_ext_col_v3.py:143`, `run_filtered_random_self_ext_col_v4.py:153`, and every other runner except `run_filtered_smooth(.py/_v0.py)` | **FAIL** |
| 6 | `HOME_POSE = [0, 0.5, -0.5, 0, 0.1, 0]` | in smooth + v3 | Only `run_filtered_smooth.py:44`. v3 has the OLD tucked pose `[-0.1281,-0.0224,-0.0673,0,0.262,-0.5089]` (`:21`) — the pose the handoff says repeatedly FAILS homing under the full filter | **PASS (smooth) / FAIL (v3)** |
| 7 | Setpoint leash = 0.05 rad | 0.05 | `piper_real_env.py:108` | **PASS** |
| 8 | Homing `max_steps = 2400` | 2400 | `run_filtered_smooth.py:352` = 2400. v3 `go_home` (`:74`) = **400**, and it homes under the FULL filter (no `_HomingConfig`) | **PASS (smooth) / FAIL (v3)** |

**Net:** `piper_real_env.py` and `run_filtered_smooth.py` are current. The v3/v4 runners
on disk are PRE-H5/H6: unprompted-reset hazard + tucked HOME + full-filter homing with a
short cap. This is precisely the handoff's known failure mode #1 (stale files) and #2
(unprompted reset sag) — treat `run_filtered_random_self_ext_col_v3.py --backend real`
as unsafe-to-run-as-documented until the gate/HOME/homing are ported over from
`run_filtered_smooth.py`.

---

## 5. Handoff-vs-disk discrepancies & undocumented files

### Handoff claims NOT confirmed on disk
1. **H5 "This guard is in run_filtered_smooth.py and the v3 runners" — FALSE for all
   v3/v4 runners** (see check #5). Only the two smooth runners have the gate.
2. **H6 FIX 1–3 (relaxed `_HomingConfig`, OPEN HOME, max_steps 2400) exist ONLY in
   `run_filtered_smooth.py`** (v0 smooth has the gate but old HOME/1200). Not ported to
   any v3/v4/older runner.
3. `HANDOFF_real_robot_control.md` itself is **not in the repo root**; it lives in
   `/home/guerbej/Downloads/`. Fork root has `HANDOFF_phase2_zed_renderer.md`;
   `oscbf/HANDOFF_dual_arm_oscbf.md`.
4. §2 "exiting TEACHING_MODE required `MasterSlaveConfig(0xFC, 0, 0, 0)`" — no `0xFC`
   call exists in either folder. `scripts/set_as_leader.py:35` uses
   `MasterSlaveConfig(0xFA, 0, 0, 0)` (0xFA = SET teaching/leader mode), and a commented-out
   `(0x00,0,0,0)` "not verified". The 0xFC exit sequence is not on disk (may have been
   done interactively).
5. §7 numbers (4 mrad RMS, 0.35 ms loop, 0 violations) — not verifiable statically;
   consistent artifacts exist (`tracking_true.png`, `actions_true.png`, `run_log_true.npz`,
   `smooth.npz`).
6. Minor: §4 launches `startup.py` by path, its docstring says `-m`; both valid.

### On disk but not in the handoff
- **12 undocumented Python files** in `sim_to_real/` (details in §2): superseded envs
  (`piper_real_env_v0.py` — contains the H3 bug pattern), runner lineage
  (`run_filtered_random(.py/(copy))`, `_self_ext_col(.py/_v0/_v2/_v4)`), alternate demos
  (`box_v3`, `sinusoidal_v3` — the latter is joint-limits-only despite its name,
  `random_table` + its private `env_factory_table.py` with singularity barrier `h_sing`),
  QP diagnostics (`diagnose_qp_floor.py`, `qp_floor_minimal.py`).
- Data artifacts: `run_log.npz`, `run_log2.npz`, `run_log_true.npz`, `smooth.npz`,
  4 PNGs, `.vscode/settings.json`.
- `__pycache__` evidence of module imports earlier TODAY (2026-07-07 10:46–11:16),
  including `run_filtered_random_table` and both self_ext_col variants — i.e. a hardware
  or import session predates this inventory.
- `piper_control` extras the handoff never mentions: high-level `piper_control.py`
  controllers (whose context-manager exit MOVES the arm to a rest pose — different safety
  contract than `PiperRealEnv.hold()`), gravity-comp + MIT scripts, trajectory
  record/replay, leader/follower script, udev-rule generator, tutorial notebook.

---

## 6. Dual-arm stub status

Located at `/mnt/data/oscbf-piper-fork/oscbf/dual_arm/dual_env.py` (NOT in `sim_to_real/`;
a `dual_env (copy).py` sits beside it). Stub body verbatim (`dual_env.py:139–147`):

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

No `DualPiperRealEnv` class exists anywhere in the fork (name appears only in comments/
docstrings). The interface it must satisfy is `DualSimPiperEnv`'s 12-DOF plug:
- `get_joint_state() -> (12,)` = concat(q_left, q_right), radians
- `apply_control(qdot_safe: (12,))`, `step()` (no-op on real), `hold()` (both arms)
- Base offsets: left (0,−0.15,0), right (0,+0.15,0), both +x-facing (`dual_env.py:20–22`)
- Consumers: `run_dual_smoketest.py`, `run_dual_filtered.py`, `run_dual_cam.py`,
  `visual_track_task.py` (all call `make_dual_env("sim", ...)`).
Per handoff §8: needs per-arm setpoint bridges, per-arm gated reset, hold-on-exit for
both, and a CAN topology decision (one bus/two node IDs vs can0+can1).
