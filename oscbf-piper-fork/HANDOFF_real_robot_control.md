# Piper Real-Robot Control — Session Handoff

> Companion to `HANDOFF_dual_arm_oscbf.md`. This document covers **how the real
> AgileX Piper arm is controlled**: the hardware stack, the control interface,
> the setpoint bridge, safety procedures, known failure modes, and the validated
> results. Hand this to a fresh Claude session for zero-context hardware work.

---

## 1. Context & Goal

We control a real **AgileX Piper 6-DOF arm** (two units owned; one integrated so
far) over **CAN bus** from an Ubuntu 22.04 workstation (guerbej-Crosshair). The
control philosophy: a "brain" (random/waypoint/RL policy) produces desired joint
velocities, the **OSCBF velocity safety filter** projects them onto the safe set,
and a thin hardware wrapper (`PiperRealEnv`) executes them. The same loop runs
in PyBullet sim and on hardware — only the "body" plug swaps. Single-arm control
is **fully validated on hardware** (~4 mrad RMS tracking). Dual-arm hardware
(`DualPiperRealEnv`, two CAN buses) is stubbed, not built.

---

## 2. The Software Stack (bottom-up)

### Layer 0 — CAN bus
- Interface `can0`, 1 Mbps. Must be brought up once per power-cycle:
  ```bash
  canup     # alias in .bashrc = sudo ip link set can0 up type can bitrate 1000000
  ```
- Kill switch (2nd terminal, always ready): `sudo ip link set can0 down`

### Layer 1 — `piper_control` (Reimagine Robotics), NOT raw `piper_sdk`
- Location: `/mnt/data/piper_control/src/piper_control/` (piper_init.py,
  piper_interface.py, piper_connect.py, ...)
- **CRITICAL HISTORY:** raw `piper_sdk` alone has a **broken initialization
  sequence** — joints report `driver_enable_status: True` but apply **no torque**
  (bus_current = 0 A, arm back-drivable). The gripper worked regardless (separate
  controller), which masked the bug. `piper_control`'s `piper_init.reset_arm()`
  performs the correct enable/mode-switch sequence. This is WHY we use
  `piper_control` — never regress to raw piper_sdk init.
- Arm originally shipped in `TEACHING_MODE`; exiting required
  `MasterSlaveConfig(0xFC, 0, 0, 0)`.
- Motion commands must be **streamed continuously at ~100–200 Hz** alongside
  `MotionCtrl_2`; a single command does nothing lasting.
- Control modes available: `ArmController.POSITION_VELOCITY` + `MoveMode.JOINT`
  (what we use), and `ArmController.MIT` + `MoveMode.MIT` (MIT torque mode,
  `command_joint_torque_mit` / `command_joint_position_mit`) — confirmed
  available, reserved for future Dynamic OSCBF.
- Firmware collision protection: levels 0–8 per joint via
  `set_collision_protection`; we set **level 3 on all joints** at enable. This is
  a hardware-level fallback UNDER the CBF filter.

#### What `reset_arm()` actually does (verified by reading the source)
```python
def reset_arm(piper, arm_controller=POSITION_VELOCITY, move_mode=JOINT, ...):
  while True:
    disable_arm(piper, ...)     # DEPOWERS the arm -> it SAGS under gravity
    enable_arm(piper, arm_controller=..., move_mode=...)
    if piper.control_mode == ControlMode.CAN_COMMAND:
      break                     # loop because first rounds sometimes fail
                                # (eg coming out of teach mode)
```
- It does **NOT** command any home position. The "jump" seen on reset has two
  physical causes: (a) **gravity sag** during the depower window, and (b) the
  firmware **snapping back to its last-COMMANDED setpoint** on re-enable — if you
  hand-moved the limp arm, the firmware doesn't know; only the *measured*
  position changed, not the stored *commanded* setpoint, so on power-up the
  servos drive back to the stale setpoint.
- Consequence: **never hand-position the arm and expect it to stay** — define
  home in software and let a filtered homing routine drive there (`--home-first`).

### Layer 2 — `PiperRealEnv` (the body plug)
File: `/mnt/data/oscbf-piper-fork/oscbf/sim_to_real/piper_real_env.py`

The hardware wrapper exposing the same interface as `SimPiperEnv`:
- `get_joint_state()` → `(6,)` radians (measured). Read cost ~0.0013 ms.
- `apply_control(qdot_safe)` → the **setpoint bridge** (see §3)
- `enable()` → conditional: if `is_ready()` (already enabled + CAN_COMMAND),
  **skips reset** ("NO drop"); else runs `reset_arm` (sag!). Sets collision
  protection level 3.
- `is_ready()` → checks enabled + control_mode == CAN_COMMAND
- `hold()` → commands current measured q as position (freeze in place), and
  **re-anchors `_q_setpoint`**. Never depowers.
- `reset_setpoint()` → re-anchor the command setpoint to measured q. Call after
  any externally-caused motion (manual move, e-stop, re-enable).
- **`disable_arm()` / `power_off()` CUTS POWER → the arm DROPS.** The wrapper
  never auto-disables; Ctrl-C/crash/normal-exit all end in `hold()`.
- Connecting is read-only (no motion): `python -m oscbf.sim_to_real.piper_real_env`
  is the always-safe aliveness check.

Verification that the file on disk is the correct version:
```bash
grep -c "_q_setpoint" /mnt/data/oscbf-piper-fork/oscbf/sim_to_real/piper_real_env.py
# must print 11. If not, the setpoint bridge is missing (stale file).
```

### Layer 3 — the control loop
File: `oscbf/sim_to_real/control_loop.py` — `run_oscbf_loop(env, cbf, brain, ...)`
and `joint_space_p_controller(target, kp, qdot_clip)`.
Per tick: `q = env.get_joint_state()` → `qdot_des = brain(q)` →
`qdot_safe = cbf.safety_filter(q, qdot_des)` → `env.apply_control(qdot_safe)`.
QP solve ~0.12–0.13 ms median on CPU-JAX; loop median ~0.35 ms on real
(achievable rate ≫ the 100–200 Hz we run at); `rate_limit=True` paces to dt.

---

## 3. The Setpoint Bridge (THE key hardware mechanism)

The Piper's reliable interface is **position commands** (`command_joint_positions`),
but the OSCBF filter outputs **velocities**. The bridge converts velocity →
position setpoint — and doing this correctly was a major debugging arc.

**The WRONG way (the bug we fixed twice — it silently reverted once):**
```python
q_cmd = q_measured + qdot_safe * dt     # integrate from MEASURED position
```
This collapses into a **~10× slow creep** on real hardware: the arm tracks with
lag, each new command is computed from a lagging position, so the command never
gets ahead of the arm. Also caused a fake "zero tracking error" reading (logger
looked for `env._q_setpoint`, which didn't exist, fell back to q → error ≡ 0).

**The RIGHT way (current `apply_control`):**
```python
# persistent state, initialized to measured q on first call
self._q_setpoint = self._q_setpoint + qdot_safe * dt        # integrate SETPOINT
self._q_setpoint = np.clip(self._q_setpoint,                 # LEASH
                           q_meas - self.setpoint_leash,     # = 0.05 rad
                           q_meas + self.setpoint_leash)
self._q_setpoint = np.clip(self._q_setpoint, self.q_min, self.q_max)  # limits
self.robot.command_joint_positions(self._q_setpoint.tolist())
```
- The setpoint advances at the true commanded velocity; the arm follows with a
  small constant lag → **velocity-control-equivalent behavior**.
- The **leash (0.05 rad)** stops the setpoint running ahead if the arm is
  physically blocked (prevents a lunge on release).
- `hold()` and `reset_setpoint()` re-anchor `_q_setpoint = q_meas` so no
  creep/snap across mode changes.

**Validated result:** true tracking **~4 mrad RMS, ~13–16 mrad max** per joint
over a full random run (j0–j2 ±0.008, j3–j5 ±0.015). This is the evidence for:

**[DECISION] Stay with the setpoint bridge; do NOT switch to raw velocity mode.**
Raw velocity mode would bypass `piper_control`'s proven init, is unvalidated on
this hardware, loses the leash/hold semantics, and solves no measured problem
(tracking already 4 mrad). Revisit ONLY if a future high-speed task measurably
shows the bridge is the bottleneck.

Also enforced: `--qdot_max` is applied BOTH as env clamp AND as the QP control
bounds (`self.u_min/u_max = ±qdot_max`, overriding the URDF's ±5 rad/s firmware
max) — the filter certifies exactly what we execute.

---

## 4. Session Workflow & Safety Procedures

### Every session
```bash
canup                                        # once per power-cycle (real only)
source /mnt/data/miniconda3/etc/profile.d/conda.sh
conda activate oscbf
cd /mnt/data/oscbf-piper-fork
```

### Cold-start / validation ladder (first-time order)
```bash
# A. read-only aliveness (NO enable, NO motion — always safe)
python -m oscbf.sim_to_real.piper_real_env
# B. optional interactive session (ONE reset, leaves arm enabled+holding, >>> with env)
python3 -i oscbf/sim_to_real/startup.py
# C. tiny first motion (one joint, +0.05 rad, prompts before moving)
python -m oscbf.sim_to_real.first_motion --joint 0 --delta 0.05
# D. closed-loop OSCBF to a joint target
python -m oscbf.sim_to_real.run_real
# E. digital twin (read-only URDF-vs-reality check; can run as live monitor)
python -m oscbf.sim_to_real.mirror_real_in_sim
```

### The demo runs (single arm, validated)
```bash
# ALWAYS sim first — the visual is the safety gate:
python -m oscbf.sim_to_real.run_filtered_random_self_ext_col_v3 --backend sim
# then real: short + slow, scale up
python -m oscbf.sim_to_real.run_filtered_random_self_ext_col_v3 --backend real --steps 300 --qdot_max 0.15
python -m oscbf.sim_to_real.run_filtered_random_self_ext_col_v3 --backend real --steps 2000 --qdot_max 0.25 --log run.npz
# smooth motion (accel-limited min-jerk waypoints, 200 Hz):
python -m oscbf.sim_to_real.run_filtered_smooth --backend real --brain waypoint \
    --dt 0.005 --qdot_max 0.25 --accel_max 0.5 --home-first --log smooth.npz
# plots (run from repo root; log written to current dir):
python oscbf/sim_to_real/plot_filter_actions.py run.npz --view velocity --save actions.png
python oscbf/sim_to_real/plot_filter_actions.py run.npz --view position --save tracking.png
```

### Hard safety rules (non-negotiable, learned the hard way)
1. **E-stop physically in hand** (not "nearby") for every real run.
2. **Kill switch ready** in a 2nd terminal: `sudo ip link set can0 down`.
3. **Workspace completely clear** — the random brain explores the whole envelope
   and the ELBOW swings outside the EE box.
4. **Compact pose before any enabling command** — a reset sags the arm.
5. **Ctrl-C always holds** (never drops). The arm holds after any exit.
6. **End runs in a modest pose** — after process exit the watchdog disables the
   arm and it sags from wherever it was left.
7. **After every file copy, verify with grep** — stale files on disk caused two
   separate real-hardware incidents (see §6).

### Pre-flight file checks before a real run
```bash
cd /mnt/data/oscbf-piper-fork
grep -c "_q_setpoint" oscbf/sim_to_real/piper_real_env.py                 # = 11
grep -n "self.u_min" oscbf/sim_to_real/run_filtered_random_self_ext_col_v3.py
grep -n "h_self\|h_base\|link_self_collision_data" oscbf/sim_to_real/run_filtered_random_self_ext_col_v3.py
```

---

## 5. Chronological Decision Log (hardware control)

**H1 — Use `piper_control`, not raw `piper_sdk`.** piper_sdk's init leaves
joints "enabled" but torqueless (0 A bus current). piper_control's
`reset_arm()` loop (disable→enable until CAN_COMMAND) is the reliable init.

**H2 — Position-setpoint bridge, not raw velocity mode.** See §3. Position
interface is the arm's proven path; the bridge achieves velocity-equivalent
4 mrad tracking; velocity mode would require full re-validation for no measured
gain. Documented in the report as a deliberate choice with velocity mode as a
fallback option.

**H3 — Integrate the SETPOINT, never the measured position.** The
measured-position integration bug produced 10× slow motion and fake zero
tracking error. The fix (persistent `_q_setpoint` + 0.05 rad leash) was
re-applied after silently reverting once — hence the `grep -c = 11` check.

**H4 — Conditional enable.** `enable()` skips the reset when the arm is already
ready ("skipping reset, NO drop"). Avoids unnecessary sags between back-to-back
runs.

**H5 — GATE THE RESET BEHIND A PROMPT (safety bug found on hardware).** A run
once reset (and sagged) the arm the instant the script started, before any
confirmation, because `env.enable()` ran before the first `input()`. FIX: check
`is_ready()` FIRST; if not ready, print a loud warning ("arm will DEPOWER and
SAG — put it in a safe supported pose NOW") and require Enter BEFORE calling
`enable()`. The one drop-causing operation must never fire unprompted. This
guard is in run_filtered_smooth.py and the v3 runners.

**H6 — Homing: software-defined open HOME, relaxed homing filter.**
- Hand-positioning fails (firmware snap-back, H3's cousin). Home is defined in
  software; `--home-first` eases there through a filtered P-controller
  (kp=0.8), re-anchoring the setpoint before and after.
- The original tucked HOME `[-0.1281,-0.0224,-0.0673,0,0.262,-0.5089]` (measured
  bench rest) repeatedly FAILED homing: the full filter's self-collision
  (h=−0.016) and base keep-out (h=−0.001) barriers are violated *at* that pose
  (conservative sphere-margin artifacts — the real arm rests there safely).
- FIX 1: homing uses a relaxed `_HomingConfig` (joint limits + table only).
- FIX 2: HOME changed to the OPEN pose **`[0, 0.5, -0.5, 0, 0.1, 0]`** (the JIT
  warmup pose) — barrier check at it: TABLE +0.021, SELF +0.081, BASE +0.112,
  all clear. FIX 3: homing max_steps 1200→2400 (12 s @ 200 Hz).
- The MAIN loop always uses the FULL filter; only homing is relaxed.

**H7 — Smooth motion = accel limiter + min-jerk waypoints + 200 Hz.**
`run_filtered_smooth.py`: (B) slew-rate clamp on the FILTERED command
(`|qdot[t]-qdot[t-1]| ≤ accel_max*dt`, default 0.5 rad/s²) applied post-filter
in a custom loop; (C) `waypoint_minjerk_policy` — quintic min-jerk between
random joint targets (`--brain waypoint` default; OU kept as `--brain ou`);
default dt=0.005 (200 Hz). User confirmed motion visibly smoother on hardware.

**H8 — Keep-alive daemon DEFERRED.** The watchdog disables the arm when the
controlling process exits → next run needs a reset → sag. Options discussed:
(A) one persistent interactive session (conflict-free, simplest), (B) a hold-loop
daemon (needs care: two processes on one CAN bus can conflict). User
deprioritized; the current mitigation is the gated-reset prompt + compact
end poses.

---

## 6. Known Failure Modes & Gotchas (each one actually happened)

1. **Stale files on disk.** Patched files silently not landing (cp missed,
   edits reverted). Symptom examples: fake 0.000 tracking error (missing
   setpoint bridge), objective flag doing nothing. ALWAYS `grep -c` after copy.
2. **Unprompted reset sag** (H5) — fixed by the gated prompt; watch for it in
   any NEW real script: the pattern `env.enable()` before the first `input()`
   is the bug.
3. **Firmware snap-back after hand-moving** the limp arm (H6). Never
   hand-position; use `--home-first`.
4. **Watchdog disable between runs** → reset demanded "so often". Expected
   behavior (H8); end runs in modest poses.
5. **Settling after reset** — after a reset the arm may still be settling when
   the script reads its baseline q; joints drift ~0.3 rad if commands start too
   early (seen in first_motion). Wait/settle before reading q0 after any reset.
6. **Fingertip coverage gap** — the dense collision model's link6 spheres do
   not reach the very fingertips (~last 5 cm unprotected by the table barrier).
   Known, accepted at low speeds; relevant when working close to the table.
7. **What the filter CANNOT do** (scope): it governs commanded velocities
   against modeled barriers only. It is powerless against: gravity/depower
   events (reset sag, e-stop, power_off), unmodeled objects (anything not in
   h_1 — a hand, a cable, clutter), and it is bypassed by design in `hold()`
   (commands measured q directly), `first_motion.py` (raw position test),
   the mirror (read-only), and partially in homing (relaxed filter). The
   hardware collision protection (level 3) and e-stop are the layers below it.

---

## 7. Validated Hardware Results (single arm)

- **Full barrier set on real** (limits + EE box + table + self-collision +
  base): 60 s / 6000 steps @ qdot_max 0.25, clean, 0 violations, deflection max
  0.65, solve 0.12 ms. The architecture showcase run.
- **Tracking (setpoint bridge):** ~4 mrad RMS, 13–16 mrad max per joint
  (figures: tracking_true.png, actions_true.png).
- **Smooth motion:** waypoint+accel-limit @ 200 Hz confirmed visibly smooth on
  hardware.
- **Loop timing on real:** median loop 0.35 ms (read+solve+command), median QP
  solve 0.13 ms → 100–200 Hz trivially met with huge headroom.
- Recommended hardware filter settings (from the tuning study): identity
  objective for bring-up, alpha ≈ 4 (3–8 acceptable band), first runs at
  qdot_max 0.15 watched with e-stop.

---

## 8. Open Hardware Threads (ordered)

1. **DualPiperRealEnv** — the 12-DOF real plug for TWO arms. Stubbed
   (`make_dual_env(backend="real")` raises NotImplementedError). Open design
   question: CAN topology — one bus with two node IDs vs. two separate CAN
   interfaces (can0/can1); check whether the two Pipers have configurable node
   IDs or each needs its own USB-CAN adapter. Mirror the single-arm patterns:
   per-arm setpoint bridges, gated reset per arm, hold-on-exit for both.
2. **Keep-alive** (H8, deferred) — becomes more attractive with two arms
   (double the reset sag annoyance).
3. **RL policy deployment** — the trained Isaac Lab reach policy plugs into
   `compute_nominal` unchanged; reproduce the pitch=90.0-RADIANS training quirk
   at deploy (`--goal-pitch 90.0`); deploy folder
   `/mnt/data/isaac_so_arm101/deploy/`. Use identity objective + alpha 4;
   first run slow and watched.
4. **MIT torque mode** — available in piper_control, unexplored; would enable
   Dynamic (torque-level) OSCBF later.
5. **Fingertip spheres** — extend link6 coverage if close-to-table gripper work
   starts.

---

## 9. Key Code (verbatim)

### The gated-reset pattern (must be in every real script)
```python
env = make_env("real", qdot_max=args.qdot_max, dt=args.dt)
# SAFETY: the reset inside enable() power-cycles and the arm SAGS/DROPS.
if not env.is_ready():
    print("Arm is NOT enabled. Enabling will RESET it:")
    print("  the arm briefly DEPOWERS and will SAG/DROP under gravity.")
    print("  Put it in a safe, compact, supported pose NOW.")
    try:
        input("Press Enter to RESET + enable (Ctrl-C to abort)... ")
    except KeyboardInterrupt:
        print("aborted; arm left untouched."); return
env.enable()   # no-op if already ready; resets only after confirmation
```

### The setpoint bridge (core of apply_control in piper_real_env.py)
```python
qdot_safe = np.clip(qdot_safe, -self.qdot_max, self.qdot_max)
q_meas = np.asarray(self.robot.get_joint_positions(), float)
if self._q_setpoint is None:
    self._q_setpoint = q_meas.copy()
self._q_setpoint = self._q_setpoint + qdot_safe * dt
self._q_setpoint = np.clip(self._q_setpoint,
                           q_meas - self.setpoint_leash,    # leash = 0.05 rad
                           q_meas + self.setpoint_leash)
self._q_setpoint = np.clip(self._q_setpoint, self.q_min, self.q_max)
self.robot.command_joint_positions(self._q_setpoint.tolist())
```

### CAN bring-up inside the runners
```python
from piper_control import piper_connect
ports = piper_connect.find_ports()
piper_connect.activate(ports)
if not piper_connect.active_ports():
    raise SystemExit("No active CAN ports.")
```

### The filtered homing routine (go_home / _go_home)
```python
HOME_POSE = np.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0])   # OPEN pose (H6)
# uses a RELAXED filter (joint limits + table only) because the full filter's
# self-collision/base margins block some benign poses; main loop = FULL filter.
env.reset_setpoint()
brain = joint_space_p_controller(HOME_POSE, kp=0.8, qdot_clip=qdot_max)
for _ in range(2400):                      # 12 s cap @ 200 Hz
    q = np.asarray(env.get_joint_state(), float)
    if np.max(np.abs(HOME_POSE - q)) < 0.02: break
    env.apply_control(np.asarray(cbf_relaxed.safety_filter(q, brain(q)), float))
    time.sleep(dt)
env.reset_setpoint()
```

### The accel limiter (post-filter, in the smooth runner's loop)
```python
dv_max = args.accel_max * args.dt          # accel_max default 0.5 rad/s^2
dv = np.clip(qdot_safe - prev_safe, -dv_max, dv_max)
qdot_cmd = prev_safe + dv
prev_safe = qdot_cmd
env.apply_control(qdot_cmd)
```

### Typed data flow (the whole contract)
```
arm  --q (6,) rad, POSITION-->  brain
brain --qdot_des (6,) rad/s-->  filter (cbf.safety_filter(q, qdot_des))
filter --qdot_safe (6,) rad/s-->  body plug (env.apply_control)
body  --q_setpoint (6,) rad, POSITION-->  real arm (the ONLY vel->pos
                                           conversion, inside PiperRealEnv)
```
(12-vectors for the future dual-arm real env, same contract.)

---

## Quick Decision Table

| I want to... | Command |
|---|---|
| Check arm alive (no motion) | `python -m oscbf.sim_to_real.piper_real_env` |
| Interactive env session | `python3 -i oscbf/sim_to_real/startup.py` |
| First tiny motion | `python -m oscbf.sim_to_real.first_motion --joint 0 --delta 0.05` |
| Closed-loop to target | `python -m oscbf.sim_to_real.run_real` |
| URDF-vs-real check | `python -m oscbf.sim_to_real.mirror_real_in_sim` |
| Random demo (real, cautious) | `...run_filtered_random_self_ext_col_v3 --backend real --steps 300 --qdot_max 0.15` |
| Smooth demo (real) | `...run_filtered_smooth --backend real --brain waypoint --dt 0.005 --qdot_max 0.25 --accel_max 0.5 --home-first` |
| EMERGENCY | e-stop in hand; or `sudo ip link set can0 down` |
