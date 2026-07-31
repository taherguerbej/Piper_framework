# HANDOFF: Full Dual-Arm Deployment Pipeline
# From CAN connection → RL policy → OSCBF safety filter → real robot motion

> Synthesizes: `HANDOFF_real_robot_control.md` + `EXPLORATION_hw_stack.md` +
> the `robot_ops` build session + first validated real hardware run.
> Hand this to a fresh Claude session alongside `HANDOFF_real_robot_control.md`.

---

## 0. What exists and what doesn't (start here)

| Component | Status |
|---|---|
| Single-arm CAN control (`can0`) | ✅ Validated on hardware, 4 mrad RMS tracking |
| OSCBF safety filter (single arm, 6-DOF) | ✅ Validated — full barrier set, 0 violations |
| `robot_ops` CLI (connect/status/enable/run/off) | ✅ Built and used in hardware session |
| RL policy (Isaac Lab, teacher-student) | ✅ Trained (v3, ~0.084 m pos error), not yet deployed to real |
| RL → OSCBF integration (single arm) | 🔶 Designed, not wired up and tested on real |
| Dual-arm CAN control (`can0` + `can1`) | 🔶 `DualPiperRealEnv` stubbed, raises `NotImplementedError` |
| Dual-arm OSCBF (12-DOF barriers) | 🔶 Architecture known, not implemented |
| Full pipeline (dual-arm RL + OSCBF → real) | 🔴 Not built — this is the target |

---

## 1. The target architecture (what to build toward)

```
Isaac Lab trained policy
    │  obs: [q_left(6), q_right(6), goal(3), camera_features]
    │  act: qdot_des_left(6) + qdot_des_right(6)  → (12,) rad/s
    ▼
DualPiperRealEnv.step(qdot_des_12)
    ├─ left arm:  cbf_left.safety_filter(q_left,  qdot_des[:6])  → qdot_safe_left
    └─ right arm: cbf_right.safety_filter(q_right, qdot_des[6:]) → qdot_safe_right
         │  (inter-arm avoidance: shared barrier h_inter in the 12-DOF case)
         ▼
    PiperRealEnv_left.apply_control(qdot_safe_left)   → setpoint bridge → can0
    PiperRealEnv_right.apply_control(qdot_safe_right) → setpoint bridge → can1
```

Key design decisions already made (don't revisit without the full §5 log):
- Setpoint bridge (velocity→position integration), NOT raw velocity mode
- `piper_control`'s `reset_arm()` for init, NOT raw `piper_sdk`
- OSCBF as **deployment-only safety filter** (NOT in training loop)
- Identity objective + alpha≈4 for bring-up; task objective for trained policy

---

## 2. The current entry point: `robot_ops` CLI

Location: `/mnt/data/oscbf-piper-fork/oscbf/robot_ops/`
Built in this conversation. Single-arm only currently, but all the safety
patterns for dual-arm should replicate from here.

### Full session command sequence (single arm, validated)

```bash
# --- ONE-TIME PER TERMINAL ---
source /mnt/data/miniconda3/etc/profile.d/conda.sh
conda activate oscbf
cd /mnt/data/oscbf-piper-fork

# --- ONE-TIME PER POWER CYCLE ---
python -m oscbf.robot_ops connect        # CAN up, find/activate ports

# --- EVERY SESSION ---
python -m oscbf.robot_ops status         # preflight: CAN + SDK + joint reads + motor errors
python -m oscbf.robot_ops enable         # gated: prints current q, requires typing 'yes' if arm not ready

# --- MOTION ---
python -m oscbf.robot_ops run smooth --backend real --steps 3000 --qdot_max 0.2 --home-first
# or
python -m oscbf.robot_ops run random --backend real --steps 3000 --qdot_max 0.2 --home-first

# --- SHUTDOWN ---
python -m oscbf.robot_ops off            # drive to compact pose → prompt → depower
```

### What each `robot_ops` module does

| Module | Role | Motion? |
|---|---|---|
| `preflight.py` | CAN up check, SDK connect, 10 joint reads, motor errors, firmware | NO |
| `safety.py` | `gated_enable()` (the ONLY place `.enable()` is called), `SafeSession` ctx mgr, `check_health()` | enable only |
| `homing.py` | `HOME_POSE=[0,0.5,-0.5,0,0.1,0]`, relaxed CBF, `go_home(max_steps=2400)` | YES |
| `config.py` | Barrier set dataclasses (EE box, table, self-collision, base, alphas) | NO |
| `__main__.py` | CLI argparse for all subcommands | — |

### Key invariant (verified by grep at build time)
```bash
grep -rn "\.enable(" oscbf/robot_ops/
# must show .enable() ONLY inside safety.py — nowhere else
```

---

## 3. Known hardware failure modes (all real, all happened)

### 3a. `reset_arm` TimeoutError (happened this session)
**Symptom:** `TimeoutError: reset_arm` during `enable` after arm typed 'yes'.
**Cause:** Arm was in teach/leader mode (`teach_status ≠ OFF`). `disable_arm`
waits for teach OFF, eats the full 10 s timeout.
**Fix sequence:**
1. Retry `python -m oscbf.robot_ops enable` once — sometimes one window isn't enough.
2. `python -m oscbf.robot_ops status` → look at `teach_status`.
3. If teach mode: manually exit teach mode via the physical controller (this is
   what worked in this session — teach the arm to exit teach mode with the pendant).
4. If still stuck: physical power cycle → `connect` → `status` → `enable`.
**Gap in robot_ops:** `safety.py` currently lets `TimeoutError` escape as a raw
traceback instead of catching it, printing `control_mode`/`teach_status`/motor
errors, and giving the retry-vs-power-cycle guidance. **Patch needed in safety.py.**

### 3b. Homing stopped short (0.458 rad short @ 2400 steps)
**Symptom:** `[home] WARNING: stopped 0.458 rad short after 2400 steps.`
**Likely cause:** Table barrier in the relaxed homing filter blocking j3 as the
elbow swings toward 0. The start pose `[-0.35, 0.52, -0.32, 0.49, 0.40, -0.02]`
has j3≈0.49 rad; HOME has j3=0 rad — the elbow drops toward the table zone.
**Diagnostic:** `python -m oscbf.robot_ops home` from a different start pose;
watch which joint stalls. Also: add per-joint residual printout to homing.
**Gap in robot_ops:** on shortfall, `homing.py` should print per-joint residual
`(target − actual)` and mean filter deflection during homing.

### 3c. Filter intervention report ambiguity
**Symptom:** "filter active 99.6% of steps, deflection median 0.11 rad/s" —
unclear if this includes accel-limiter clipping or only CBF deflection.
**Gap:** intervention report should separate accel-limiter clipping from barrier
deflection. Also clarify whether `des` is pre- or post-AccelLimiter.

### 3d. Others (from HANDOFF_real_robot_control.md §6)
- Stale files on disk → always `grep -c "_q_setpoint" piper_real_env.py` (must be 11)
- Firmware snap-back after hand-moving the limp arm → always use `--home-first`
- Watchdog disables arm between runs → end in compact pose
- Settling after reset → arm drifts ~0.3 rad if motion starts too fast after reset
- Fingertip coverage gap (last 5 cm of link6 unprotected by table barrier)

---

## 4. Three pending `robot_ops` patches (CC task, one session)

1. **`safety.py`:** wrap `env.enable()` call in try/except catching `TimeoutError`;
   print `control_mode`, `teach_status`, motor errors; say "retry" vs "power cycle";
   also document the manual teach-mode exit (pendant) in README_OPERATIONS.md.

2. **`homing.py`:** on shortfall print per-joint residual `(HOME − q_actual)` and
   mean filter deflection per joint during homing run.

3. **Intervention report:** separate accel-limiter clips from CBF deflection steps;
   clarify `des` reference point.

---

## 5. What needs to be built: the full pipeline

### Step A — Dual-arm CAN topology (hardware question first)

Before writing `DualPiperRealEnv` you need to answer:
- Do the two Piper arms have **different CAN node IDs** (can they share one bus)?
  Or do they each need their own USB-CAN adapter and interface (`can0` / `can1`)?
- Check: `piper_connect.find_ports()` — does it enumerate both adapters?
- If two buses: `DualPiperRealEnv` holds two `PiperRealEnv` instances, one per bus.
  If one bus: single interface, two node IDs, `piper_init.reset_arm` must target
  each node separately.
**Action:** plug in both arms, run `python -m oscbf.robot_ops connect`, inspect output.

### Step B — `DualPiperRealEnv`

Location: `oscbf/robot_ops/dual_env.py` (new file, extends robot_ops).
Replicate single-arm patterns exactly:
- Per-arm `PiperRealEnv` instances with independent setpoint bridges.
- Gated reset **per arm** — reset arm A, confirm, reset arm B, confirm (never
  simultaneously — one limp arm is bad enough).
- `hold()` on **both** arms in `SafeSession.__exit__`.
- `get_joint_state()` → `(12,)` = `[q_left(6), q_right(6)]`.
- `apply_control(qdot_safe_12)` → splits into per-arm `apply_control(qdot_safe[:6])`
  and `apply_control(qdot_safe[6:])`.
- Preflight runs status check on both arms before any enable.

### Step C — Dual-arm OSCBF

Two options:
1. **Decoupled (simpler, build first):** two independent 6-DOF CBF instances
   (`cbf_left`, `cbf_right`), filter each arm's qdot independently. No inter-arm
   constraint. Safe if arms are in separate workspaces; unsafe if they're close.
2. **Coupled (correct for close-range bimanual):** 12-DOF CBF with an inter-arm
   avoidance barrier `h_inter(q_left, q_right)`. Bigger QP, more complex Jacobians,
   but necessary for coordinated tasks like handoff or leaf harvest.
**Recommendation:** start with decoupled (Step C1) to get the pipeline running end-to-end,
then add `h_inter` once RL policy is validated on real.

For `config.py`: add `DualArmConfig` with two `SingleArmConfig`s + optional
`inter_arm_spheres` list (left-arm sphere, right-arm sphere, min distance).

### Step D — RL policy deployment

Policy trained in: `/mnt/data/isaac_so_arm101/deploy/`
Deploy folder has the exported policy (confirm exact filename with the other handoff).

**Known deployment quirk:** training used `pitch=90.0` in RADIANS (actually
degrees, was a bug that became a feature — the arm learned with that goal
representation). At deploy: `--goal-pitch 90.0` to reproduce training distribution.

**How to wire in:**
```python
# in robot_ops/__main__.py, new subcommand: `run policy`
from oscbf.robot_ops.policy_runner import load_policy, make_obs

policy = load_policy("/mnt/data/isaac_so_arm101/deploy/<checkpoint>.pt")

def policy_brain(q, goal, camera_features):
    obs = make_obs(q, goal, camera_features)   # match Isaac Lab obs normalization
    qdot_des = policy(obs)                      # (6,) for single arm, (12,) for dual
    return qdot_des
```

Drop into `control_loop.py`'s `brain` slot — same interface as `waypoint_minjerk_policy`
and `ou_noise_policy`. The OSCBF filter wraps it identically.

**First real deployment checklist:**
1. Sim first: `run policy --backend sim --steps 500` — verify policy actions are
   reasonable magnitude (should be < 0.3 rad/s typically).
2. Check obs normalization matches deploy exactly (the Isaac Lab `obs_buf` scaling).
3. Real, slow: `run policy --backend real --steps 200 --qdot_max 0.10 --home-first`
   with e-stop in hand and someone watching.
4. Scale: `--qdot_max 0.15` → `0.20` → `0.25`.
5. Use identity objective + alpha=4 for first runs (most conservative).

### Step E — Camera integration (for perception-conditioned policy)

- ZED X on Jetson Orin (IP: `10.42.0.63`, user `frlagx`), ROS2, ArUco detection.
- `pub_resolution=CUSTOM`, `pub_downscale_factor=2.0` → 960×540, `fx≈366`.
- Goal estimation: PnP/depth agreement 0.4–0.6 cm, reproj 0.07–0.17 px.
- Camera features feed into student policy (DINOv2-Small backbone planned).
- For initial deployment: hardcode the goal position (skip camera) → validate
  motion pipeline; add camera second.

---

## 6. Recommended build order

```
Week 1:
  [1] Patch robot_ops (3 fixes above, one CC session)
  [2] Answer CAN topology question (plug in second arm, run connect)
  [3] Build DualPiperRealEnv (Step B) with decoupled OSCBF (Step C1)
  [4] Test dual-arm sim: run random --backend sim on both arms

Week 2:
  [5] Dual-arm real bring-up: both arms status → enable (one at a time) → hold
  [6] Wire RL policy as a brain plugin (Step D), sim first
  [7] First real policy run, single arm, slow

Week 3+:
  [8] Dual-arm RL policy, decoupled CBF
  [9] Add h_inter if arms come close (bimanual coordination)
  [10] Camera integration (Step E)
```

---

## 7. File map (current state)

```
/mnt/data/oscbf-piper-fork/
├── oscbf/
│   ├── robot_ops/              ← USE THESE (new, safe, structured)
│   │   ├── __main__.py         CLI: connect/status/enable/home/run/off
│   │   ├── preflight.py        CAN + SDK + joint read checks
│   │   ├── safety.py           gated_enable, SafeSession, check_health
│   │   ├── homing.py           HOME_POSE, go_home, relaxed CBF config
│   │   ├── config.py           barrier set dataclasses
│   │   └── README_OPERATIONS.md  session ritual + command table + hw checklist
│   └── sim_to_real/            ← ARCHIVE (don't modify; PiperRealEnv imported from here)
│       ├── piper_real_env.py   ✅ setpoint bridge, verified current (grep=11)
│       ├── run_filtered_smooth.py  ✅ gated, OPEN HOME, accel limiter
│       ├── mirror_real_in_sim.py  ✅ read-only
│       ├── startup.py          ✅ interactive, gated
│       ├── run_filtered_random_self_ext_col_v3.py  🔴 ungated enable (sim only)
│       ├── piper_real_env_v0.py  🔴 DEAD (H3 creep bug — never import)
│       └── [all other runners]   🔴 stale ungated enable (sim only)

/mnt/data/piper_control/        ← UPSTREAM, DO NOT MODIFY (wrap only)
└── src/piper_control/
    ├── piper_init.py           reset_arm() — the correct enable sequence
    ├── piper_interface.py      PiperInterface — the SDK wrapper
    └── piper_connect.py        find_ports(), activate()

/mnt/data/isaac_so_arm101/      ← RL training repo
└── deploy/                     trained policy checkpoint (confirm filename)
```

---

## 8. Pre-flight ritual (every real session)

```bash
# Terminal 1 — working terminal
source /mnt/data/miniconda3/etc/profile.d/conda.sh && conda activate oscbf
cd /mnt/data/oscbf-piper-fork
grep -c "_q_setpoint" oscbf/sim_to_real/piper_real_env.py   # must be 11

# Terminal 2 — kill switch (pre-type, DO NOT press Enter yet)
sudo ip link set can0 down

# Physical: e-stop in hand, workspace clear, arm in compact supported pose

python -m oscbf.robot_ops connect
python -m oscbf.robot_ops status
python -m oscbf.robot_ops enable   # type 'yes' only after confirming arm is supported
```

---

## 9. Validated result from this session

**Run:** `run smooth --backend real --steps 3000 --qdot_max 0.2 --home-first`
- Preflight: OK (CAN up, SDK connected, 0.0022 ms/read, no motor errors)
- Enable: no-drop path (`arm already enabled + CAN_COMMAND`)
- Homing: reached within 0.458 rad (shortfall — see §3b for diagnosis)
- Loop: 3000 steps @ 200 Hz, solve 0.14 ms median, filter active 99.6%,
  deflection median 0.11, max 0.37 rad/s
- Hold on exit: `q=[0.242, 0.487, -0.397, 0.908, 0.347, 0.311]`
- First complete gated end-to-end run through the new robot_ops stack ✅

JAX/CUDA warning (`Unable to initialize backend 'cuda'`) is ignorable —
0.14 ms QP solve on CPU-JAX is well inside the 5 ms / 200 Hz budget.
