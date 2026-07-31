# Dual-Piper Command Cheat Sheet

*Last updated 2026-07-27.* Authoritative operator reference.
Background: `HANDOFF_hardening_2026-07-27.md` · `CALIBRATION_REPORT_j6.md` ·
`VERIFICATION_findings.md`

---

## ✅ CAN mapping is SOLVED — stop passing `--can-left` / `--can-right`

`can0`/`can1` come from USB **enumeration order** and swapped on 07-21 and 07-23.
Arms are now resolved from each adapter's **USB serial**, which follows the
adapter into any port, host, or boot.

| Role | Adapter serial | USB socket |
|------|----------------|------------|
| LEFT / camera (+y) | `003E00365746570F20383839` | `-5.1.1` |
| RIGHT / reach (−y) | `001D00375746571620383839` | `-4.1.1` |

Every dual script prints its resolution on startup — **this line is your
confirmation before motion**:

```
[can_ports] resolved by adapter serial: LEFT=can1, RIGHT=can0
```

If it can't resolve, it **raises** rather than guessing. The flags still exist
for debugging a stale mapping; pass **both or neither** (one alone is refused).

⚠️ **This pins the ADAPTER, not the ARM.** Nothing reads anything from the robot.
Move the CAN cables between adapters and the mapping inverts silently, printing
the same reassuring line. **Label the adapters.** The mirror check is no longer a
per-session ritual, but it IS still required **after any re-cabling**.

Base separation **0.32 m**.

---

## 🛑 Kill switch — `sudo ip link set can0 down` only kills ONE arm

```bash
source tools/piper-can-aliases.sh   # once per terminal
canoff                              # drops BOTH arms
canup                               # brings both back up @ 1 Mbit
canwho                              # which adapter is which arm
```

---

## 0. Every fresh terminal

```bash
conda activate oscbf
cd /mnt/data/oscbf-piper-fork
source tools/piper-can-aliases.sh
```

## 1. CAN up + verify mapping

```bash
python -m oscbf.robot_ops connect          # sudo, idempotent
python -m oscbf.dual_arm.can_ports         # read-only mapping check
```

## 2. Health check — READ-ONLY, safe anytime

```bash
python -m oscbf.robot_ops status --can-port can1    # LEFT / camera
python -m oscbf.robot_ops status --can-port can0    # RIGHT / reach
python -m oscbf.robot_ops.dual_preflight            # both
```

**Good:** `motor errors: NONE`, `control_mode=CAN_COMMAND` (or `STANDBY` before
first enable), `firmware 1.6.post5`, **non-zero** joint values.
**Bad:** all-zero `q` + firmware timeout → that arm isn't communicating. Fix the
hardware (power / e-stop / cables), not the software.

## 3. Digital twin (mirror) — READ-ONLY, zero risk

```bash
python -m oscbf.dual_arm.mirror_dual_in_sim
```
Move a real arm by hand; the matching `L=`/`R=` line must change. **Run this
after any re-cabling.** *(Cosmetic: the right bracket draws on the left side —
shared URDF visual, no functional effect.)*

---

## 4. Enable — arms SAG on first enable, support them

```bash
python -m oscbf.dual_arm.dual_enable                 # BOTH (preferred)
python -m oscbf.robot_ops enable --can-port can0     # single arm
```
Re-runs are a no-op (no reset, no drop).

**If enable misbehaves:**
- `control_mode=TEACH_MODE` → press the physical mode button on that arm's base.
- `motor errors: [N]` → clear and retry. **`clear_joint_errors` is a METHOD on a
  `PiperInterface` object — it does NOT take a port string:**
  ```bash
  python -c "
  from piper_control import piper_interface
  import time
  r = piper_interface.PiperInterface(can_port='can0')   # <- the FAULTED arm
  r.clear_joint_errors(); time.sleep(0.5)
  print('errors now:', r.get_motor_errors()); print('mode:', r.control_mode)"
  ```
- Error persists → power-cycle that arm's PSU (arm supported!), retry.
- `reset_arm` TimeoutError / stuck STANDBY → known fw-1.6 issue; streamed
  recovery runs automatically. If it fails: mode button, then retry.

## 5. Home — do this BEFORE recording

```bash
python -m oscbf.dual_arm.dual_home --mode dry        # preview
python -m oscbf.dual_arm.dual_home --mode live       # BOTH, one 12-DOF filter
python -m oscbf.robot_ops home --can-port can0       # single arm
```
Homing is what removes the out-of-envelope start transient from recordings.
Step budget is 18 s; a shortfall now prints an explicit
`DIAGNOSIS: STILL CONVERGING` (re-run) vs `BLOCKED` (find the obstruction).

## 6. Jog ONE joint

```bash
python -m oscbf.robot_ops jog --can-port can0 --joint 6 --to-deg -90
python -m oscbf.robot_ops jog --can-port can0 --joint 6 --to -0.7282
```
Other five joints hold. Refuses targets outside the URDF limit **or** that arm's
soft clamp (LEFT j6 ≤ +1.30). Large sweeps may tail off short — re-run to finish.

---

## 7. Dual-arm filtered demo

```bash
python -m oscbf.dual_arm.run_dual_filtered --backend sim --brain random
python -m oscbf.dual_arm.run_dual_filtered --backend real --qdot_max 0.15 --mode dry  --steps 500
python -m oscbf.dual_arm.run_dual_filtered --backend real --qdot_max 0.15 --mode hold --steps 500
python -m oscbf.dual_arm.run_dual_filtered --backend real --qdot_max 0.15 --mode live --steps 500
```
Watch `min_inter` (keep > 0) and `barrier_defl`. Ctrl-C = safe hold, never a drop.

## 8. v3 policy — record → preview → replay (the validated deploy path)

```bash
# 1. RECORD (policy runs ONLY in PyBullet; --from-real seeds from real poses, read-only)
python -m oscbf.dual_arm.dual_policy_record_replay record \
    --target-pos 0.325 -0.175 0.35 --duration 20 --from-real --out traj_v5.npz

# 2. PREVIEW in sim before any hardware touches it
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v5.npz --mode sim --from-real

# 3. HARDWARE ladder
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v5.npz --mode dry
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v5.npz --mode live
```

Target frame: origin = midpoint between bases, x forward, y toward the LEFT arm.
Trained box: x 0.25–0.40, y −0.30…−0.05, z 0.25–0.45.

**Optional record knobs (all default OFF — raw policy motion):**

| Flag | Effect |
|---|---|
| `--stop-dist 0.05` | end recording once converged for 1 s — **kills the limit-cycle wander** |
| `--ema 0.3` | damps the policy's target (doesn't change what it observes) |
| `--accel-max 0.5` | slew-rate clamp; continuous velocity by construction |
| `--qdot-max 0.25` | faster. Replay caps at `min(flag, recording)` — record fast, replay slow |
| `--alpha-gain 4` | gentler CBF push-back. Default 15; 4 is **unvalidated** for this workload |

**Abort gate (armed by default on replay):** `--abort-track-err 0.15`
`--abort-window 0.5`. `0` disables. A trip means a joint is commanded and not
moving — treat it as real.

## 8b. v3 policy — live closed loop ⚠️ NEVER RUN POST-FIX

```bash
python -m oscbf.dual_arm.dual_policy_deploy --mode dry  --target-pos 0.325 -0.175 0.35 --duration 5
python -m oscbf.dual_arm.dual_policy_deploy --mode hold --target-pos 0.325 -0.175 0.35 --duration 5
python -m oscbf.dual_arm.dual_policy_deploy --mode live --target-pos 0.325 -0.175 0.35 --qdot-max 0.15 --duration 20
```
Record→replay (step 8) is the validated path. Deploy's `StallAbortGate` is wired
but has never been exercised on hardware.

## 9. Park + power off — the ONLY sanctioned depower path

```bash
python -m oscbf.dual_arm.dual_off                   # BOTH (preferred)
python -m oscbf.robot_ops off --can-port can1
python -m oscbf.robot_ops off --can-port can0
```
Both ease to compact rest, then depower and settle under gravity — support both.
Ctrl-C before the final `yes` holds them powered.

---

## Reading the log lines

```
[can_ports] resolved by adapter serial: LEFT=can1, RIGHT=can0
[config] soft joint-limit override LEFT: j6 -> [-2.0944, +1.3000] rad
  [  6.0s] track_err=0.023 rad  sat=0.190  barrier=0.011  [control_limit]
```

| Field | Healthy | What it means |
|---|---|---|
| `track_err` | ≤ 0.05 rad, flat | replay tracking error; gate fires at 0.15 sustained 0.5 s |
| `sat` | large, steady | benign `qdot_max` clamping — **ignore it** |
| `barrier` | ~0.02–0.09 | **real** safety work |
| `[...]` | `control_limit` | which barrier group is binding; a collision group appearing is notable |

**Do not compare `sat`+`barrier` totals between `record` and `replay`** — record's
`qdot_des` is ~100× larger. Only `barrier` is comparable.

---

## j6 calibration reference (burned 2026-07-23)

| Quantity | Value |
|---|---|
| RIGHT wall faces (post-re-zero) | **+2.270 / −3.717** rad |
| LEFT envelope | **+1.401 / −2.848** rad |
| Both arms level (jaw plane) at | **j6 = −0.7282** rad |
| RIGHT firmware window | ±2.094, entirely inside travel |

Drift check: jog both arms to `j6 = -0.7282`; both jaw pairs must sit level at
the same commanded value.

**LEFT j6 is soft-clamped to +1.30** (`robot_ops/config.py`) — physical
resistance at +1.401, *inside* its firmware window (likely ZED cable drag).
Keyed by adapter serial; applied to setpoint clip, CBF barrier, and jog refusal.
RIGHT has no clamp.

**Right-arm "flipped EE" — BOTH things were true at once.** The bracket is bolted
180° opposite the left's, AND there was a real j6 encoder-zero mismatch
(δ ≈ −2.06 rad), re-zeroed in firmware 2026-07-23. The re-zero did **not** un-flip
the bracket, so `load_piper(zed_mirrored=True)` on the right arm **STAYS** —
dropping it puts the CBF's wrist spheres on the wrong side of link6.

---

## Trajectories

| File | Final dist | Status |
|---|---|---|
| `traj_v3.npz` | 0.0863 m | **Live-verified on hardware.** Un-homed start (skips 118 steps). Keep as fallback. |
| `traj_v4.npz` | 0.0310 m | Homed start. **Never replayed on hardware**, and recorded while `alpha_gain=4` (default is now 15) — **re-record before trusting.** |

---

## Panic reference

| Situation | Action |
|-----------|--------|
| Anything moving wrong | **Ctrl-C** — every loop exits to HOLD (powered, no drop) |
| Cut CAN to **both** arms | **`canoff`** — NOT `ip link set can0 down`, that drops only one |
| Need a hard stop | **e-stop** — arms drop; that's what it's for |
| Arm holding, want it limp | `dual_off` / `robot_ops off` (parks compact first) |
| After ANY manual repositioning | re-run `dual_enable` (re-anchors setpoint); may be in TEACH_MODE → mode button |
| Watchdog disabled arm after script exit | run `dual_enable` again |
| All-zero `q` + firmware timeout | that arm isn't communicating — power / e-stop / cables |
| Wrong arm moves | CAN cables swapped between adapters — verify with the mirror, then fix the serials |
| Abort gate fired | a joint is commanded but not moving. Find the block. Don't just re-run |

---

## Traps that are still traps

1. **The `--mode sim` preview is kinematic only.** It cannot see firmware encoder
   zeros — a recording made before a re-zero previews perfectly and still faults
   the arm. Re-record after any re-zero.
2. **Serial resolution pins the adapter, not the arm.** Re-cabling inverts it
   silently.
3. **`zed_mirrored=True` on the right arm stays**, re-zero notwithstanding.
4. **`clear_joint_errors` needs a `PiperInterface` object**, not a port string.
5. **Sustained commands into a hard joint limit trip a motor driver fault** and
   the arm self-disables. That's what `joint_limit_factor=0.9` and the abort gate
   exist to prevent.

---

## Tests / dev

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -q     # 17 passing
```
The env var is required — ROS2's `launch_testing` plugin autoloads from
`/opt/ros/humble` and crashes on a missing `lark`.

**One-time:** install the udev rule so interface names stop moving:
```bash
sudo cp tools/70-piper-can.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
# then unplug + replug BOTH adapters
ip -br link show type can        # expect can_left / can_right
```
After that, `--can-port can_left` / `can_right` replace `can1` / `can0` above.
Dual commands are unaffected — they resolve either way.
