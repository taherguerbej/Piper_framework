# Dual-Piper command sheet — from a fresh terminal

**CAN mapping (verified 2026-07-16 — memorize this):**
`can1` = LEFT / camera arm (+y side) · `can0` = RIGHT / reach arm (−y side)
Base separation 0.32 m. All `oscbf.dual_arm` scripts have these as defaults;
only the per-arm `robot_ops` commands need explicit `--can-port`.

---

## 0. Every fresh terminal

```bash
conda activate oscbf
cd /mnt/data/oscbf-piper-fork
```

## 1. Bring the CAN buses up (needs sudo, idempotent)

```bash
python -m oscbf.robot_ops connect
```

## 2. Health check, per arm (READ-ONLY, safe anytime)

```bash
python -m oscbf.robot_ops status --can-port can1   # left / camera arm
python -m oscbf.robot_ops status --can-port can0   # right / reach arm
```
Good: `motor errors: NONE`, `control_mode=CAN_COMMAND` (or STANDBY before
first enable), firmware 1.6.post5.

## 3. Enable (arm DEPOWERS + SAGS on first enable — support it; re-runs are no-op)

```bash
python -m oscbf.robot_ops enable --can-port can1
python -m oscbf.robot_ops enable --can-port can0
```

**If enable fails / arm misbehaves:**
- `control_mode=TEACH_MODE` → press the physical mode button on that arm's base.
- `motor errors: [N]` → clear then retry enable:
  ```bash
  python -c "
  from piper_control import piper_interface
  import time
  r = piper_interface.PiperInterface(can_port='can0')  # <- the faulted arm
  r.clear_joint_errors(); time.sleep(0.5)
  print('errors now:', r.get_motor_errors()); print('mode:', r.control_mode)"
  ```
- Error survives the clear → power-cycle that arm's PSU (arm supported!), retry.
- `reset_arm` TimeoutError, ctrl_mode stuck STANDBY → known fw 1.6 issue;
  streamed recovery runs automatically; if it fails, mode button + retry.

## 4. Home (filtered move to open pose — do this before recording/replay)

```bash
python -m oscbf.robot_ops home --can-port can1
python -m oscbf.robot_ops home --can-port can0
```
Known: may stall short on j4 (~0.5 rad) or j6 (from low poses). Re-run from
the partially-homed pose, or hand-position with the arm disabled.

## 5. Digital twin / mirror (READ-ONLY, zero risk — sanity-check everything)

```bash
python -m oscbf.dual_arm.mirror_dual_in_sim
```
Both real arms mirrored live into PyBullet at 50 Hz. Right arm's camera bar
is the intentional fictive cam. Ctrl-C to stop.

## 6. Dual-arm filtered demo (synthetic brain + inter-arm CBF)

```bash
# sim preview (PyBullet window):
python -m oscbf.dual_arm.run_dual_filtered --backend sim --brain random

# real, reality ladder (dry = no enable/no motion; hold = enabled, no motion):
python -m oscbf.dual_arm.run_dual_filtered --backend real --qdot_max 0.15 --mode dry  --steps 500
python -m oscbf.dual_arm.run_dual_filtered --backend real --qdot_max 0.15 --mode hold --steps 500
python -m oscbf.dual_arm.run_dual_filtered --backend real --qdot_max 0.15 --mode live --steps 500
```
Watch `min_inter` (stay > 0) and `deflection`. Ctrl-C = safe hold, never a drop.

## 7. v3 policy — record in sim, replay on hardware (preferred path)

```bash
# record: policy runs ONLY in PyBullet; --from-real = start at real poses (read-only)
python -m oscbf.dual_arm.dual_policy_record_replay record \
    --target-pos 0.325 -0.175 0.35 --duration 10 --from-real --out traj_v3.npz
# (optional smoothing: --accel-max 0.5 --ema 0.3 --stop-dist 0.07; default = raw motion)

# review the GUI motion, then the ladder:
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz --mode dry
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz --mode live
```
Target frame: origin = midpoint between bases, x forward, y toward the LEFT
(camera) arm. Trained target box: x 0.25–0.40, y −0.30…−0.05, z 0.25–0.45.
During replay, `defl` ≈ 0 is expected; a spike = reality diverged, CBF is
containing it.

## 8. v3 policy — live closed-loop on hardware (only after 7 works)

```bash
python -m oscbf.dual_arm.dual_policy_deploy --mode dry  --target-pos 0.325 -0.175 0.35 --duration 5
python -m oscbf.dual_arm.dual_policy_deploy --mode hold --target-pos 0.325 -0.175 0.35 --duration 5
python -m oscbf.dual_arm.dual_policy_deploy --mode live --target-pos 0.325 -0.175 0.35 --qdot-max 0.15 --duration 20
```
Dry-mode note: output freezes at a saturated fixed point after ~0.5 s — dry
artifact (arms don't move), only the FIRST printed line is meaningful (q_des
must be within joint limits). Refuses hold/live if any joint starts outside
the 90% envelope — home first.

## 9. Park + power off (end of session; ONLY sanctioned depower path)

```bash
python -m oscbf.robot_ops off --can-port can1
python -m oscbf.robot_ops off --can-port can0
```

---

## Panic reference

| Situation | Action |
|---|---|
| Anything moving wrong | Ctrl-C (every loop exits to HOLD, powered, no drop) |
| Need hard stop | e-stop; arms drop — that's what it's for |
| Arm holding, want it limp | `robot_ops off` (parks compact first) — or support arm + power off PSU |
| After ANY manual repositioning | re-run `enable` (re-anchors setpoint), arms may be in TEACH_MODE (mode button) |
| Watchdog disabled arm after script exit | just run `enable` again (no-op reset if still ready) |

Session context: `HANDOFF_dual_arm_v3_deploy_2026-07-16.md` (same directory).
