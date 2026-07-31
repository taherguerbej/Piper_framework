# Dual-Piper command sheet — from a fresh terminal

**CAN mapping — SOLVED 2026-07-27, no longer a per-session ritual.**
`canN` names are assigned by USB enumeration order and were seen swapped on
2026-07-21 and 2026-07-23. That is now fixed at two layers, both keyed on each
candleLight adapter's unique **USB serial** (which follows the adapter into any
port, host, or boot):

- **Code:** `oscbf/dual_arm/can_ports.py`. Every `oscbf.dual_arm` script
  resolves L/R from the serial automatically — **stop passing `--can-left` /
  `--can-right`.** If it cannot resolve, it raises instead of guessing.
- **System:** `tools/70-piper-can.rules` (udev) pins the interface *names* to
  `can_left` / `can_right`, so raw `ip` / `candump` / `robot_ops --can-port`
  are unambiguous too. Install per the header comment in that file.

Check the current mapping any time (read-only):
```bash
python -m oscbf.dual_arm.can_ports
```
This pins the **adapter**, not the arm — the invariant is "this adapter is
cabled to this arm". Label the adapters physically; if you ever re-cable,
update the serials in BOTH `can_ports.py` and `70-piper-can.rules`.

Base separation 0.32 m.

⚠️ **Kill switch on a dual rig:** `sudo ip link set can0 down` only kills ONE
arm. To drop both regardless of interface names:
```bash
sudo ip -br link show type can | awk '{print $1}' | xargs -rn1 sudo ip link set down
```
(`source tools/piper-can-aliases.sh` gives you this as `canoff`, plus `canup`.)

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
python -m oscbf.robot_ops status --can-port can_left    # left / camera arm
python -m oscbf.robot_ops status --can-port can_right   # right / reach arm
```
Good: `motor errors: NONE`, `control_mode=CAN_COMMAND` (or STANDBY before
first enable), firmware 1.6.post5.

## 3. Enable (arm DEPOWERS + SAGS on first enable — support it; re-runs are no-op)

Preferred (added 2026-07-21, validated on rig): enable BOTH arms in one
process, with a read-only collision-model pre-check (inter-arm + table
clearance) and per-arm firmware-1.6 streamed recovery. Both arms sag together
on reset — support both.

```bash
python -m oscbf.dual_arm.dual_enable    # ports resolved automatically by adapter serial
```

Single-arm fallback:

```bash
python -m oscbf.robot_ops enable --can-port can_left
python -m oscbf.robot_ops enable --can-port can_right
```

**If enable fails / arm misbehaves:**
- `control_mode=TEACH_MODE` → press the physical mode button on that arm's base.
- `motor errors: [N]` → clear then retry enable:
  ```bash
  python -c "
  from piper_control import piper_interface
  import time
  r = piper_interface.PiperInterface(can_port='can_right')  # <- the faulted arm
  r.clear_joint_errors(); time.sleep(0.5)
  print('errors now:', r.get_motor_errors()); print('mode:', r.control_mode)"
  ```
- Error survives the clear → power-cycle that arm's PSU (arm supported!), retry.
- `reset_arm` TimeoutError, ctrl_mode stuck STANDBY → known fw 1.6 issue;
  streamed recovery runs automatically; if it fails, mode button + retry.

## 3b. Jog ONE joint (filtered, commanded — no manual/teach-mode needed)

```bash
python -m oscbf.robot_ops jog --can-port can_right --joint 6 --to-deg 90
```
Same relaxed filter + gated enable as `home`; other 5 joints stay put.
Refuses targets outside the URDF limit for that joint before moving.

## 4. Home (filtered move to open pose — do this before recording/replay)

Preferred (added 2026-07-21): ONE process homes BOTH arms together under a
single 12-DOF filter — same relaxed per-arm barriers as single-arm homing,
PLUS the inter-arm collision term (which two separate `robot_ops home`
processes cannot provide):

```bash
python -m oscbf.dual_arm.dual_home --mode dry    # read-only preview first
python -m oscbf.dual_arm.dual_home --mode live   # validated on rig 2026-07-21
```

Single-arm fallback (two terminals, no inter-arm awareness — keep the arms
visually clear of each other):

```bash
python -m oscbf.robot_ops home --can-port can_left
python -m oscbf.robot_ops home --can-port can_right
```
Known: may stall short on j4 (~0.5 rad) or j6 (from low poses). Re-run from
the partially-homed pose, or hand-position with the arm disabled.

**Right-arm bracket note (2026-07-21, corrected 2026-07-23):** the right arm's
camera bracket is physically bolted 180° opposite the left's (visible as a
"flipped EE" at home). The original note claimed this was NOT a joint-zero
offset — that was WRONG: the right arm's j6 firmware zero was also in a dead
frame and was re-zeroed 2026-07-23 (see `ZERO_SET_FINDINGS.md`). Both were
true at once: a physical 180° bracket flip AND a real encoder-zero mismatch. All
`oscbf.dual_arm` scripts now load the right arm with `zed_mirrored=True`
so the CBF spheres cover the real bracket side. The PyBullet twin still
DRAWS the bracket on the left-arm side for both (shared URDF visual,
cosmetic only).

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

# PREVIEW the replay in PyBullet before hardware (added 2026-07-27): same CBF,
# same tracking bridge, sim env instead of CAN. --from-real starts the twin at
# the real arms' poses (read-only) so ease-to-start is previewed too.
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz --mode sim --from-real

# then the hardware ladder:
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz --mode dry
python -m oscbf.dual_arm.dual_policy_record_replay replay traj_v3.npz --mode live
```
⚠️ The `--mode sim` preview is kinematic/geometric only. It CANNOT catch a
firmware encoder-zero mismatch: if a joint was re-zeroed after the recording
was made, the recording is in a dead frame for that joint and the preview will
still look perfect. Re-record after any re-zero.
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
python -m oscbf.robot_ops off --can-port can_left
python -m oscbf.robot_ops off --can-port can_right
```

---

## Panic reference

| Situation | Action |
|---|---|
| Anything moving wrong | Ctrl-C (every loop exits to HOLD, powered, no drop) |
| Need hard stop | e-stop; arms drop — that's what it's for |
| Cut CAN to BOTH arms | `canoff` (from `tools/piper-can-aliases.sh`). NOT `ip link set can0 down` — that drops only one arm |
| Arm holding, want it limp | `robot_ops off` (parks compact first) — or support arm + power off PSU |
| After ANY manual repositioning | re-run `enable` (re-anchors setpoint), arms may be in TEACH_MODE (mode button) |
| Watchdog disabled arm after script exit | just run `enable` again (no-op reset if still ready) |

Session context: `HANDOFF_dual_arm_v3_deploy_2026-07-16.md` (same directory).
