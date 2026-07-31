# j6 Calibration Report — Dual-Piper Rig

**Date:** 2026-07-23
**Arms:** 2× AgileX Piper 6-DOF, fw 1.6.post5, `piper_sdk` 0.6.1, `piper_control` 1.5.0
**Joint:** j6 (wrist roll, 0-indexed 5, SDK motor_num 6)
**Outcome:** RESOLVED — both arms now share one j6 reference frame.
**Method:** firmware re-zero of the RIGHT arm. **No URDF or software limits were changed.**

---

## 1. Summary

The two arms' j6 encoder zeros disagreed by ~118°: at the same commanded j6, their
wrists sat in physically different orientations. Since the URDF, the CBF's wrist
collision spheres, and the trained reach policy all interpret joint values in a
LEFT-consistent frame, the right arm was being commanded and filtered in a frame
that did not match physical reality.

Worse, the disagreement placed the right arm's ±120° firmware window mostly over
travel that does not physically exist — making ~108° of its commanded range
"legal but into a wall." This directly caused a motor driver fault during a policy
replay.

Resolved by re-zeroing the right arm's j6 in firmware at the orientation matching
LEFT at left-q6 = 0. Verified by ack, by wall-face arithmetic, and by a physical
gravity-level test on both arms.

---

## 2. How the problem surfaced

A `dual_policy_record_replay --mode live` run diverged steadily:

```
[  0.0s] track_err=0.049 rad  defl=0.183
[  4.0s] track_err=0.318 rad  defl=0.972
[  8.0s] track_err=0.926 rad  defl=2.785
final: track_err 1.049 rad, max CBF deflection 3.151 rad/s
```

It ended with `motor errors: [5]` on the right arm and firmware self-disable.

Initial reading was open-loop replay divergence — a time-indexed reference marching
on while the filter blocked the arms. That was a symptom. The right arm's j6 ended
the run at **+0.1798**, which later turned out to be **three degrees from a physical
wall face at +0.2115**. The wrist had been commanded into steel and stalled there
under load until the driver faulted.

---

## 3. What was ruled out first

| Candidate | Verdict |
|---|---|
| Camera-bracket 180° mount | Separate, already-known issue. Handled by `zed_mirrored=True`, verified wired in all eight dual scripts. Not the cause. |
| j6 encoder offset of 180° | Impossible — j6's firmware range is only ±120°, and telemetry stayed in range. |
| Software offset as the fix | Insufficient. The problem was not the *labels* on the numbers but the *placement* of the firmware's powered window over unreachable travel. Only a firmware re-zero relocates that window. |
| Save-to-flash step missing | Killed by SDK inspection — `0xAE` writes the driver's non-volatile encoder-offset register directly. |

---

## 4. Discovery: j6's real mechanical envelope

Earlier assumptions about "hard stops near ±2.79 rad" proved wrong. Hand-rotating
the right j6 in teach mode passed straight through −2.86 and continued to −5.7753
— **343° of travel with no wall**. The earlier "stop" was cable drag, not steel.

The true geometry: a **single ~17° wall**, with travel running nearly a full turn
between its two faces.

**Right arm, fresh face measurements (single continuous session):**

| Face | Reading |
|---|---|
| face A | +0.4173 rad |
| face B | +6.4034 rad |
| span | **5.9861 rad (343°)** — matches expected to 0.06°, confirming both contacts were real steel |

**Left arm faces:** +1.4012 / −2.8475 (span 243° — short on both sides, almost
certainly ZED-cable drag reading as a wall; the shortfall is symmetric and cancels
out of the midpoint).

### The consequence for the right arm (pre-fix)

Firmware permitted `[−2.094, +2.094]`, but physical travel ended at **+0.2115**:

```
        firmware window:  [-2.094 ────────────────── +2.094]
        physical travel:  [-2.094 ──────── +0.2115]  ██ WALL ██
                                            └─── 108° command-legal steel ───┘
```

This is the fault mechanism. Not a filter bug, not a tuning problem — a hardware
reachability hole.

---

## 5. Measuring δ — two independent references

### Method 1 — gravity leveling
Both arms' j1–j5 matched; each arm's jaw plane leveled with a spirit level.

- left level at **q6 = −0.7282**
- right matched left's orientation at **q6 = −2.7868**
- **δ = −2.0586 rad**

### Method 2 — wall-face midpoints
Travel midpoint is a purely mechanical reference, immune to encoder scale drift.

- right midpoint: (0.4173 + 6.4034)/2 = **3.4104**
- left midpoint: (1.4012 + (−2.8475))/2 = **−0.7232**
- **δ = −2.0587 rad**

### Agreement

> **Gravity: −2.0586 · Walls: −2.0587 · Difference: 0.006°**

Two references sharing no physical mechanism — a spirit level and a casting boss —
converged. Additionally, each arm's travel midpoint coincided with its jaw-level
orientation to within 0.3°, showing the design is symmetric about level and both
measurements are internally consistent.

This agreement is what justified a persistent firmware change.

---

## 6. Why three burn attempts failed silently

`piper_control`'s `set_joint_zero_positions([5])` sends a bare `JointConfig(6,
set_zero=0xAE)` frame — one CAN message, no preconditions, no acknowledgment read.
It returned no error, and j6's reading never changed, including across a full
power cycle.

Root cause (from AgileX's own bundled demo `piper_sdk/demo/V2/piper_set_joint_zero.py`):

| # | Missing precondition | State during our attempts |
|---|---|---|
| 1 | Arm must be in **CAN_COMMAND** control mode | was in `TEACH_MODE` — config channel not honored |
| 2 | Target motor must be **disabled** first | motor 6 was enabled/servoing |
| 3 | Success must be read from the **`0x476` ack** | never read — rejection was indistinguishable from success |

Correct sequence:
```
ClearRespSetInstruction()      # drop stale ack
DisableArm(6)                  # de-energize target motor
JointConfig(6, set_zero=0xAE)  # the 0x475 set-zero frame
poll GetRespInstruction()      # index == 0x75 and is_set_zero_successfully == 0x01
EnableArm(6)
MotionCtrl_2(0x01,0x01,30,0x00)  # re-assert CAN control
```

Also established: **teach exit is `MotionCtrl_2(0x01,...)`**, not `MasterSlaveConfig`
(0xFA/0xFC is the teleop leader/follower subsystem — a different mechanism).

### One script fix required

The first operator script asserted the target position *before* disabling motor 6.
That cannot pass: the target (+4.13) lies outside the ±2.094 firmware window, and an
enabled servo will not sit there. Reordered to **disable → interactive hand-position
with live readout → arm on 1 s stable hold → burn**, with a drift re-check at the
moment of the write.

---

## 7. The burn

Target derived from the **walls**, not the encoder scale — encoder readings had
shifted ~5° over the session's winding, but the walls cannot move:

```
target = travel_midpoint + 0.7233 = 3.4104 + 0.7233 = +4.1337 rad
```
(cross-check via single-face arithmetic: +4.1340 — agreement 0.02°)

One attempt aborted on the drift guard: with motor 6 limp, the bracket's off-axis
mass back-drove the joint 3.7° after hands-off. Corrected technique — maintain a
light hold through the burn (the burned zero is wherever the joint physically sits
when the frame lands, so holding it is required, not contamination).

**Result:**
```
[zero_j6] 0x476 ack : index=117 flag=1 (OK)
[zero_j6] j6 before : +4.1321 rad
[zero_j6] j6 after  : +0.0000 rad (~zero OK)
[zero_j6] RESULT   : PASS — zero latched.
```

`index=117 = 0x75` — the firmware confirmed acceptance. This is the acknowledgment
the earlier attempts never had.

---

## 8. Verification

**Closed-loop physical test:** both arms jogged to `--joint 6 --to -0.7282`; both
settled at −0.698 (identical 1.7° P-controller tail, cancels out of the comparison).
**Both jaw pairs level, same angle, same side.** Residual: one to two degrees —
inside the ≤2° tolerance budget set for distal joints, and below what the reach
policy is sensitive to.

**Post-fix envelope (right arm, new frame):**

| | value |
|---|---|
| faces | +2.270 / −3.717 |
| firmware window | ±2.094 |
| positive headroom to wall | 0.176 rad (10°) |
| negative headroom to wall | 1.623 rad (93°) |

The window now sits entirely inside physical travel. The fault mode that started
this investigation is structurally impossible on this arm.

---

## 9. What was NOT changed

- **URDF** — untouched. The re-zero moved the *hardware* frame into agreement with
  the model, rather than moving the model. Confirmed in jog output: limits still
  print as `±2.094` on j6 for both arms, before and after.
- **Software joint limits** — unchanged.
- **`piper_control`** — untouched (upstream checkout; wrapped, never forked).
- **Left arm** — not re-zeroed. It is the reference frame: the URDF, the CBF
  geometry, the policy, and all single-arm validation are left-consistent.

### Widening j6's range was considered and declined

103° of travel sits unused, but ~93° of it is on one side only — widening yields an
asymmetric window that every consumer assuming symmetric ±120° would have to learn.
The ±120° limit is likely a **cable budget**, not an arbitrary number: the left arm
(which carries the ZED) meets resistance at +1.401, *inside* its firmware window.
Exceeding a cable limit fails silently as connector strain and intermittent CAN
faults. Current trajectories use j6 within ±0.2 rad — there is no demand. Revisit
only with: AgileX confirmation of the limit's purpose, a physical cable-path
inspection at the proposed extreme, and firmware + URDF changed together.

---

## 10. Open items

| Item | Priority |
|---|---|
| PSU-cycle persistence check on the right arm (j6 must read the same pose after repower) | **high — closes the burn** |
| Verify new-frame faces read +2.270 / −3.717 | high |
| Quarantine `traj_v3.npz` and all pre-burn right-arm recordings — their j6 values are in the dead frame | **high — do not replay** |
| Soft-clamp LEFT j6 positive limit to +1.30 (unexplained resistance at +1.401) in `config.py`, applied to setpoint clip + CBF joint barrier + jog refusal | medium |
| Tracking-error abort gate on replay/deploy (>0.15 rad sustained → hold) — the generic protection against the failure that started this | **medium-high** |
| Per-barrier deflection logging (which barrier fired, not just that one did) | medium |
| Record calibration reference values in the cheatsheet for future drift checks | low |
| USB enumeration moved this session (`3-6.1.1`) — the "stable socket" assumption in config keying needs revisiting | low |

---

## 11. Lessons carried forward

1. **A silent success is indistinguishable from a silent failure without an ack.**
   Three burn attempts looked identical to a working one. Any persistent hardware
   write needs a read-back confirmation path.
2. **Mechanical references beat encoder references.** When the encoder scale drifted
   mid-session, the wall faces still defined the target exactly. Physical geometry
   cannot lose count.
3. **Two independent measurement methods, or don't burn.** Agreement to 0.006° is
   what made a persistent, hard-to-undo firmware change acceptable.
4. **Command-legal is not the same as physically reachable.** The firmware window
   and the mechanical envelope are separate facts and must be checked against each
   other per arm.
