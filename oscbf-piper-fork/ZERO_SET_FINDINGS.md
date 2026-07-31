# j6 firmware zero-set — why the write was silently dropped

**Date:** 2026-07-23  **Arm:** right Piper, fw 1.6.post5, `piper_sdk` 0.6.1 (oscbf env),
`piper_control` 1.5.0 (`/mnt/data/piper_control`, upstream/read-only).
**Investigation:** read-only. No enable/disable/motion/mode/zero-set command was
executed against the hardware. Every write lives in the operator-run
`oscbf/robot_ops/zero_j6.py`.

---

## TL;DR

**Hypothesis 1 is the root cause, compounded by a second missing precondition.**
Our re-zero was a *bare* `JointConfig(joint_num=6, set_zero=0xAE)` — a single
`0x475` CAN frame with **no surrounding procedure**. AgileX's own bundled demo
(`piper_sdk/demo/V2/piper_set_joint_zero.py`, the authoritative documented
sequence) shows the firmware only latches a zero when the frame is preceded by
**(a) CAN-command control mode** and **(b) the target motor disabled**, and it is
confirmed by **(c) reading the `0x476` ack**. Our call satisfied none of these:
the arm was in `TEACH_MODE`, j6 was enabled, and nobody read the ack — so a
silent rejection looked identical to success.

There is **no missing save-to-flash step** (Hypothesis 2 killed): the `0xAE`
set-zero writes the motor driver's non-volatile encoder-offset register directly,
which is exactly why the encoder is absolute and survives power cycles *once the
write is accepted*.

---

## What we actually sent vs. the documented procedure

Our call chain (`piper_control/piper_interface.py:399` `set_joint_zero_positions`):

```python
# the ENTIRE thing — one frame, no preconditions, no ack:
self.piper.JointConfig(joint_num=6, set_zero=0xAE,
                       acc_param_is_effective=0, max_joint_acc=0, clear_err=0)
```

AgileX's documented procedure — `piper_sdk/demo/V2/piper_set_joint_zero.py`
(dated 2025-08-14, i.e. the fw-1.6.x era), single-motor branch:

```python
piper.EnablePiper()                       # arm enabled
piper.ModeCtrl(0x01, 0x01, 30, 0x00)      # (1) CAN-COMMAND control mode, MOVE-J
piper.JointCtrl(0, 0, 0, 0, 0, 0)
...
piper.DisableArm(motor_num)               # (2) DISABLE the target motor first
#   <manually hold the joint at the intended zero position>
piper.JointConfig(motor_num, 0xAE)        # (3) THE set-zero frame (0x475)
piper.EnableArm(motor_num)                # (4) re-enable the motor
```

The v2.0 demo (`piper_set_joint_zero_cpv.py`, 2025-10-30) is identical for the
single-motor case and merely re-asserts CAN control afterwards
(`MotionCtrl_2(0x01,0x01,30,0x00)` + `JointCtrl(0,...)`) — that is **re-establishing
CAN mode after the per-motor disable/enable, not a "confirm-zero" companion frame**
(kills the relevant part of Hypothesis 4).

Three things the bare call omitted, in order of importance:

### (1) — ROOT CAUSE — the arm was in `TEACH_MODE`, not CAN-command mode
`ControlMode` (piper_control `piper_interface.py:185`): `STANDBY=0x00`,
`CAN_COMMAND=0x01`, `TEACH_MODE=0x02`. The rig reported
`control_mode=TEACH_MODE` throughout. In teach mode the joint drivers are owned
by the drag-teach controller; the `0x475` config/param channel is only honored in
CAN-command control. The demo's very first action is `ModeCtrl(0x01, ...)` to put
the arm in CAN command mode *before any* `JointConfig`. Our frame hit a teach-mode
arm and was dropped.

### (2) — the target motor was still enabled
The demo calls `DisableArm(motor_num)` immediately before `JointConfig(motor_num,
0xAE)` and re-enables after. The set-zero latches the encoder offset while the
joint is de-energized; on an enabled/servoing joint the firmware ignores it. Our
j6 was enabled (`arm enabled: True`).

### (3) — nobody read the `0x476` acknowledgement
`JointConfig` (`piper_interface_v2.py:3249`) sends one frame and **returns nothing
about acceptance** — our wrapper has no ack handling at all. The firmware *does*
reply on `0x476`, readable via `GetRespInstruction()`
(`piper_interface_v2.py:1615`):

- `.instruction_response.instruction_index` → `0x75` when replying to a `0x475`
  set (last byte of the command id).
- `.instruction_response.is_set_zero_successfully` → `0x01` success / `0x00`
  failed / `-1` uninitialized. **This is the received-side field name**
  (`piper_interface_v2.py:2389`). Note the transmit/deprecated helper calls the
  same thing `zero_config_success_flag` (`piper_interface_v2.py:3326`,
  `SetInstructionResponse`, deprecated since 0.5.0) — don't read that one.

Because we never read `0x476`, a silent rejection was indistinguishable from a
success — precisely the "no error raised, reading unchanged" symptom.

---

## Hypotheses — verdicts

| # | Hypothesis | Verdict | Evidence |
|---|-----------|---------|----------|
| 1 | Config writes rejected in `TEACH_MODE` | **CONFIRMED — root cause** | Demo mandates `ModeCtrl(0x01,..)` first; `ControlMode.TEACH_MODE=0x02` was active |
| 2 | Needs explicit save-to-flash / param-save | **KILLED** | No flash/save opcode for joint-zero exists in the SDK; `0xAE`→0x475 writes the driver's NV encoder-offset register directly (hence absolute & power-cycle-persistent once accepted). `ArmParamEnquiryAndConfig`(0x477)/`SetSDKJointLimitParam` are for angle-limit/end-load params, not the zero |
| 3 | Joint must be disabled / inside window | **PARTIAL — real precondition** | "disabled first" is confirmed & required (demo's `DisableArm`). "inside ±2.094 window" is not a documented gate, but j6 reading +4.13 (outside the window) is exactly the pose you *re-zero to recenter*, so hold-and-disable is the correct handling |
| 4 | Needs a companion / confirm frame | **KILLED (as stated)** | The only follow-up in the v2.0 demo re-asserts CAN mode after the per-motor enable/disable; the "confirm" is the `0x476` **read**, not an extra TX frame |

---

## Exiting `TEACH_MODE` from CAN (operator-run only — this is a mode change)

The documented CAN teach-exit is **`MotionCtrl_2(0x01, 0x01, 30, 0x00)`**
(`ctrl_mode=0x01=CAN_COMMAND`). piper_control's `enable_arm`/`reset_arm` send
exactly this (`piper_init.py:146`). One-liner (oscbf env, right arm — **verify the
port by telemetry first**, enumeration moves):

```bash
# OPERATOR-RUN, MODE-CHANGE. Arm may lurch as it leaves teach — clear the workspace.
python -c "from piper_control import piper_interface as pi; r=pi.PiperInterface(can_port='can1'); r.piper.MotionCtrl_2(0x01,0x01,30,0x00)"
```

Prefer the audited path, which loops disable→enable until `control_mode ==
CAN_COMMAND` (needed because, per piper_control's own comment at
`piper_init.py:140`, "coming out of teach mode the first round of resets don't
work"):

```bash
python -m oscbf.robot_ops enable --can-port can1   # right arm (verify port first)
```

**Not `MasterSlaveConfig`.** `0xFA`/`0xFC` on `0x470` is the master/slave *linkage*
(teleop leader/follower) subsystem — a different thing from `ctrl_mode=0x02`
drag-teach. `0xFC` ("motion output arm") does **not** exit teach mode.

**fw-1.6 quirk:** the physical mode button's *short* press was observed NOT to
exit teach on this arm (long press untested); see
`memory/piper-hw-enable-firmware-16.md`. If the CAN teach-exit also refuses,
the confirmed manual fallback is the physical mode button, then re-run `enable`.

---

## How to VERIFY a zero-set succeeded — *before* power-cycling

1. `piper.ClearRespSetInstruction()` **before** the write, so a stale ack can't be
   misread (resets index & flag to `-1`, `piper_interface_v2.py:3703`).
2. Send the set-zero.
3. Poll `GetRespInstruction()` for ~1 s: success ==
   `instruction_response.instruction_index == 0x75` **and**
   `instruction_response.is_set_zero_successfully == 0x01`.
4. Re-read `get_joint_positions()[5]` → the just-zeroed pose should now read ≈ 0.

This is what `oscbf/robot_ops/zero_j6.py` implements. No more power-cycle-and-pray.

---

## The corrected procedure (what `zero_j6.py` runs)

1. Connect (read-only) + telemetry warm-up (5 stable, non-all-zero reads — guards
   the known all-zeros-right-after-connect bug).
2. Require `control_mode == CAN_COMMAND`. If not, abort with the exact recovery
   command above. `zero_j6.py` does **not** change mode itself — that stays in the
   audited `robot_ops enable` / `safety.py` path.
3. Assert `|q[5] − target| ≤ tol` (default 0.010) — operator physically holds j6
   at the reference pose; `--target` is the *expected pre-zero reading* guard, not
   a hardcoded pose.
4. Typed-`yes` gate (warns: j6 de-energizes and will drop — hold it).
5. `ClearRespSetInstruction()` → `DisableArm(6)` → `JointConfig(6, set_zero=0xAE)`
   → poll `0x476` ack → `EnableArm(6)` → `MotionCtrl_2(0x01,0x01,30,0x00)` to
   re-assert CAN control. **We deliberately do NOT send the demo's
   `JointCtrl(0,…)`** — that commands *all six* joints to 0 and would move the arm.
6. Re-read j6; report PASS/FAIL with the post-zero reading (PASS = ack flag `0x01`
   **and** `|q[5]| < 0.05`).

`--dry-run` runs steps 1–3 and prints the planned writes without sending any.

---

## Sources
- AgileX bundled demo `piper_sdk/demo/V2/piper_set_joint_zero.py` (v1.0, 2025-08-14)
  and `piper_set_joint_zero_cpv.py` (v2.0, 2025-10-30) — the authoritative procedure.
- `piper_sdk/interface/piper_interface_v2.py` — `JointConfig` (3249), `GetRespInstruction`
  / `0x476` (1615), received ack field `is_set_zero_successfully` (2389),
  `ClearRespSetInstruction` (3703), `GetArmStatus` ctrl_mode enum (896), `MasterSlaveConfig`
  (2944), `DisableArm`/`EnableArm` (3001/3035).
- `piper_control/src/piper_control/piper_interface.py` — `set_joint_zero_positions` (399),
  `ControlMode` enum (185); `piper_init.py` — teach-exit via `MotionCtrl_2(0x01,..)` (146),
  "coming out of teach mode" caveat (140).
- [AgileX piper_sdk (GitHub)](https://github.com/agilexrobotics/piper_sdk/blob/master/README.MD),
  [issue #35 — inconsistent joint states at startup](https://github.com/agilexrobotics/piper_sdk/issues/35).
- `memory/piper-hw-enable-firmware-16.md` — fw-1.6 physical mode-button quirk.
</content>
