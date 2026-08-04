"""Operator-run j6 firmware re-zero for a single Piper arm.

Re-zeros joint 6 (wrist roll, 0-indexed joint 5 / motor 6) in firmware, using the
procedure documented in AgileX's own demo `piper_sdk/demo/V2/piper_set_joint_zero.py`
and analysed in `ZERO_SET_FINDINGS.md` (fork root). Our earlier bare
`set_joint_zero_positions([5])` was silently dropped because the arm was in
TEACH_MODE, the motor was still enabled, and nobody read the 0x476 ack. This script
fixes all three.

WHY THIS IS ITS OWN SCRIPT (not robot_ops.safety): the zero-set requires
per-motor DisableArm/EnableArm on motor 6 — a deliberate, gated exception to the
"enable only in safety.py" invariant, intrinsic to the documented zero procedure.
It does NOT change the arm's control mode; getting to CAN_COMMAND stays in the
audited `robot_ops enable` path.

Usage (oscbf conda env):
    # read-only rehearsal — safe, sends nothing:
    python -m oscbf.robot_ops.zero_j6 --can-port can1 --target 4.13 --dry-run

    # the real thing — the operator runs this, types 'yes', and holds j6:
    python -m oscbf.robot_ops.zero_j6 --can-port can1 --target 4.13

`--target` is the EXPECTED CURRENT j6 reading (radians) at the physical pose you
want to become the new zero — a guard, not a hardcoded pose. Hold j6 there; the
script refuses unless the live reading is within --tol of it.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .preflight import run_preflight
from .telemetry import sample_joint_positions

# Joint 6 == 0-indexed joint 5 == SDK motor_num 6.
J6_INDEX = 5
J6_MOTOR_NUM = 6

# 0x476 ack: instruction_index echoed for a 0x475 JointConfig set, and the success
# flag value (see piper_interface_v2.py:2389 / GetRespInstruction docstring).
ACK_INDEX_JOINT_CONFIG = 0x75
ACK_ZERO_OK = 0x01

CAN_COMMAND_MODE = 0x01  # ControlMode.CAN_COMMAND


def _warmup_reads(robot, n: int = 5, settle: float = 0.02):
    """Return (q_last, per_read_j6) after n primed reads.

    Guards the known 'all-zeros right after connect' bug: the CAN reader can hand
    back a zero vector for the first few frames while it warms up.

    This was the reference implementation for `robot_ops.telemetry`; it now
    delegates to that module's primitive. Behaviour is unchanged — the sampling
    is identical and this script keeps its own bespoke abort messages below
    (rather than telemetry's TelemetryTimeout), because an operator standing at
    the arm mid-zero-procedure needs the specific recovery text.
    """
    reads = sample_joint_positions(robot, n=max(n, 5), settle=settle)
    return reads[-1], reads[:, J6_INDEX]


def _read_ack(robot):
    """Return (index, flag) from the latest 0x476 response, or (None, None)."""
    try:
        resp = robot.piper.GetRespInstruction().instruction_response
        return resp.instruction_index, resp.is_set_zero_successfully
    except Exception as e:  # pragma: no cover - hardware dependent
        print(f"[zero_j6] WARNING: could not read 0x476 ack: {e}")
        return None, None


def run(can_port: str, target: float, tol: float, dry_run: bool) -> int:
    tag = "[zero_j6][dry-run]" if dry_run else "[zero_j6]"

    # --- 1. read-only preflight (never enables, never moves) ---------------
    report = run_preflight(can_port)
    print(report.summary())
    if not report.ok:
        print(f"{tag} preflight FAILED — fix the problems above before zeroing.")
        return 1

    from piper_control import piper_interface  # lazy: bus already proven usable

    robot = piper_interface.PiperInterface(can_port=can_port)

    # --- 2. telemetry warm-up: 5 stable, non-all-zero reads ---------------
    q_last, j6_reads = _warmup_reads(robot)
    if np.allclose(q_last, 0.0):
        print(f"{tag} ABORT: joint read is all-zeros — telemetry not warmed up "
              f"(the known post-connect bug). Re-run.")
        return 1
    j6_std = float(np.std(j6_reads))
    if j6_std > 0.005:
        print(f"{tag} ABORT: j6 reading unstable across warm-up "
              f"(std={j6_std:.4f} rad > 0.005). Hold the joint still and re-run.")
        return 1
    q6 = float(q_last[J6_INDEX])
    print(f"{tag} q = {np.round(q_last, 4).tolist()}")
    print(f"{tag} j6 = {q6:+.4f} rad (warm-up std {j6_std:.4f})")

    # --- 3. control mode must be CAN_COMMAND ------------------------------
    try:
        mode = robot.control_mode
    except Exception as e:
        print(f"{tag} ABORT: could not read control_mode: {e}")
        return 1
    if int(mode.value) != CAN_COMMAND_MODE:
        print(f"{tag} ABORT: control_mode is {mode.name}, not CAN_COMMAND. "
              f"Config writes (0x475) are dropped outside CAN-command mode — "
              f"this is exactly why the earlier zero-set was ignored.")
        print(f"{tag} RECOVERY (operator-run, MODE CHANGE — clear the workspace, "
              f"the arm may lurch leaving teach):")
        print(f"{tag}     python -m oscbf.robot_ops enable --can-port {can_port}")
        print(f"{tag}   If the arm won't leave TEACH_MODE, press the physical mode "
              f"button on the base (fw-1.6 quirk: short press may not work; see "
              f"memory/piper-hw-enable-firmware-16.md), then retry enable.")
        return 1
    print(f"{tag} control_mode = CAN_COMMAND  OK")

    # --- 4. sanity note on the target --------------------------------------
    # The target pose may be OUTSIDE the firmware window (that is often the whole
    # point of a re-zero). An enabled servo cannot sit there, so positioning
    # happens AFTER DisableArm(6) makes j6 limp — never assert the target while
    # the motor is enabled.
    print(f"{tag} target = {target:+.4f} rad (positioning happens after motor-6 "
          f"disable; current j6 = {q6:+.4f})")

    # --- 5. gate -----------------------------------------------------------
    if dry_run:
        print(f"\n{tag} DRY-RUN complete. Would now (in order):")
        print(f"{tag}   ClearRespSetInstruction()")
        print(f"{tag}   DisableArm({J6_MOTOR_NUM})   <-- j6 de-energizes and WILL DROP")
        print(f"{tag}   [interactive] operator turns j6 to {target:+.4f} "
              f"(live readout, must hold within tol {tol:.3f} for 1 s)")
        print(f"{tag}   JointConfig({J6_MOTOR_NUM}, set_zero=0xAE)")
        print(f"{tag}   poll GetRespInstruction() for index=0x75, flag=0x01")
        print(f"{tag}   EnableArm({J6_MOTOR_NUM}); MotionCtrl_2(0x01,0x01,30,0x00)")
        print(f"{tag}   re-read j6 -> expect ~0.0")
        print(f"{tag} No command was sent. Drop --dry-run to execute.")
        return 0

    print(f"\n[zero_j6] ABOUT TO RE-ZERO j6 ON {can_port}.")
    print("[zero_j6] Motor 6 will DISABLE (wrist roll goes limp) — HOLD THE GRIPPER.")
    print(f"[zero_j6] You will then hand-turn j6 to {target:+.4f} rad with a live "
          f"readout; that pose becomes the new firmware zero.")
    if input("[zero_j6] Type 'yes' to proceed: ").strip() != "yes":
        print("[zero_j6] aborted by operator.")
        return 1

    # --- 6a. disable motor 6, then position by hand ------------------------
    robot.piper.DisableArm(J6_MOTOR_NUM)           # 0x471 disable, motor 6
    time.sleep(0.2)
    print(f"[zero_j6] motor 6 disabled — j6 is limp. Turn it to {target:+.4f} rad.")
    print(f"[zero_j6] Burn arms when |diff| <= {tol:.3f} held stable for 1 s. "
          f"Ctrl-C aborts (then re-enable via robot_ops enable).")
    stable_since = None
    try:
        while True:
            q6_live = float(robot.get_joint_positions()[J6_INDEX])
            diff = q6_live - target
            in_tol = abs(diff) <= tol
            if in_tol and stable_since is None:
                stable_since = time.time()
            elif not in_tol:
                stable_since = None
            armed = stable_since is not None and (time.time() - stable_since) >= 1.0
            print(f"\r[zero_j6] j6 = {q6_live:+.4f}  diff = {diff:+.4f} rad  "
                  f"{'[ARMED - hands off, press Enter]' if armed else '          '} ",
                  end="", flush=True)
            if armed:
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[zero_j6] aborted during positioning. Motor 6 is still DISABLED — "
              "re-enable with: python -m oscbf.robot_ops enable --can-port "
              f"{can_port}")
        return 1
    input("\n[zero_j6] Hands off. Enter to BURN (Ctrl-C aborts)... ")
    q6_final = float(robot.get_joint_positions()[J6_INDEX])
    if abs(q6_final - target) > tol:
        print(f"[zero_j6] ABORT: j6 moved after arming ({q6_final:+.4f}). Re-run.")
        return 1
    q6 = q6_final  # the true pre-zero reading for the report

    # --- 6b. the write sequence --------------------------------------------
    robot.piper.ClearRespSetInstruction()          # drop any stale ack
    time.sleep(0.05)
    robot.piper.JointConfig(J6_MOTOR_NUM, 0xAE)    # 0x475 set-zero
    print("[zero_j6] set-zero frame sent; polling 0x476 ack...")

    idx = flag = None
    deadline = time.time() + 1.5
    while time.time() < deadline:
        idx, flag = _read_ack(robot)
        if idx == ACK_INDEX_JOINT_CONFIG and flag == ACK_ZERO_OK:
            break
        time.sleep(0.05)

    # re-assert CAN control after the per-motor enable/disable (demo pattern).
    robot.piper.EnableArm(J6_MOTOR_NUM)
    time.sleep(0.1)
    robot.piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
    time.sleep(0.1)

    # --- 7. verify ---------------------------------------------------------
    q_after, _ = _warmup_reads(robot)
    q6_after = float(q_after[J6_INDEX])
    ack_ok = (idx == ACK_INDEX_JOINT_CONFIG and flag == ACK_ZERO_OK)
    read_ok = abs(q6_after) < 0.05

    print("\n" + "=" * 56)
    print(f"[zero_j6] 0x476 ack : index={idx} flag={flag} "
          f"({'OK' if ack_ok else 'NOT CONFIRMED'})")
    print(f"[zero_j6] j6 before : {q6:+.4f} rad")
    print(f"[zero_j6] j6 after  : {q6_after:+.4f} rad "
          f"({'~zero OK' if read_ok else 'NOT near zero'})")
    if ack_ok and read_ok:
        print("[zero_j6] RESULT   : PASS — zero latched. "
              "Power-cycle and re-read to confirm persistence.")
        print("=" * 56)
        return 0
    print("[zero_j6] RESULT   : FAIL — zero not confirmed. Do NOT trust it. "
          "Check control_mode==CAN_COMMAND and that j6 was held still, then retry.")
    print("=" * 56)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Operator-run j6 firmware re-zero (see ZERO_SET_FINDINGS.md).")
    ap.add_argument("--can-port", required=True,
                    help="CAN interface of the arm to zero (verify by telemetry — "
                         "enumeration moves between boots).")
    ap.add_argument("--target", type=float, required=True,
                    help="Expected CURRENT j6 reading (rad) at the pose to zero. "
                         "Guard, not a hardcoded pose.")
    ap.add_argument("--tol", type=float, default=0.010,
                    help="Max |j6 - target| allowed before zeroing (rad).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Do everything except send any command (read-only).")
    args = ap.parse_args(argv)
    return run(args.can_port, args.target, args.tol, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
