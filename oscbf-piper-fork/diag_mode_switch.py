"""Diagnose why ctrl_mode won't leave STANDBY on firmware 1.6.x.

SAFE: never calls EnableArm - motors stay unpowered, no motion is possible.
Run:  python diag_mode_switch.py
"""

import time

from piper_control import piper_interface as pi

NAMES = {0: "STANDBY", 1: "CAN_COMMAND", 2: "TEACH", 3: "ETH", 4: "WIFI",
         5: "REMOTE", 6: "LINKAGE_TEACH", 7: "OFFLINE_TRAJ"}


def ctrl_mode(p) -> int:
    return p.GetArmStatus().arm_status.ctrl_mode


def main():
    r = pi.PiperInterface("can0")
    p = r.piper
    time.sleep(0.3)

    import piper_sdk
    print(f"piper_sdk on disk: {getattr(piper_sdk, '__version__', '?')}  "
          f"SDK reports: {p.GetCurrentSDKVersion()}")
    print(f"firmware: {r.get_piper_firmware_version()}")
    print(f"baseline ctrl_mode = {NAMES.get(ctrl_mode(p))}")
    print(f"motors enabled     = {r.is_arm_enabled()}  (must stay False)")

    # ---- Stage A: single 0x151, then watch for 2 s (the piper_control way)
    p.MotionCtrl_2(0x01, 0x01, 100, 0x00)
    seen = set()
    for _ in range(200):
        seen.add(ctrl_mode(p))
        time.sleep(0.01)
    print(f"A) single MotionCtrl_2, watch 2 s : modes seen = "
          f"{sorted(NAMES.get(m, m) for m in seen)}")

    # ---- Stage B: stream 0x151 at 100 Hz for 3 s (the AgileX demo way)
    seen = set()
    for _ in range(300):
        p.MotionCtrl_2(0x01, 0x01, 100, 0x00)
        seen.add(ctrl_mode(p))
        time.sleep(0.01)
    print(f"B) streamed MotionCtrl_2 3 s      : modes seen = "
          f"{sorted(NAMES.get(m, m) for m in seen)}")

    # ---- Stage C: stream 0x151 + JointCtrl(current measured position).
    # Motors are DISABLED -> zero torque regardless; commanded == measured, so
    # even later this stores a safe setpoint (no snap-back).
    js = p.GetArmJointMsgs().joint_state
    cur = [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5,
           js.joint_6]
    print(f"   streaming JointCtrl at current measured (mdeg): {cur}")
    seen = set()
    for _ in range(300):
        p.MotionCtrl_2(0x01, 0x01, 100, 0x00)
        p.JointCtrl(*cur)
        seen.add(ctrl_mode(p))
        time.sleep(0.01)
    print(f"C) streamed 0x151 + JointCtrl 3 s : modes seen = "
          f"{sorted(NAMES.get(m, m) for m in seen)}")

    final = ctrl_mode(p)
    print(f"final ctrl_mode = {NAMES.get(final)}   "
          f"motors enabled = {r.is_arm_enabled()}")
    if final == 1 or 1 in seen:
        print("\n==> CAN_COMMAND was reached. Diagnosis: this firmware needs "
              "the STREAMED mode-switch;\n    piper_control's single-shot "
              "reset_arm() can't see it. Fixable in robot_ops (wrapper).")
    else:
        print("\n==> ctrl_mode never left STANDBY even when streamed. "
              "Firmware is refusing the switch;\n    next: candump the bus / "
              "AgileX support / firmware notes for V1.6-5.")


if __name__ == "__main__":
    main()
