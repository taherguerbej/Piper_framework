"""H1.2 — passive Piper joint reader. READ ONLY, never sends a motion command.

Run on the Jetson with the system python3.10 (piper_sdk + rclpy are installed
there, not the repo .venv):
    python3 scripts/hw/piper_reader.py --arm left --can can0
    python3 scripts/hw/piper_reader.py --arm left --can can0 --fk

SDK unit convention (piper_sdk 0.6.1, verified against the installed source
at piper_sdk/interface/piper_interface_v2.py):
    GetArmJointMsgs().joint_state.joint_1..6 are ints in 0.001-DEGREE units
    (see the method's docstring there: "Retrieves the joint status message
    of the robotic arm.(in 0.001 degrees)"). So:
        rad = raw * 0.001 * pi / 180
    This matches the SDK's own internal conversion (piper_interface_v2.py,
    ~line 2354: `joint_1 / (1000 * self.__piper_fk.RADIAN)`, where RADIAN is
    a degrees-per-radian constant) — same factor, written the other way.

READ-ONLY guarantee: this script only ever calls ConnectPort() (which, with
its default piper_init=True, sends nothing but read-only "Search*" query
commands — see PiperInterface.PiperInit() in the SDK source) and the
Get*Msgs() getters. `_make_read_only()` below additionally monkey-patches
every motion/enable/gripper method onto a hard failure at runtime, so a
future edit to this file can't silently start sending motion commands.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from piper_sdk import C_PiperInterface_V2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from isaac_so_arm101.perception import fk  # noqa: E402  (only imported for --fk)

RAW_TO_RAD = 0.001 * math.pi / 180.0

# Every method that could move the arm, change control mode, or actuate the
# gripper. piper_reader must never call any of these.
_FORBIDDEN_METHODS = (
    "EnableArm",
    "DisableArm",
    "MotionCtrl_1",
    "MotionCtrl_2",
    "ModeCtrl",
    "JointCtrl",
    "EndPoseCtrl",
    "GripperCtrl",
)


def _make_read_only(piper: C_PiperInterface_V2) -> C_PiperInterface_V2:
    """Monkey-patch motion/enable/gripper methods to raise if ever called."""

    def _blocked(name):
        def _raise(*_args, **_kwargs):
            raise RuntimeError(f"piper_reader.py is READ ONLY: {name}() is forbidden")

        return _raise

    for name in _FORBIDDEN_METHODS:
        setattr(piper, name, _blocked(name))
    return piper


def read_joints_rad(piper: C_PiperInterface_V2) -> np.ndarray:
    """Current 6 joint angles (rad), converted from the SDK's 0.001-degree feedback."""
    msg = piper.GetArmJointMsgs()
    js = msg.joint_state
    raw = [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]
    return np.array([r * RAW_TO_RAD for r in raw], dtype=np.float64)


def read_joints_raw(piper: C_PiperInterface_V2) -> list[int]:
    """Current 6 joint angles as the SDK's raw int (0.001-degree units)."""
    js = piper.GetArmJointMsgs().joint_state
    return [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right"], default="left",
                     help="which physical arm this CAN bus is wired to (label only; "
                          "picks the default --can channel)")
    ap.add_argument("--can", default=None,
                     help="CAN interface name (default: can0 for --arm left, can1 for --arm right — "
                          "no dual-arm CAN wiring convention exists yet in this repo, override explicitly "
                          "if that assumption is wrong for your rig)")
    ap.add_argument("--hz", type=float, default=10.0, help="print rate")
    ap.add_argument("--fk", action="store_true",
                     help="also print T_base_link6 position (left arm only — perception.fk only "
                          "implements the left_base_link->left_link6 chain)")
    args = ap.parse_args()

    can_name = args.can or ("can0" if args.arm == "left" else "can1")

    if args.fk and args.arm == "right":
        print("[piper_reader] --fk is only supported for --arm left (perception.fk has no "
              "right-arm chain yet) — disabling --fk for this run.")
        args.fk = False

    piper = C_PiperInterface_V2(can_name=can_name)
    piper.ConnectPort()  # piper_init=True default: only sends read-only Search* queries, see module docstring
    _make_read_only(piper)
    print(f"[piper_reader] connected on {can_name} (arm={args.arm}), READ ONLY. Ctrl-C to stop.")

    period = 1.0 / args.hz
    try:
        while True:
            t0 = time.monotonic()
            raw = read_joints_raw(piper)
            rad = [r * RAW_TO_RAD for r in raw]
            rad_str = " ".join(f"{v:+.4f}" for v in rad)
            print(f"raw(0.001deg)={raw} rad=[{rad_str}]")
            if args.fk:
                T = fk.left_base_to_link6(np.array(rad))
                pos = T[:3, 3]
                print(f"    T_base_link6 pos = ({pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}) m")
            dt = time.monotonic() - t0
            time.sleep(max(0.0, period - dt))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
