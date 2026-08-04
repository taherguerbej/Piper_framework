"""Stable left/right CAN interface resolution for the dual-Piper rig.

THE PROBLEM: `can0`/`can1` are handed out by USB enumeration order, so which
arm lands on which interface changes across reboots and replugs. It was seen
swapped on 2026-07-21 and again on 2026-07-23. Getting it backwards means every
command goes to the wrong arm - the failure mode that burned two sessions.

THE KEY: each candleLight adapter (bytewerk 1d50:606f, gs_usb) carries a unique
USB serial number that follows the adapter into any port, any host, any boot.
That, not the interface name and not the USB socket path, is the stable
identity. (The older usb_addr approach in mirror_dual_in_sim.py was already
fragile: the sysfs bus prefix is `1-` on some boots and `3-` on others.)

    from oscbf.dual_arm.can_ports import resolve_can_ports
    can_left, can_right = resolve_can_ports(args.can_left, args.can_right)

Explicit arguments always win, so `--can-left/--can-right` remain an override.
Otherwise resolution is by serial, and if that fails this RAISES rather than
guessing - a wrong L/R assignment moves real arms.

A machine whose adapters aren't registered below (a fresh Jetson, a replaced
adapter) can either add its serials to ARM_SERIALS or set the environment
variables PIPER_CAN_LEFT / PIPER_CAN_RIGHT.

NOTE: this resolves the ADAPTER, not the arm. The invariant it preserves is
"this adapter is cabled to the left arm" - label the adapters physically and
don't move the CAN cables between them. See also the udev rule in
`tools/70-piper-can.rules`, which pins the interface NAMES to can_left/can_right
system-wide; this resolver returns whatever the interfaces are actually called,
so the two layers agree either way.
"""

from __future__ import annotations

import os
from pathlib import Path

# Adapter USB serials -> which arm they are cabled to (rig-specific).
# Read them off a connected adapter with:
#     cat /sys/class/net/<iface>/device/../serial
ARM_SERIALS = {
    "003E00365746570F20383839": "left",    # camera arm, +y side
    "001D00375746571620383839": "right",   # reach arm, -y side
}

SYS_NET = Path("/sys/class/net")

# Shared --can-left/--can-right help text, so every script says the same thing.
CAN_HELP_LEFT = ("camera/left arm CAN interface. Default: resolved from the "
                 "adapter's USB serial (canN order is not stable). Pass this "
                 "AND --can-right to override.")
CAN_HELP_RIGHT = "reach/right arm CAN interface. See --can-left."

# Pairs this process already resolved from serials. Lets a second resolution of
# the SAME values (the args -> env pass-through) report itself honestly instead
# of claiming an operator override. See resolve_can_ports.
_RESOLVED: dict[tuple[str, str], bool] = {}


def can_interface_serials() -> dict[str, str]:
    """{interface_name: usb_serial} for every CAN interface that exposes one."""
    found: dict[str, str] = {}
    if not SYS_NET.is_dir():
        return found
    for iface in sorted(SYS_NET.iterdir()):
        # gs_usb CAN devices only; skip lo/ethernet/wifi
        if not (iface.name.startswith("can") or iface.name.startswith("slcan")):
            continue
        try:
            serial = (iface / "device" / ".." / "serial").read_text().strip()
        except OSError:
            continue  # non-USB CAN (built-in controller) has no serial
        if serial:
            found[iface.name] = serial
    return found


def resolve_can_ports(explicit_left: str | None = None,
                      explicit_right: str | None = None,
                      verbose: bool = True) -> tuple[str, str]:
    """Return (can_left, can_right) as actual interface names.

    Precedence: explicit arguments > PIPER_CAN_LEFT/PIPER_CAN_RIGHT env vars >
    resolution by adapter serial. Raises RuntimeError if none of those settle
    it - deliberately, because guessing sends commands to the wrong arm.
    """
    if explicit_left and explicit_right:
        if verbose:
            # A2 fix: resolution runs twice on the real path — apply_to_args()
            # resolves and writes the names onto `args`, then DualPiperRealEnv
            # re-resolves those same names and sees them as "explicit". Saying
            # "explicit override" there asserted operator intent that never
            # happened, on the one log line whose job is confirming arm
            # assignment before motion. Only a genuine operator flag says
            # "override" now; the pass-through says what it is.
            if _RESOLVED.get((explicit_left, explicit_right)):
                print(f"[can_ports] using resolved ports: LEFT={explicit_left}, "
                      f"RIGHT={explicit_right}")
            else:
                print(f"[can_ports] explicit override (operator-supplied): "
                      f"LEFT={explicit_left}, RIGHT={explicit_right}")
        return explicit_left, explicit_right
    if explicit_left or explicit_right:
        raise RuntimeError(
            "[can_ports] pass BOTH --can-left and --can-right, or neither "
            f"(got left={explicit_left!r}, right={explicit_right!r}). Setting "
            "one and auto-resolving the other risks aliasing both arms onto "
            "the same interface.")

    env_l, env_r = os.environ.get("PIPER_CAN_LEFT"), os.environ.get("PIPER_CAN_RIGHT")
    if env_l and env_r:
        if verbose:
            print(f"[can_ports] from environment: LEFT={env_l}, RIGHT={env_r}")
        return env_l, env_r

    serials = can_interface_serials()
    by_arm: dict[str, list[str]] = {"left": [], "right": []}
    for iface, serial in serials.items():
        arm = ARM_SERIALS.get(serial)
        if arm:
            by_arm[arm].append(iface)

    if len(by_arm["left"]) == 1 and len(by_arm["right"]) == 1:
        left, right = by_arm["left"][0], by_arm["right"][0]
        _RESOLVED[(left, right)] = True   # so a later pass-through says so
        if verbose:
            print(f"[can_ports] resolved by adapter serial: LEFT={left}, "
                  f"RIGHT={right}")
        return left, right

    raise RuntimeError(
        "[can_ports] could not resolve the arms by adapter serial.\n"
        f"  CAN interfaces seen: {serials or '(none)'}\n"
        f"  registered serials:  {ARM_SERIALS}\n"
        f"  matched left={by_arm['left']}, right={by_arm['right']}\n"
        "Fix by one of:\n"
        "  - both arms powered and plugged in, then retry;\n"
        "  - add this machine's adapter serials to ARM_SERIALS in "
        "oscbf/dual_arm/can_ports.py\n"
        "    (cat /sys/class/net/<iface>/device/../serial);\n"
        "  - export PIPER_CAN_LEFT=... PIPER_CAN_RIGHT=...;\n"
        "  - pass --can-left/--can-right explicitly.\n"
        "NOT guessing: a swapped L/R assignment drives the wrong arm.")


def apply_to_args(args, verbose: bool = True):
    """Fill in args.can_left/args.can_right after parse_args().

    Every dual script declares those two flags with default=None and calls this
    once, so explicit flags override and the serial resolution is the default.
    """
    args.can_left, args.can_right = resolve_can_ports(
        getattr(args, "can_left", None), getattr(args, "can_right", None),
        verbose=verbose)
    return args


def describe() -> str:
    """Human-readable current mapping, for preflight/status output."""
    lines = []
    for iface, serial in sorted(can_interface_serials().items()):
        arm = ARM_SERIALS.get(serial, "UNREGISTERED")
        lines.append(f"  {iface:10s} serial={serial}  -> {arm}")
    return "\n".join(lines) or "  (no USB CAN interfaces found)"


if __name__ == "__main__":
    print("[can_ports] CAN adapters on this machine:")
    print(describe())
    try:
        left, right = resolve_can_ports()
        print(f"[can_ports] LEFT={left}  RIGHT={right}")
    except RuntimeError as exc:
        raise SystemExit(str(exc))
