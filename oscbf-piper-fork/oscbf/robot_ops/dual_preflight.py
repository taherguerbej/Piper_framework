"""READ-ONLY module: dual-arm connectivity + topology discovery.

Phase A of dual-arm bring-up. Answers two questions, passively:
  1. What USB-CAN interfaces are physically present right now
     (`piper_connect.find_ports()` — a read-only `ip`/`ethtool` query, see
     module docstring below for the source-level proof)?
  2. For each one found, is there a Piper arm alive on it, and what does it
     report (joint positions, motor errors, enable/control-mode state)?

This module NEVER enables, resets, or moves anything. It reuses
`preflight.run_preflight()` verbatim (already READ-ONLY, already the
single-arm pattern) once per discovered interface — it does not talk to
`piper_interface.PiperInterface` directly, so there is exactly one place
in the whole package that opens an SDK connection at all.

Byte-for-byte guarantee (verify yourself, don't take the docstring's word
for it): grep this file for the SDK's motion/mode-switch/gripper/power
tokens (the same list `safety.py`'s own module docstring names as the
things that must never appear outside it) — none should be present here.
This file imports only `piper_connect.find_ports` (read-only — see
piper_connect.py: it shells out to `ip -br link show type can` and
`ethtool -i <iface>`, both pure queries, no CAN frames sent) and
`preflight.run_preflight` (already audited READ-ONLY at the top of
preflight.py).

CLI:
    python -m oscbf.robot_ops.dual_preflight
    python -m oscbf.robot_ops.dual_preflight --n-reads 20
"""

from __future__ import annotations

import argparse
import sys

from oscbf.robot_ops.preflight import run_preflight
from oscbf.robot_ops.telemetry import DEFAULT_TIMEOUT


def find_can_interfaces() -> list[tuple[str, str]]:
    """Enumerate USB-CAN adapters. READ-ONLY: see piper_connect.find_ports()
    source — `ip -br link show type can` + `ethtool -i`, no side effects on
    the CAN bus or any arm."""
    from piper_control import piper_connect

    return piper_connect.find_ports()


def dual_preflight(
    n_reads: int = 10,
    telemetry_timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, "object"]:
    """Run the existing single-arm READ-ONLY preflight against every
    discovered CAN interface. Returns {iface: PreflightReport}.

    Does not assume which interface is which arm — that mapping is a human
    decision (usb_addr is the physically-stable key; see
    README_OPERATIONS.md's "Dual-arm" section) made by reading the printed
    output, not something this function guesses at.
    """
    ports = find_can_interfaces()
    reports: dict[str, object] = {}
    for iface, usb_addr in ports:
        print(f"\n--- {iface}  (usb_addr={usb_addr}) ---")
        report = run_preflight(
            can_port=iface,
            n_reads=n_reads,
            telemetry_timeout=telemetry_timeout,
        )
        print(report.summary())
        reports[iface] = report
    return reports


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n-reads", type=int, default=10,
                     help="passive joint reads per arm for timing (default 10)")
    ap.add_argument(
        "--telemetry-timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=("seconds to wait for complete, stable joint telemetry per arm "
              f"(default {DEFAULT_TIMEOUT:g})"),
    )
    args = ap.parse_args(argv)

    print("=" * 64)
    print("dual_preflight: READ-ONLY. No enable, no reset, no motion calls.")
    print("=" * 64)

    ports = find_can_interfaces()
    print(f"\n[dual_preflight] find_ports() -> {ports or 'NONE FOUND'}")
    if not ports:
        print("[dual_preflight] no USB-CAN adapters detected. Check both are "
              "plugged in: `ip -br link show type can`.")
        return 1
    if len(ports) < 2:
        print(f"[dual_preflight] only {len(ports)} interface(s) found — "
              "expected 2 for a dual-arm rig. Continuing with what's here.")

    if args.telemetry_timeout <= 0:
        ap.error("--telemetry-timeout must be positive")
    reports = dual_preflight(
        n_reads=args.n_reads,
        telemetry_timeout=args.telemetry_timeout,
    )

    print("\n" + "=" * 64)
    print("SUMMARY — copy this whole block back for the topology decision")
    print("=" * 64)
    for iface, usb_addr in ports:
        r = reports.get(iface)
        ok = getattr(r, "ok", False)
        q = getattr(r, "q", None)
        print(f"  {iface} (usb_addr={usb_addr}): "
              f"{'OK' if ok else 'FAILED'}  q={q}")

    all_ok = all(getattr(r, "ok", False) for r in reports.values())
    return 0 if all_ok and reports else 1


if __name__ == "__main__":
    sys.exit(main())
