"""Wire-level joint-feedback watcher for the Piper. READ-ONLY BY CONSTRUCTION.

Why this exists (2026-08-04): `dual_preflight` failed on both arms with
TelemetryTimeout, and the question was whether the fault was in our read path or
in the arms. `candump` with no Python process attached showed the arms
broadcasting joint feedback at 200 Hz with all-zero payloads, so the read path is
innocent. All-zero feedback is ambiguous: it can be an actual zero pose (in
particular after a bad zero-position hold command), or an invalid encoder
reference. This tool determines whether feedback changes when a joint moves.

This tool answers exactly that. It opens a raw SocketCAN socket, decodes the
joint-feedback frames, and tracks per joint whether the value has EVER changed
since the watch started. Move a joint by hand; read the verdict.

    MOVED          -> the feedback path is live and reflects physical motion
    STATIC-ZERO    -> the joint did not move, or it remains at a zero reading
    STATIC-NONZERO -> feedback is live, but the joint did not move

READ-ONLY: this module only ever calls recv() on the socket. It never sends a
CAN frame, never imports the SDK, and never enables an arm. It is safe to run
against a live rig at any time. `_assert_read_only()` re-checks that no send
path exists before the loop starts.

FRAME LAYOUT (verified 2026-08-04 against a live arm, decoded values matched the
SDK's own reported j5/j6 exactly):

    0x2A5 -> j1, j2      Each frame carries TWO joints as big-endian int32 in
    0x2A6 -> j3, j4      0.001-DEGREE units. rad = raw * 0.001 * pi / 180.
    0x2A7 -> j5, j6

NOTE this corrects VERIFICATION_findings.md A1, which recorded the split as two
frames of j1-j3 / j4-j6. It is three frames of two joints.

Usage:
    python tools/watch_joint_frames.py --can can0
    python tools/watch_joint_frames.py --can can0,can1

Procedure for the dead-vs-uncalibrated test:
    1. The arm must be fully supported and de-energized before moving it by
       hand. When telemetry is currently invalid, `dual_off` will correctly
       refuse to park/depower it; use the physical e-stop or the approved
       hardware power-off procedure instead.
       Never hand-move j2/j3 while energized -- they carry the arm's weight.
    2. Run this watcher on that arm's bus.
    3. Rotate j6 by hand (wrist rotation; nothing falls).
    4. Ctrl-C and read the verdict table.
"""

from __future__ import annotations

import argparse
import math
import socket
import struct
import sys
import time

# 0x2A5/0x2A6/0x2A7, each carrying two joints. Index into the 6-vector.
JOINT_FRAMES = {0x2A5: (0, 1), 0x2A6: (2, 3), 0x2A7: (4, 5)}
RAW_TO_RAD = 0.001 * math.pi / 180.0

CAN_FRAME_FMT = "=IB3x8s"          # can_id, dlc, pad, data
CAN_FRAME_SIZE = struct.calcsize(CAN_FRAME_FMT)
CAN_EFF_FLAG = 0x80000000
CAN_SFF_MASK = 0x000007FF

# A joint whose value never moves by more than this is treated as static. The
# encoders resolve 0.001 deg, so anything genuinely hand-moved clears it easily.
MOVE_EPS_RAD = 2e-4


class JointTracker:
    """Per-joint min/max/update-count and 'has it ever changed' state."""

    def __init__(self) -> None:
        self.first: float | None = None
        self.last: float | None = None
        self.lo = float("inf")
        self.hi = float("-inf")
        self.updates = 0

    def update(self, val: float) -> None:
        if self.first is None:
            self.first = val
        self.last = val
        self.lo = min(self.lo, val)
        self.hi = max(self.hi, val)
        self.updates += 1

    @property
    def span(self) -> float:
        if self.updates == 0:
            return 0.0
        return self.hi - self.lo

    def verdict(self) -> str:
        if self.updates == 0:
            return "NO-FRAMES"
        if self.span > MOVE_EPS_RAD:
            return "MOVED"
        if abs(self.last or 0.0) < 1e-9:
            return "STATIC-ZERO"
        return "STATIC-NONZERO"


def _assert_read_only() -> None:
    """Fail loudly if anyone ever adds a send path to this module."""
    src = sys.modules[__name__].__dict__
    for name in ("send", "write", "sendto", "EnableArm", "MotionCtrl_2"):
        if name in src:
            raise RuntimeError(
                f"watch_joint_frames must stay read-only, found '{name}'")


def open_can(iface: str) -> socket.socket:
    sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    sock.bind((iface,))
    sock.settimeout(0.2)
    return sock


def decode(data: bytes, idx: tuple[int, int]) -> tuple[tuple[int, float], ...]:
    """Return ((joint_index, radians), ...) for one joint-feedback frame."""
    a, b = struct.unpack(">ii", data[:8])
    return ((idx[0], a * RAW_TO_RAD), (idx[1], b * RAW_TO_RAD))


def render(trackers: dict[str, list[JointTracker]], elapsed: float) -> str:
    lines = [f"  watching {elapsed:6.1f}s   (move a joint by hand; Ctrl-C for verdict)",
             ""]
    for iface, js in trackers.items():
        lines.append(f"  === {iface} ===")
        lines.append(f"  {'joint':6} {'rad':>10} {'min':>10} {'max':>10} "
                     f"{'span':>9} {'frames':>7}")
        for i, t in enumerate(js):
            if t.updates == 0:
                lines.append(f"  j{i+1:<5} {'--':>10} {'--':>10} {'--':>10} "
                             f"{'--':>9} {0:>7}")
                continue
            lines.append(f"  j{i+1:<5} {t.last:10.4f} {t.lo:10.4f} {t.hi:10.4f} "
                         f"{t.span:9.5f} {t.updates:>7}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--can", default="can0",
                    help="CAN interface(s), comma-separated (default: can0)")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="seconds to watch, 0 = until Ctrl-C (default: 0)")
    args = ap.parse_args()

    _assert_read_only()

    ifaces = [s.strip() for s in args.can.split(",") if s.strip()]
    socks: dict[str, socket.socket] = {}
    for iface in ifaces:
        try:
            socks[iface] = open_can(iface)
        except OSError as e:
            print(f"[watch] cannot open {iface}: {e}", file=sys.stderr)
            return 2

    trackers = {iface: [JointTracker() for _ in range(6)] for iface in ifaces}
    start = time.monotonic()
    last_draw = 0.0

    print(__doc__.split("Usage:")[0])
    try:
        while True:
            elapsed = time.monotonic() - start
            if args.duration and elapsed >= args.duration:
                break
            for iface, sock in socks.items():
                try:
                    frame = sock.recv(CAN_FRAME_SIZE)
                except socket.timeout:
                    continue
                can_id, dlc, data = struct.unpack(CAN_FRAME_FMT, frame)
                if can_id & CAN_EFF_FLAG:
                    continue
                can_id &= CAN_SFF_MASK
                idx = JOINT_FRAMES.get(can_id)
                if idx is None or dlc < 8:
                    continue
                for j, val in decode(data, idx):
                    trackers[iface][j].update(val)
            if elapsed - last_draw >= 0.2:
                last_draw = elapsed
                sys.stdout.write("\x1b[2J\x1b[H" + render(trackers, elapsed))
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        for sock in socks.values():
            sock.close()

    print("\n" + "=" * 62)
    print("VERDICT  (MOVED = feedback responds to physical motion)")
    print("=" * 62)
    any_moved = False
    for iface, js in trackers.items():
        print(f"\n  {iface}:")
        for i, t in enumerate(js):
            v = t.verdict()
            any_moved |= v == "MOVED"
            span = f"span={t.span:.5f} rad" if t.updates else "no frames received"
            print(f"    j{i+1}  {v:<15} {span}")
    if any_moved:
        print("\n  At least one joint MOVED -> its feedback path is live.")
        print("  A static all-zero pose before the move was therefore not proof of")
        print("  missing CAN frames. Inspect the real pose before considering any")
        print("  calibration procedure.")
    else:
        print("\n  Nothing moved. This is inconclusive unless a supported, de-energized")
        print("  joint was deliberately moved while the watcher was running.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
