"""READ-ONLY module: pre-flight health checks. NEVER enables, NEVER moves.

run_preflight() answers "is the robot connected and ready for commands?"
with a structured report and human-readable diagnoses. Safe to run at any
time, including while another process is controlling the arm (reads only).
"""

from __future__ import annotations

import dataclasses
import logging
import subprocess
import time

import numpy as np

from .telemetry import (
    DEFAULT_TIMEOUT,
    TelemetryTimeout,
    read_joint_positions_settled,
)

log = logging.getLogger("robot_ops.preflight")


@dataclasses.dataclass
class PreflightReport:
    can_port: str
    can_exists: bool = False
    can_up: bool = False
    can_bitrate: int | None = None
    sdk_connected: bool = False
    reads_ok: bool = False
    read_ms: float | None = None          # mean ms per get_joint_positions()
    q: list[float] | None = None          # last joint read (radians)
    motor_errors: list[bool] | None = None
    arm_enabled: bool | None = None
    control_mode: str | None = None
    status_text: str | None = None        # full format_status() capture
    firmware: str | None = None
    problems: list[str] = dataclasses.field(default_factory=list)
    fixes: list[str] = dataclasses.field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        lines = [f"Preflight for {self.can_port}: {'OK' if self.ok else 'FAILED'}"]
        lines.append(f"  CAN interface : exists={self.can_exists} up={self.can_up}"
                     f" bitrate={self.can_bitrate}")
        lines.append(f"  SDK connected : {self.sdk_connected}")
        if self.reads_ok:
            lines.append(f"  joint reads   : OK ({self.read_ms:.4f} ms/read)"
                         f"  q={np.round(self.q, 4).tolist()}")
        if self.motor_errors is not None:
            bad = [i for i, e in enumerate(self.motor_errors) if e]
            lines.append(f"  motor errors  : {'NONE' if not bad else bad}")
        if self.arm_enabled is not None:
            lines.append(f"  arm enabled   : {self.arm_enabled}"
                         f"  control_mode={self.control_mode}")
        if self.firmware:
            lines.append(f"  firmware      : {self.firmware}")
        for p, f in zip(self.problems, self.fixes):
            lines.append(f"  PROBLEM: {p}")
            lines.append(f"     FIX : {f}")
        return "\n".join(lines)


def _check_can_interface(report: PreflightReport) -> bool:
    """Read-only `ip` queries; no sudo needed. Returns True if usable."""
    port = report.can_port
    try:
        brief = subprocess.run(
            ["ip", "-br", "link", "show", port],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        report.problems.append(f"could not run `ip link` ({e})")
        report.fixes.append("check iproute2 is installed / PATH is sane")
        return False

    if brief.returncode != 0:
        report.problems.append(
            f"CAN interface '{port}' does not exist (USB-CAN adapter not "
            f"detected)")
        report.fixes.append(
            "plug in / re-seat the USB-CAN adapter, check `ip -br link show "
            "type can`, and confirm the robot power supply is on")
        return False
    report.can_exists = True

    report.can_up = " UP " in brief.stdout or brief.stdout.split()[1] == "UP"
    try:
        details = subprocess.run(
            ["ip", "-details", "link", "show", port],
            capture_output=True, text=True, timeout=5,
        ).stdout
        for line in details.splitlines():
            if "bitrate" in line:
                report.can_bitrate = int(
                    line.split("bitrate")[-1].strip().split()[0])
                break
    except Exception:  # bitrate is informational only
        pass

    if not report.can_up:
        report.problems.append(f"CAN interface '{port}' is DOWN")
        report.fixes.append(
            "run `python -m oscbf.robot_ops connect` (needs sudo), or "
            f"`sudo ip link set {port} up type can bitrate 1000000`")
        return False
    if report.can_bitrate is not None and report.can_bitrate != 1_000_000:
        report.problems.append(
            f"'{port}' bitrate is {report.can_bitrate}, expected 1000000")
        report.fixes.append(
            f"sudo ip link set {port} down && sudo ip link set {port} up "
            f"type can bitrate 1000000")
        return False
    return True


def run_preflight(
    can_port: str = "can0",
    n_reads: int = 10,
    telemetry_timeout: float = DEFAULT_TIMEOUT,
) -> PreflightReport:
    """READ-ONLY health check. Never calls enable(); never commands motion."""
    report = PreflightReport(can_port=can_port)

    if not _check_can_interface(report):
        return report

    # Lazy import: only pull the SDK once the bus itself looks usable.
    try:
        from piper_control import piper_interface
    except ImportError as e:
        report.problems.append(f"piper_control not importable ({e})")
        report.fixes.append("conda activate oscbf (piper_control v1.5.0 lives there)")
        return report

    try:
        robot = piper_interface.PiperInterface(can_port=can_port)
    except Exception as e:  # SDK raises ConnectionError/RuntimeError variants
        report.problems.append(f"SDK could not connect on {can_port}: {e}")
        report.fixes.append(
            "bus is UP but the SDK failed - power-cycle the arm, re-seat the "
            "USB-CAN cable, then retry `status`")
        return report
    report.sdk_connected = True

    try:
        # Reported pose comes from a SETTLED read (validated: not all-zeros,
        # not a partial CAN frame, stable across the window). A bare warm-up
        # loop cannot do this — get_joint_positions() is a cached accessor.
        # See robot_ops/telemetry.py and VERIFICATION_findings.md (A1).
        try:
            q_settled = read_joint_positions_settled(
                robot, port=can_port, timeout=telemetry_timeout)
            report.q = [float(x) for x in q_settled]
            report.reads_ok = True
        except TelemetryTimeout as e:
            report.reads_ok = False
            report.problems.append(str(e))
            report.fixes.append(
                "confirm the arm is powered and this is the right CAN port; "
                "`python -m oscbf.dual_arm.can_ports` shows the mapping")

        # Timing is deliberately measured on RAW cached reads: read_ms is the
        # accessor's latency, not the settling time.
        t0 = time.perf_counter()
        for _ in range(n_reads):
            robot.get_joint_positions()
        report.read_ms = (time.perf_counter() - t0) / n_reads * 1e3
    except Exception as e:
        report.problems.append(f"joint-position read failed: {e}")
        report.fixes.append("arm powered? bus quiet? try again after `connect`")
        return report

    try:
        report.motor_errors = robot.get_motor_errors()
        if any(report.motor_errors):
            bad = [i for i, err in enumerate(report.motor_errors) if err]
            report.problems.append(f"motor driver errors on joints {bad}")
            report.fixes.append(
                "clear with piper_init.clear_joint_errors() then re-check; "
                "if persistent, power-cycle the arm")
    except Exception as e:
        log.warning("motor-error read failed: %s", e)

    try:
        report.arm_enabled = bool(robot.is_arm_enabled())
        report.control_mode = robot.control_mode.name
    except Exception as e:
        log.warning("enable/control-mode read failed: %s", e)

    try:
        report.status_text = robot.format_status()
    except Exception as e:
        log.warning("format_status failed: %s", e)

    try:
        report.firmware = robot.get_piper_firmware_version()
    except Exception as e:
        log.warning("firmware version read failed: %s", e)

    return report
