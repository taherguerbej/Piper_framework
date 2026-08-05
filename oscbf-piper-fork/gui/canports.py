"""Resolve LEFT/RIGHT CAN interfaces by asking the stack's own resolver.

WHY THIS EXISTS: `can0`/`can1` are handed out by USB enumeration order and have
swapped repeatedly (2026-07-21, 2026-07-23, and again mid-session 2026-08-04).
Any GUI control that offers a raw `canN` as a default is offering to talk to
whichever arm happens to be on it today — the exact trap that burned two
sessions. Every interface the operator can pick must be LABELLED with the arm it
currently resolves to, and re-resolved rather than remembered.

Hard Rule Zero applies here too: `oscbf.dual_arm.can_ports` imports nothing but
`os` and `pathlib`, so importing it would be harmless in practice — and it is
still not imported. The GUI runs the module's own `__main__` as a subprocess and
parses the single line that module exists to print. One rule with no "harmless"
exceptions is a rule that survives the next edit.

NOT CACHED, deliberately. A stale mapping is worse than a slow one.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime

from argspec import PYTHON, REPO

ARGV = ["-m", "oscbf.dual_arm.can_ports"]

# The resolver's own summary line: "[can_ports] LEFT=can1  RIGHT=can0".
# `can_ports` prints TWO such pairs — an earlier comma-separated one ("resolved
# by adapter serial: LEFT=can1, RIGHT=can0") and the final bare summary. The
# character class excludes the comma so the first form cannot yield "can1,", and
# the last match wins so the authoritative final line is the one used.
_RESOLVED_RE = re.compile(r"LEFT=([A-Za-z0-9_.-]+)[,\s]+RIGHT=([A-Za-z0-9_.-]+)")


@dataclass
class Resolution:
    """One point-in-time answer to 'which interface is which arm?'."""

    left: str | None = None
    right: str | None = None
    at: str = ""
    raw: str = ""
    error: str = ""
    _stamp: datetime | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return bool(self.left and self.right)

    def choices(self) -> list[tuple[str, str]]:
        """(label, value) pairs for a Dropdown: the label carries the arm.

        Empty when resolution failed — an unresolved rig must offer NO port to
        click, not a plausible-looking guess.
        """
        if not self.ok:
            return []
        return [(f"LEFT / camera  ({self.left})", self.left),
                (f"RIGHT / reach  ({self.right})", self.right)]

    def header_md(self) -> str:
        if self.ok:
            return (f"**LEFT** `{self.left}`  ·  **RIGHT** `{self.right}`"
                    f"  <sub>resolved {self.at}</sub>")
        return ("**⚠️ CAN ports UNRESOLVED** — commands that name a port will "
                f"not be offered.  <sub>checked {self.at or '—'}</sub>")


def _default_run(argv: list[str], timeout: float) -> str:
    p = subprocess.run([PYTHON, "-u", *argv], cwd=REPO, capture_output=True,
                       text=True, timeout=timeout)
    return (p.stdout or "") + (p.stderr or "")


def resolve(run=None, timeout: float = 30.0) -> Resolution:
    """Ask `can_ports` who is who. `run` is injectable so tests need no rig.

    Never raises: the console must still render when the arms are unplugged.
    A failed resolution is reported as such and yields no selectable ports.
    """
    now = datetime.now()
    stamp = now.strftime("%H:%M:%S")
    runner = run or _default_run
    try:
        out = runner(ARGV, timeout)
    except subprocess.TimeoutExpired:
        return Resolution(at=stamp, _stamp=now,
                          error=f"can_ports timed out after {timeout}s")
    except Exception as e:                                    # noqa: BLE001
        return Resolution(at=stamp, _stamp=now, error=f"can_ports failed: {e}")

    hits = _RESOLVED_RE.findall(out or "")
    if not hits:
        return Resolution(at=stamp, raw=out or "", _stamp=now,
                          error="can_ports did not report a LEFT=/RIGHT= pair")
    left, right = hits[-1]        # the final summary line is authoritative
    return Resolution(left=left, right=right, at=stamp, raw=out or "",
                      _stamp=now)
