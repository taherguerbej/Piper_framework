"""F3: no control may offer a raw `canN`.

The rig's interface names are assigned by USB enumeration order and have
swapped three times (2026-07-21, 2026-07-23, 2026-08-04). A dropdown that
defaults to a literal 'can0' addresses whichever arm happens to be there. These
tests pin the two properties that matter: every offered port is LABELLED with
the arm it resolves to, and a failed resolution offers NOTHING rather than a
plausible guess.

The resolver is injected, so none of this needs a rig.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import canports  # noqa: E402

# Verbatim `python -m oscbf.dual_arm.can_ports` output, swapped-port day.
REAL_OUTPUT = """[can_ports] CAN adapters on this machine:
  can0       serial=001D00375746571620383839  -> right
  can1       serial=003E00365746570F20383839  -> left
[can_ports] resolved by adapter serial: LEFT=can1, RIGHT=can0
[can_ports] LEFT=can1  RIGHT=can0
"""

FAILED_OUTPUT = """[can_ports] CAN adapters on this machine:
  (no USB CAN interfaces found)
[can_ports] could not resolve the arms by adapter serial.
NOT guessing: a swapped L/R assignment drives the wrong arm.
"""


def _run(out):
    return lambda argv, timeout: out


def test_parses_the_resolver_summary_line():
    res = canports.resolve(run=_run(REAL_OUTPUT))
    assert res.ok
    assert res.left == "can1"
    assert res.right == "can0"


def test_choices_are_labelled_with_the_arm_not_bare_canN():
    """The whole point: the operator picks an ARM, and sees which port it is."""
    res = canports.resolve(run=_run(REAL_OUTPUT))
    choices = res.choices()
    assert [v for _, v in choices] == ["can1", "can0"]
    labels = [lab for lab, _ in choices]
    assert any("LEFT" in x and "can1" in x for x in labels), labels
    assert any("RIGHT" in x and "can0" in x for x in labels), labels
    # No label may be a naked interface name.
    assert not any(lab.strip() in ("can0", "can1") for lab in labels)


def test_failed_resolution_offers_no_port_at_all():
    """Never fall back to a default. An unresolved rig gets an empty list."""
    res = canports.resolve(run=_run(FAILED_OUTPUT))
    assert not res.ok
    assert res.choices() == []
    assert "did not report" in res.error
    assert "UNRESOLVED" in res.header_md()


def test_resolution_failure_never_raises():
    """The console must still render with the arms unplugged."""
    def boom(argv, timeout):
        raise OSError("no such interface")
    res = canports.resolve(run=boom)
    assert not res.ok and res.choices() == []
    assert "no such interface" in res.error


def test_timeout_is_reported_not_raised():
    def slow(argv, timeout):
        raise subprocess.TimeoutExpired(cmd="can_ports", timeout=timeout)
    res = canports.resolve(run=slow, timeout=5)
    assert not res.ok and "timed out" in res.error


def test_header_names_both_arms_and_when_it_was_resolved():
    res = canports.resolve(run=_run(REAL_OUTPUT))
    md = res.header_md()
    assert "can1" in md and "can0" in md
    assert "LEFT" in md and "RIGHT" in md
    assert res.at and res.at in md          # staleness must be visible


def test_swapped_ports_produce_swapped_labels():
    """The regression that matters: same code, ports the other way round."""
    swapped = REAL_OUTPUT.replace("LEFT=can1  RIGHT=can0",
                                  "LEFT=can0  RIGHT=can1")
    res = canports.resolve(run=_run(swapped))
    assert res.left == "can0" and res.right == "can1"
    assert ("LEFT / camera  (can0)", "can0") in res.choices()
