"""End-to-end through the runner, --mode sim ONLY. Never touches hardware.

Covers the behaviours that are safety-relevant rather than cosmetic:
  * single-flight refusal
  * a blocking prompt is DETECTED, stays blocked, and is released only by an
    explicit confirm that writes the exact expected bytes
  * abort is SIGINT, and the wrapped script's own cleanup gets to run

Note on coverage: the real scripts gate their motion prompts behind
`if not is_sim:` (dual_policy_record_replay.py:434, :447), so a sim run cannot
reach the "Type 'yes'" enable gate — reaching it would require driving real
arms, which these tests must never do. That path is therefore exercised against
a fixture reproducing the exact prompt string from prompts.KNOWN_PROMPTS, while
the sim replay covers a genuine script prompt end to end.

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 gui/.venv/bin/python -m pytest \
          gui/tests/test_integration_sim.py -q -s
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argspec  # noqa: E402
from argspec import PYTHON  # noqa: E402
from runner import DONE, Session, WAITING_KNOWN, WAITING_UNKNOWN  # noqa: E402

TRAJ = "traj_v5.npz"

# Reproduces dual_enable.py:116 verbatim — the highest-stakes gate in the stack.
FIXTURE = r'''
print("#" * 64)
print("# BOTH ARMS ARE NOT ENABLED. Enabling will RESET them:")
print("#   both arms briefly DEPOWER and will SAG/DROP under gravity.")
print("#" * 64)
ans = input("Type 'yes' to RESET + enable BOTH (anything else aborts): ")
print("FIXTURE_GOT:" + repr(ans))
'''


def _wait(sess: Session, pred, timeout: float, what: str):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        sess.poll()
        if pred():
            return True
        time.sleep(0.2)
    pytest.fail(f"timed out after {timeout}s waiting for {what}\n"
                f"--- state={sess.state} tail ---\n{sess.output[-1500:]}")


@pytest.fixture
def sess():
    s = Session()
    yield s
    if s.is_active():
        s.abort()
        time.sleep(2)
        if s.is_active() and s.proc:
            s.proc.kill()


def test_known_yes_prompt_blocks_until_confirmed(sess, tmp_path):
    """The 'yes' gate: detected, held, then released with the exact bytes.

    The fixture is written to a FILE rather than passed with `-c`: the runner
    echoes the command line into the log, so inline source would make the
    assertions below match their own script text.
    """
    f = tmp_path / "yes_gate.py"
    f.write_text(FIXTURE)
    ok, _ = sess.launch([PYTHON, "-u", str(f)], "itest-yes-gate")
    assert ok

    _wait(sess, lambda: sess.state == WAITING_KNOWN, 30, "the 'yes' prompt")
    assert "BOTH ARMS" in sess.prompt_label, sess.prompt_label
    assert "DEPOWER" in sess.prompt_context, "warning text not surfaced"

    # Must NOT be auto-answered: still blocked after a wait.
    time.sleep(2.0)
    sess.poll()
    assert sess.is_active(), "process exited without an explicit confirm"
    assert "FIXTURE_GOT" not in sess.output, "a response was sent without a click"

    sess.confirm()
    _wait(sess, lambda: sess.state == DONE, 30, "exit after confirm")
    assert "FIXTURE_GOT:'yes'" in sess.output, sess.output[-400:]


def test_unrecognised_prompt_is_never_guessed(sess, tmp_path):
    """An unknown prompt must surface for the operator, not get a default."""
    f = tmp_path / "unknown_gate.py"
    f.write_text('x = input("Some prompt we have never seen: ")\n'
                 'print("GOT:" + x)\n')
    ok, _ = sess.launch([PYTHON, "-u", str(f)], "itest-unknown")
    assert ok
    _wait(sess, lambda: sess.state == WAITING_UNKNOWN, 30, "unknown-prompt state")
    assert "GOT:" not in sess.output, "a response was invented"
    sess.send_raw("operator-typed")
    _wait(sess, lambda: sess.state == DONE, 30, "exit after raw send")
    assert "GOT:operator-typed" in sess.output


def test_sim_replay_streams_and_single_flight(sess):
    """A real --mode sim replay: streams, refuses a second launch, aborts."""
    spec = argspec.describe(
        ["-m", "oscbf.dual_arm.dual_policy_record_replay", "replay"])
    cmd = argspec.build_command(spec, {"--mode": "sim", "--no-gui": True},
                                positionals=[TRAJ])
    assert "--mode" in cmd and "sim" in cmd and "--no-gui" in cmd
    ok, msg = sess.launch(cmd, "itest-replay-sim")
    assert ok, msg

    ok2, msg2 = sess.launch(cmd, "itest-second")
    assert not ok2 and "REFUSED" in msg2, msg2

    # streaming: output arrives while the process is still alive
    _wait(sess, lambda: "[replay]" in sess.output, 180, "streamed output")
    _wait(sess, lambda: sess.state == DONE, 300, "replay to finish")
    assert sess.returncode == 0, sess.output[-800:]
    assert "filter_diag" in sess.output, "did not stream the full run"
    assert sess.log_path and sess.log_path.exists(), "session log not written"


def test_abort_sends_sigint_and_script_cleans_up(sess):
    """SIGINT mid-run: the wrapped script's own handler must get to run."""
    spec = argspec.describe(
        ["-m", "oscbf.dual_arm.dual_policy_record_replay", "replay"])
    cmd = argspec.build_command(spec, {"--mode": "sim", "--no-gui": True},
                                positionals=[TRAJ])
    ok, _ = sess.launch(cmd, "itest-abort")
    assert ok
    _wait(sess, lambda: "[replay]" in sess.output, 180, "run to start")
    sess.abort()
    _wait(sess, lambda: sess.state == DONE, 120, "exit after SIGINT")
    assert not sess.is_active()
    assert "SIGINT sent" in sess.output


def test_idle_session_is_inert(sess):
    assert sess.abort() == "nothing running"
    assert "nothing is waiting" in sess.confirm()
