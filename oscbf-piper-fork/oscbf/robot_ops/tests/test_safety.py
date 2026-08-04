"""Unit tests for safety.gated_enable / SafeSession (mock env, no hardware).

Run:  python -m unittest discover -s oscbf/robot_ops/tests -v
"""

from __future__ import annotations

import builtins
import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from oscbf.robot_ops.safety import SafeSession, gated_enable


class MockEnv:
    def __init__(self, ready: bool):
        self._ready = ready
        self.enable_calls = 0
        self.hold_calls = 0

    def is_ready(self) -> bool:
        return self._ready

    def enable(self):
        self.enable_calls += 1

    def hold(self):
        self.hold_calls += 1

    def get_joint_state(self):
        return np.zeros(6)


class GatedEnableTests(unittest.TestCase):
    def test_ready_enables_without_prompt(self):
        env = MockEnv(ready=True)
        with mock.patch.object(builtins, "input",
                               side_effect=AssertionError("prompted!")):
            with redirect_stdout(io.StringIO()):
                result = gated_enable(env)
        self.assertTrue(result)
        self.assertEqual(env.enable_calls, 1)

    def test_not_ready_requires_literal_yes(self):
        env = MockEnv(ready=False)
        with mock.patch.object(builtins, "input", return_value="yes"):
            with redirect_stdout(io.StringIO()):
                result = gated_enable(env)
        self.assertTrue(result)
        self.assertEqual(env.enable_calls, 1)

    def test_not_ready_yes_is_case_and_space_tolerant(self):
        env = MockEnv(ready=False)
        with mock.patch.object(builtins, "input", return_value="  YES  "):
            with redirect_stdout(io.StringIO()):
                result = gated_enable(env)
        self.assertTrue(result)
        self.assertEqual(env.enable_calls, 1)

    def test_not_ready_anything_else_aborts(self):
        for answer in ["", "y", "no", "Enter", "yess"]:
            env = MockEnv(ready=False)
            with mock.patch.object(builtins, "input", return_value=answer):
                with redirect_stdout(io.StringIO()):
                    result = gated_enable(env)
            self.assertFalse(result, f"answer {answer!r} should abort")
            self.assertEqual(env.enable_calls, 0,
                             f"answer {answer!r} must NOT call enable()")

    def test_not_ready_ctrl_c_aborts(self):
        env = MockEnv(ready=False)
        with mock.patch.object(builtins, "input",
                               side_effect=KeyboardInterrupt):
            with redirect_stdout(io.StringIO()):
                result = gated_enable(env)
        self.assertFalse(result)
        self.assertEqual(env.enable_calls, 0)

    def test_not_ready_eof_aborts(self):
        env = MockEnv(ready=False)
        with mock.patch.object(builtins, "input", side_effect=EOFError):
            with redirect_stdout(io.StringIO()):
                result = gated_enable(env)
        self.assertFalse(result)
        self.assertEqual(env.enable_calls, 0)

    def test_auto_yes_enables_after_countdown(self):
        env = MockEnv(ready=False)
        with mock.patch.object(builtins, "input",
                               side_effect=AssertionError("prompted!")):
            with mock.patch("time.sleep"):  # skip the 3 s countdown
                with redirect_stdout(io.StringIO()):
                    result = gated_enable(env, auto_yes=True)
        self.assertTrue(result)
        self.assertEqual(env.enable_calls, 1)


class MockRobot:
    """Fake PiperInterface for the streamed-recovery path."""

    def __init__(self):
        self.mode_switches = 0
        self.enables = 0
        self.position_cmds = []
        self.collision_levels = None

    def get_joint_positions(self):
        return [0.0] * 6

    def set_emergency_stop(self, state):
        pass

    def set_arm_mode(self, **kwargs):
        self.mode_switches += 1

    def enable_arm(self):
        self.enables += 1

    def command_joint_positions(self, q):
        self.position_cmds.append(list(q))

    def set_collision_protection(self, levels):
        self.collision_levels = list(levels)


class StuckFirmwareEnv(MockEnv):
    """enable() raises TimeoutError; becomes ready after N streamed cycles."""

    def __init__(self, ready_after_cycles: int | None = 3):
        super().__init__(ready=False)
        self.robot = MockRobot()
        self.collision_protection_level = 3
        self._enabled = False
        self._ready_after = ready_after_cycles
        self.setpoint_resets = 0

    def enable(self):
        self.enable_calls += 1
        raise TimeoutError("reset_arm")

    def is_ready(self) -> bool:
        if self._ready_after is None:
            return False
        return self.robot.mode_switches >= self._ready_after

    def reset_setpoint(self):
        self.setpoint_resets += 1


class StreamedRecoveryTests(unittest.TestCase):
    def test_timeout_falls_back_to_streamed_enable(self):
        env = StuckFirmwareEnv(ready_after_cycles=3)
        with mock.patch.object(builtins, "input", return_value="yes"):
            with mock.patch("time.sleep"):
                with redirect_stdout(io.StringIO()):
                    result = gated_enable(env)
        self.assertTrue(result)
        self.assertGreaterEqual(env.robot.mode_switches, 3)
        self.assertGreaterEqual(env.robot.enables, 1)
        # held at measured pose, collision protection set, setpoint re-anchored
        self.assertEqual(env.robot.position_cmds[0], [0.0] * 6)
        self.assertEqual(env.robot.collision_levels, [3] * 6)
        self.assertTrue(env._enabled)
        self.assertEqual(env.setpoint_resets, 1)

    def test_recovery_failure_returns_false(self):
        env = StuckFirmwareEnv(ready_after_cycles=None)  # never ready
        with mock.patch.object(builtins, "input", return_value="yes"):
            with mock.patch("time.sleep"):
                with mock.patch("time.time",
                                side_effect=[i * 1.0 for i in range(1000)]):
                    with redirect_stdout(io.StringIO()):
                        result = gated_enable(env)
        self.assertFalse(result)
        self.assertFalse(env._enabled)


class SafeSessionTests(unittest.TestCase):
    def test_normal_exit_holds(self):
        env = MockEnv(ready=True)
        with redirect_stdout(io.StringIO()):
            with SafeSession(env):
                pass
        self.assertEqual(env.hold_calls, 1)

    def test_keyboard_interrupt_holds_and_is_suppressed(self):
        env = MockEnv(ready=True)
        with redirect_stdout(io.StringIO()):
            session = SafeSession(env)
            with session:
                raise KeyboardInterrupt
        self.assertEqual(env.hold_calls, 1)
        self.assertTrue(session.interrupted)

    def test_exception_holds_and_is_suppressed(self):
        env = MockEnv(ready=True)
        with redirect_stdout(io.StringIO()):
            session = SafeSession(env)
            with session:
                raise RuntimeError("boom")
        self.assertEqual(env.hold_calls, 1)
        self.assertTrue(session.failed)

    def test_hold_failure_does_not_raise(self):
        env = MockEnv(ready=True)
        env.hold = mock.Mock(side_effect=RuntimeError("hold failed"))
        with redirect_stdout(io.StringIO()):
            with SafeSession(env):
                pass  # cleanup must swallow the hold failure


if __name__ == "__main__":
    unittest.main()
