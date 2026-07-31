"""B5: per-arm soft joint-limit override, keyed by adapter serial.

No hardware. The serial->arm lookup is mocked, so these run anywhere.
"""

import numpy as np
import pytest

from oscbf.robot_ops import config

LEFT_SERIAL = "003E00365746570F20383839"    # camera arm, carries the ZED
RIGHT_SERIAL = "001D00375746571620383839"   # reach arm
J6 = config.J6_INDEX

URDF_LO = np.array([-2.62, 0.0, -2.97, -1.74, -1.22, -2.0944])
URDF_HI = np.array([2.62, 3.14, 0.0, 1.74, 1.22, 2.0944])


def test_left_arm_j6_is_clamped():
    ov = config.joint_limit_override(LEFT_SERIAL)
    assert ov, "LEFT adapter must carry an override"
    lo, hi = config.apply_limit_override(URDF_LO, URDF_HI, ov, verbose=False)
    assert hi[J6] == pytest.approx(1.30)
    assert hi[J6] < URDF_HI[J6], "clamp must be TIGHTER than the URDF limit"
    assert lo[J6] == pytest.approx(URDF_LO[J6]), "negative side untouched"


def test_right_arm_has_no_override():
    """Post-re-zero the right window sits inside travel; clamping would be wrong."""
    assert config.joint_limit_override(RIGHT_SERIAL) == {}
    lo, hi = config.apply_limit_override(
        URDF_LO, URDF_HI, config.joint_limit_override(RIGHT_SERIAL), verbose=False)
    np.testing.assert_allclose(hi, URDF_HI)
    np.testing.assert_allclose(lo, URDF_LO)


def test_unknown_serial_is_a_no_op():
    assert config.joint_limit_override("DEADBEEF") == {}
    assert config.joint_limit_override(None) == {}


def test_override_never_loosens():
    """A clamp may only tighten — a mistaken entry must not widen a limit."""
    ov = {J6: (None, 99.0)}     # absurdly wide
    lo, hi = config.apply_limit_override(URDF_LO, URDF_HI, ov, verbose=False)
    assert hi[J6] == pytest.approx(URDF_HI[J6]), "must keep the tighter URDF limit"


def test_resolution_is_by_serial_not_interface_name(monkeypatch):
    """The clamp must follow the ARM across a canN reshuffle.

    Same adapter serial, opposite interface name — the override must move with
    the serial, which is the whole point of not keying on canN.
    """
    import oscbf.dual_arm.can_ports as cp

    monkeypatch.setattr(cp, "can_interface_serials",
                        lambda: {"can0": LEFT_SERIAL, "can1": RIGHT_SERIAL})
    assert config.joint_limit_override_for_port("can0")   # left is on can0 today
    assert not config.joint_limit_override_for_port("can1")

    monkeypatch.setattr(cp, "can_interface_serials",
                        lambda: {"can0": RIGHT_SERIAL, "can1": LEFT_SERIAL})
    assert not config.joint_limit_override_for_port("can0")  # swapped
    assert config.joint_limit_override_for_port("can1")


def test_cbf_barrier_respects_the_override():
    """Consumer #2: the joint-limit barrier must see the clamped upper limit."""
    import jax.numpy as jnp
    from oscbf.core.manipulator import load_piper
    from oscbf.dual_arm.dual_config import DualPiperFullConfig

    left = load_piper(with_collision=True)
    right = load_piper(with_collision=True, zed_mirrored=True)
    lo, hi = config.apply_limit_override(
        left.joint_lower_limits, left.joint_upper_limits,
        config.joint_limit_override(LEFT_SERIAL), verbose=False)

    common = dict(base_offset_left=(0.0, 0.16, 0.0),
                  base_offset_right=(0.0, -0.16, 0.0),
                  alpha_gain=4.0, qdot_max=0.15, joint_limit_factor=1.0)
    plain = DualPiperFullConfig(left, right, **common)
    clamped = DualPiperFullConfig(left, right, joint_limits_left=(lo, hi), **common)

    # A left-j6 pose legal under the URDF but past the +1.30 clamp.
    q = jnp.zeros(12).at[J6].set(1.6)
    h_plain = np.asarray(plain.h_1(q))
    h_clamped = np.asarray(clamped.h_1(q))

    # Upper-limit rows come first in the per-arm joint block: h = (mid+half) - q
    assert h_plain[J6] > 0, "URDF barrier should still be satisfied at 1.6"
    assert h_clamped[J6] < 0, "clamped barrier must be VIOLATED at 1.6"
    # And the right arm's block must be untouched by a left-only override.
    per_arm = 12 + 17 + 26 + 3
    np.testing.assert_allclose(h_plain[per_arm:per_arm + 12],
                               h_clamped[per_arm:per_arm + 12])
