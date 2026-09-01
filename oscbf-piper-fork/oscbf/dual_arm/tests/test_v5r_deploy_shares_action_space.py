"""STAGE 2 — deploy and training must share the D1/D2 arithmetic, not merely agree.

Same discipline as `contract/tests/test_stage0_contract.py`: assert the STRUCTURE, not
the numbers. Two implementations that agree on the values you happened to test are the
exact failure mode this project has already hit twice (the frame-offset and prior-point
incidents), and both times the numbers agreed right up until they didn't.

So these tests assert **function-object identity** and scan the AST for a second copy of
the arithmetic. A numerical check is included at the end, but only as a smoke test --
it is explicitly NOT the guarantee.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "/mnt/data/oscbf-piper-fork")
sys.path.insert(0, "/mnt/data/isaac_so_arm101/src")

from isaac_so_arm101.bridge import action_space, bridge_math          # noqa: E402
from oscbf.dual_arm import v5r_deploy                                  # noqa: E402

_TRAIN_ACTION = Path("/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/mdp/"
                     "dual_piper_normalised_action.py")
_TRAIN_BRIDGE = Path("/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/mdp/"
                     "dual_piper_bridge_action.py")
_DEPLOY = Path("/mnt/data/oscbf-piper-fork/oscbf/dual_arm/v5r_deploy.py")


def _calls(path: Path) -> set[str]:
    """Every function NAME called anywhere in a module."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                out.add(f.id)
            elif isinstance(f, ast.Attribute):
                out.add(f.attr)
    return out


def test_deploy_imports_the_same_action_space_object_as_training():
    """IDENTITY, not equality: the same object, at the same address."""
    assert v5r_deploy.normalised_to_q_des is action_space.normalised_to_q_des
    assert v5r_deploy.q_to_normalised is action_space.q_to_normalised


def test_deploy_imports_the_same_bridge_object_as_training():
    assert v5r_deploy.bridge_position_target is bridge_math.bridge_position_target


def test_training_calls_those_same_functions():
    """The other half of the claim: training reaches the same two entry points.

    Without this, deploy could import D1/D2 faithfully while training had quietly
    drifted onto a private copy -- and the identity tests above would still pass.
    """
    assert "normalised_to_q_des" in _calls(_TRAIN_ACTION)
    assert "bridge_position_target" in _calls(_TRAIN_BRIDGE)


def test_deploy_does_not_reimplement_the_envelope_map():
    """No second copy of `q_des = c + s*a` or `(q-c)/s` in the deploy module.

    Scans for arithmetic on names that look like the envelope parameters. A literal
    re-implementation is what this is here to prevent -- catching it by shape rather
    than by hoping someone notices in review.
    """
    tree = ast.parse(_DEPLOY.read_text(), filename=str(_DEPLOY))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp):
            continue
        src = ast.unparse(node)
        # `c + s * a` or `(q - c) / s` written out by hand, in any spacing
        compact = src.replace(" ", "")
        if ("+s*" in compact or "+self.s*" in compact
                or ")/s" in compact or ")/self.s" in compact):
            offenders.append(f"{node.lineno}: {src}")
    assert not offenders, (
        "deploy appears to re-implement the D1 envelope map instead of calling "
        "`normalised_to_q_des` / `q_to_normalised`:\n" + "\n".join(offenders))


def test_deploy_applies_the_adopted_j5_clip_before_the_shared_map():
    """Order matters: narrow j5, THEN hand to D1 -- the same order training uses."""
    src = _DEPLOY.read_text()
    i_clip = src.index("a[J5_COL] = np.clip")
    i_map = src.index("normalised_to_q_des(", i_clip)
    assert i_clip < i_map, "j5 must be narrowed BEFORE the shared envelope map"
    assert v5r_deploy.J5_CLIP == 0.7


def test_deploy_uses_the_link6_origin_not_ee_position():
    """§7.7 invariant 3. `ee_position()` adds a 20 cm gripper-TCP offset.

    AST, not a substring scan. The deploy module NAMES `ee_position()` in prose, to
    say it must not be used -- and a line scan flags that docstring, punishing the
    documentation that records the invariant. `test_stage0_contract.py` learned this
    exact lesson with `tau_detect`; the fix is to look for a CALL.
    """
    assert "ee_position" not in _calls(_DEPLOY)
    # and the origin IS taken from the transform chain
    assert "joint_to_world_transforms" in _calls(_DEPLOY)


def test_observation_is_26d_and_has_no_left_arm_term():
    """§5.1's headline rejection, asserted at the deployment boundary too."""
    env = action_space.training_envelope("right")

    class _FakeRobot:
        def joint_to_world_transforms(self, q):
            import jax.numpy as jnp
            return jnp.stack([jnp.eye(4)] * 7)

    b = v5r_deploy.V5RObsBuilder(_FakeRobot(), (0.0, -0.16, 0.0))
    obs = b.build(np.zeros(6), np.zeros(6), np.array([0.3, -0.2, 0.35]), 0.0, 1.0)
    assert obs.shape == (26,)
    # 6 + 6 + 6 + 3 + 3 + 1 + 1, and nothing left-arm-shaped anywhere in the builder
    src = _DEPLOY.read_text()
    build_src = src[src.index("    def build(self, q_right"):]
    build_src = build_src[:build_src.index("\n\ndef ")]
    for banned in ("q_left", "qdot_left", "left_q", "inter_arm", "cam_pos", "cam_quat"):
        assert banned not in build_src, f"left-arm/v3 term {banned!r} leaked into the obs"


def test_numbers_agree_too_but_this_is_only_a_smoke_test():
    """Secondary. The guarantee is identity above; this catches a wiring slip."""
    import torch
    env = action_space.training_envelope("right")
    c = np.asarray(env.c); s = np.asarray(env.s)
    a = np.array([0.2, -0.3, 0.5, 0.1, -0.9, 0.4])
    got = v5r_deploy.to_q_des_right(a, c, s)
    a_clipped = a.copy()
    a_clipped[4] = np.clip(a_clipped[4], -0.7, 0.7)
    expect, _ = action_space.normalised_to_q_des(
        torch.as_tensor(a_clipped).unsqueeze(0),
        torch.as_tensor(c).unsqueeze(0), torch.as_tensor(s).unsqueeze(0), clip=1.0)
    assert np.allclose(got, expect.squeeze(0).numpy(), atol=1e-12)
