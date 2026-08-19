"""P0.1 — the left-arm authority contract for the frozen v3 teacher.

Authoritative reference: ``TEACHER_STUDENT_STRATEGY_V2.md`` §7.1 (P0.1), §16.4, §16.6.

THE CONTRACT
------------

::

    LEFT ARM   : owned by an EXTERNAL source (search policy, scripted sweep, ...)
                 for the entire episode. v3's own left-arm output a[0:6] is
                 computed and DISCARDED.
    RIGHT ARM  : owned by the frozen v3 teacher, a[6:12], at all times
                 (subject to the P0.3 HOLD decision, which is not implemented here).

    left_last_action  := the EXTERNAL source's actual normalised left action
    right_last_action := v3's own previous right action (unchanged)

Why ``left_last_action`` has to be repopulated (§4.2): six of v3's 51 input dims are
defined as *the previous left-arm action*. If an external source drives the left arm
and v3's own discarded output is fed back, the network sees a self-consistent fiction
that contradicts ``left_joint_pos_rel`` / ``left_joint_vel_rel``, which do reflect
reality. Feeding zeros is equally a lie. The only mutually consistent option is to
feed what actually drove the arm.

In Isaac Lab this happens *for free* provided the action tensor is overridden BEFORE
``env.step``: ``mdp.last_action(action_name="left_arm_action")`` returns
``env.action_manager.get_term("left_arm_action").raw_actions``
(``IsaacLab/source/isaaclab/isaaclab/envs/mdp/observations.py:657``), and
``JointPositionAction.process_actions`` assigns ``raw_actions`` straight from the
tensor handed to ``env.step``. :func:`check_left_provenance` is what turns that
"provided" into an assertion — it is the P0.1 exit criterion, and it fails loudly if
anyone reconnects v3's own left output.

FACT — every constant below is mirrored from the repo, not chosen here:

- action terms and scales: ``training/dual_piper_teacher_joint_pos_env_cfg.py:59-70``
  (left ``scale=0.5``, right ``scale=0.25``, both ``use_default_offset=True``)
- observation term order: ``training/dual_piper_teacher_env_cfg.py:126-200``
- deploy-side mirror of the same constants:
  ``oscbf-piper-fork/oscbf/dual_arm/dual_policy_deploy.py:115-126``

This module imports torch and nothing else on purpose: ``isaaclab`` cannot be imported
without a live ``SimulationApp``, so anything that must be unit-tested offline has to
stay clear of it.
"""

from __future__ import annotations

import torch

__all__ = [
    "ACTION_DIM",
    "ACTION_SCALE_LEFT",
    "ACTION_SCALE_RIGHT",
    "LEFT_ACTION",
    "N_ARM_DOF",
    "OBS_DIM",
    "OBS_GROUPS",
    "OBS_TERMS",
    "ProvenanceError",
    "Q_DEFAULT_LEFT",
    "Q_DEFAULT_RIGHT",
    "RIGHT_ACTION",
    "check_left_provenance",
    "compose_executed_action",
    "group_slice",
    "left_last_action_from_obs",
    "normalised_left_action",
    "obs_slice",
    "q_des_left_from_action",
    "verify_default_joint_pos",
    "verify_obs_layout",
]

N_ARM_DOF = 6
ACTION_DIM = 12
OBS_DIM = 51

#: Slices into the 12-D action vector the teacher emits.
LEFT_ACTION = slice(0, N_ARM_DOF)
RIGHT_ACTION = slice(N_ARM_DOF, ACTION_DIM)

#: ``q_des = Q_DEFAULT + scale * a`` (``use_default_offset=True``). NOT a delta from
#: the measured pose — an absolute target anchored at the default pose.
ACTION_SCALE_LEFT = 0.5
ACTION_SCALE_RIGHT = 0.25

#: Default (anchor) joint positions. ``left_joint1 = -1.0`` is set deliberately so the
#: camera starts facing the right arm's workspace
#: (``dual_piper_teacher_joint_pos_env_cfg.py:36-40``).
Q_DEFAULT_LEFT = (-1.0, 0.8, -1.2, 0.0, -0.6, 0.0)
Q_DEFAULT_RIGHT = (0.0, 0.8, -1.2, 0.0, -0.6, 0.0)

#: The 51-D observation, term by term, in declaration order. Order is load-bearing:
#: the flat vector is what the frozen ``policy.pt`` was trained on, so a reordering
#: here is silently catastrophic rather than an error.
OBS_TERMS: tuple[tuple[str, int], ...] = (
    ("left_joint_pos_rel", 6),
    ("left_joint_vel_rel", 6),
    ("left_last_action", 6),
    ("right_joint_pos_rel", 6),
    ("right_joint_vel_rel", 6),
    ("right_last_action", 6),
    ("estimated_target_position", 3),
    ("est_ee_to_target", 3),
    ("estimate_staleness", 1),
    ("inter_arm_min_distance", 1),
    ("left_camera_frame_pose", 7),
)

#: Term groups for P0.2's observation-consistency breakdown (§7.2). The point of the
#: grouping is diagnostic: it separates "the target estimate got worse" from "the
#: left-arm proprioception went out of distribution", which are different failures
#: with different fixes.
OBS_GROUPS: dict[str, tuple[str, ...]] = {
    "left_proprio": ("left_joint_pos_rel", "left_joint_vel_rel"),
    "left_last_action": ("left_last_action",),
    "right_proprio": ("right_joint_pos_rel", "right_joint_vel_rel"),
    "right_last_action": ("right_last_action",),
    "estimate": ("estimated_target_position", "est_ee_to_target"),
    "staleness": ("estimate_staleness",),
    "inter_arm": ("inter_arm_min_distance",),
    "camera_pose": ("left_camera_frame_pose",),
}


def _build_slices() -> dict[str, slice]:
    out, start = {}, 0
    for name, dim in OBS_TERMS:
        out[name] = slice(start, start + dim)
        start += dim
    if start != OBS_DIM:
        raise AssertionError(f"OBS_TERMS sums to {start}, expected {OBS_DIM}")
    return out


_OBS_SLICES = _build_slices()


class ProvenanceError(AssertionError):
    """Raised when the 51-D vector handed to v3 does not carry the declared left action."""


def obs_slice(name: str) -> slice:
    """Slice of the 51-D observation occupied by observation term ``name``."""
    try:
        return _OBS_SLICES[name]
    except KeyError:
        raise KeyError(f"unknown observation term '{name}'; known: {list(_OBS_SLICES)}") from None


def group_slice(group: str) -> slice:
    """Slice covering an :data:`OBS_GROUPS` entry.

    Every group happens to be contiguous in the v3 layout, and this function asserts
    that rather than assuming it — if a future term order breaks contiguity, callers
    that build per-group metrics need to know.
    """
    try:
        terms = OBS_GROUPS[group]
    except KeyError:
        raise KeyError(f"unknown observation group '{group}'; known: {list(OBS_GROUPS)}") from None
    slices = [obs_slice(t) for t in terms]
    start, stop = slices[0].start, slices[-1].stop
    if sum(s.stop - s.start for s in slices) != stop - start:
        raise AssertionError(f"observation group '{group}' is not contiguous: {terms}")
    return slice(start, stop)


def compose_executed_action(teacher_action: torch.Tensor, left_action: torch.Tensor) -> torch.Tensor:
    """Return the 12-D action to execute: external left, frozen-teacher right.

    v3's own ``a[0:6]`` is discarded here and nowhere else — this function is the
    single place the left/right split is enforced. Returns a new tensor; neither
    input is mutated (the caller usually still needs the teacher's raw output for
    condition-A comparison).
    """
    if teacher_action.shape[-1] != ACTION_DIM:
        raise ValueError(f"teacher_action must be (..., {ACTION_DIM}), got {tuple(teacher_action.shape)}")
    if left_action.shape[-1] != N_ARM_DOF:
        raise ValueError(f"left_action must be (..., {N_ARM_DOF}), got {tuple(left_action.shape)}")
    if left_action.shape[:-1] != teacher_action.shape[:-1]:
        raise ValueError(
            f"batch mismatch: teacher_action {tuple(teacher_action.shape)} vs left_action {tuple(left_action.shape)}"
        )
    executed = teacher_action.clone()
    executed[..., LEFT_ACTION] = left_action.to(dtype=executed.dtype, device=executed.device)
    return executed


def q_des_left_from_action(left_action: torch.Tensor) -> torch.Tensor:
    """Normalised left action -> commanded left joint targets (rad).

    ``q_des = Q_DEFAULT_LEFT + ACTION_SCALE_LEFT * a``.
    """
    q_default = torch.as_tensor(Q_DEFAULT_LEFT, dtype=left_action.dtype, device=left_action.device)
    return q_default + ACTION_SCALE_LEFT * left_action


def normalised_left_action(q_des_left: torch.Tensor) -> torch.Tensor:
    """Commanded left joint targets (rad) -> the normalised action v3 would have emitted.

    The §16.4 inversion, ``a = (q_des - Q_DEFAULT_LEFT) / ACTION_SCALE_LEFT``. This is
    what an external left-arm owner must write into ``left_last_action`` so that the
    teacher's three left-arm input groups stay mutually consistent.
    """
    q_default = torch.as_tensor(Q_DEFAULT_LEFT, dtype=q_des_left.dtype, device=q_des_left.device)
    return (q_des_left - q_default) / ACTION_SCALE_LEFT


def left_last_action_from_obs(obs: torch.Tensor) -> torch.Tensor:
    """Extract dims 12:18 — what the teacher believes drove the left arm last step."""
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"obs must be (..., {OBS_DIM}), got {tuple(obs.shape)}")
    return obs[..., obs_slice("left_last_action")]


def check_left_provenance(
    obs: torch.Tensor,
    expected_left_action: torch.Tensor,
    *,
    atol: float = 1e-5,
    teacher_left_action: torch.Tensor | None = None,
) -> None:
    """Assert the observation carries the external left action in dims 12:18.

    This is the P0.1 exit criterion in executable form. Call it every step of the
    P0.2 harness: it is cheap, and the failure it catches (someone reconnecting v3's
    own left output, or an override applied after ``env.step`` instead of before) is
    otherwise completely silent — the run still produces plausible numbers.

    ``teacher_left_action`` is optional and used only to sharpen the error message:
    when the observation matches the teacher's own output instead of the external
    one, that is the specific regression this check exists to catch.
    """
    seen = left_last_action_from_obs(obs)
    expected = expected_left_action.to(dtype=seen.dtype, device=seen.device)
    if seen.shape != expected.shape:
        raise ProvenanceError(f"left_last_action shape {tuple(seen.shape)} != expected {tuple(expected.shape)}")
    err = (seen - expected).abs().max().item()
    if err <= atol:
        return
    detail = ""
    if teacher_left_action is not None:
        t = teacher_left_action.to(dtype=seen.dtype, device=seen.device)
        if t.shape == seen.shape and (seen - t).abs().max().item() <= atol:
            detail = (
                " — it matches the TEACHER's own left action, i.e. v3's discarded output has been "
                "reconnected to the arm or to the observation. This is the exact regression P0.1 forbids."
            )
    raise ProvenanceError(
        f"left_last_action (obs dims 12:18) does not carry the external left action: "
        f"max|seen - expected| = {err:.3e} > atol {atol:.1e}.{detail}"
    )


def verify_obs_layout(term_names: list[str], term_dims: list[int]) -> None:
    """Cross-check a live observation manager's policy group against :data:`OBS_TERMS`.

    Isaac Lab exposes ``observation_manager.active_terms["policy"]`` and
    ``group_obs_term_dim["policy"]``. Comparing them here means the harness fails at
    startup — rather than producing a plausible-looking CSV — if the env cfg ever
    drifts from the frozen checkpoint's input contract.
    """
    expected_names = [n for n, _ in OBS_TERMS]
    if list(term_names) != expected_names:
        raise ProvenanceError(
            "observation term ORDER does not match the frozen v3 contract.\n"
            f"  env:      {list(term_names)}\n  contract: {expected_names}"
        )
    flat_dims = [d[0] if isinstance(d, (tuple, list)) else int(d) for d in term_dims]
    expected_dims = [d for _, d in OBS_TERMS]
    if flat_dims != expected_dims:
        raise ProvenanceError(
            "observation term DIMS do not match the frozen v3 contract.\n"
            f"  env:      {flat_dims}\n  contract: {expected_dims}"
        )


def verify_default_joint_pos(
    default_left: torch.Tensor, default_right: torch.Tensor, *, atol: float = 1e-6
) -> None:
    """Check the live articulation's default joint positions against the anchors.

    ``use_default_offset=True`` means the articulation's ``default_joint_pos`` IS the
    offset the action scale is applied around. If it ever differs from
    :data:`Q_DEFAULT_LEFT`, then :func:`normalised_left_action` is inverting against
    the wrong anchor and every ``left_last_action`` this module writes is wrong by a
    constant — a bias that would look like a modelling result rather than a bug.
    """
    for label, seen, expected in (
        ("left", default_left, Q_DEFAULT_LEFT),
        ("right", default_right, Q_DEFAULT_RIGHT),
    ):
        exp = torch.as_tensor(expected, dtype=seen.dtype, device=seen.device)
        if seen.shape[-1] != N_ARM_DOF:
            raise ProvenanceError(f"{label} default_joint_pos has {seen.shape[-1]} dims, expected {N_ARM_DOF}")
        err = (seen - exp).abs().max().item()
        if err > atol:
            raise ProvenanceError(
                f"{label} arm default_joint_pos does not match Q_DEFAULT_{label.upper()}: "
                f"max abs diff {err:.3e}\n  env:      {seen.flatten().tolist()}\n  contract: {list(expected)}"
            )
