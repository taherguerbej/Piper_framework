"""P0.1 exit criterion: the shape-and-provenance tests for the left-arm authority contract.

The load-bearing test is :func:`test_provenance_fails_if_teacher_left_action_reconnected`
— the contract's whole purpose is to make that specific regression loud, and a
provenance check that cannot fail is worth nothing.
"""

from __future__ import annotations

import pytest
import torch

from isaac_so_arm101.teacher_compat import contract as C


def _fake_step(teacher_action: torch.Tensor, left_action: torch.Tensor, *, reconnect_teacher: bool = False):
    """Mimic one Isaac Lab step: execute an action, then build the observation from it.

    ``mdp.last_action("left_arm_action")`` returns the action term's ``raw_actions``,
    which ``process_actions`` copies straight from the tensor handed to ``env.step``.
    So the 12:18 slice of the next observation is whatever left action was EXECUTED —
    which is the property the contract relies on and this helper reproduces.
    """
    executed = C.compose_executed_action(teacher_action, left_action)
    n = teacher_action.shape[0]
    obs = torch.zeros(n, C.OBS_DIM)
    src = teacher_action[:, C.LEFT_ACTION] if reconnect_teacher else executed[:, C.LEFT_ACTION]
    obs[:, C.obs_slice("left_last_action")] = src
    obs[:, C.obs_slice("right_last_action")] = executed[:, C.RIGHT_ACTION]
    return executed, obs


# --- layout -----------------------------------------------------------------


def test_observation_layout_sums_to_51():
    assert sum(d for _, d in C.OBS_TERMS) == C.OBS_DIM == 51


@pytest.mark.parametrize(
    "term, expected",
    [
        ("left_last_action", (12, 18)),
        ("estimated_target_position", (36, 39)),
        ("est_ee_to_target", (39, 42)),
        ("estimate_staleness", (42, 43)),
        ("inter_arm_min_distance", (43, 44)),
        ("left_camera_frame_pose", (44, 51)),
    ],
)
def test_known_term_offsets(term, expected):
    """Pinned against STRATEGY_V2 §2.2/§16.2. These offsets are the frozen contract."""
    s = C.obs_slice(term)
    assert (s.start, s.stop) == expected


def test_all_groups_are_contiguous_and_cover_the_vector():
    covered = []
    for group in C.OBS_GROUPS:
        s = C.group_slice(group)
        covered.append((s.start, s.stop))
    covered.sort()
    assert covered[0][0] == 0 and covered[-1][1] == C.OBS_DIM
    for (_, prev_stop), (start, _) in zip(covered, covered[1:]):
        assert prev_stop == start, "observation groups must tile the 51-D vector without gaps or overlap"


def test_unknown_names_raise():
    with pytest.raises(KeyError):
        C.obs_slice("no_such_term")
    with pytest.raises(KeyError):
        C.group_slice("no_such_group")


# --- action composition -----------------------------------------------------


def test_compose_takes_left_from_source_and_right_from_teacher():
    teacher = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    left = torch.full((2, 6), -7.0)
    executed = C.compose_executed_action(teacher, left)
    assert torch.equal(executed[:, C.LEFT_ACTION], left)
    assert torch.equal(executed[:, C.RIGHT_ACTION], teacher[:, C.RIGHT_ACTION])


def test_compose_does_not_mutate_the_teacher_action():
    """The harness still needs the teacher's raw output to report condition-A deltas."""
    teacher = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    before = teacher.clone()
    C.compose_executed_action(teacher, torch.zeros(2, 6))
    assert torch.equal(teacher, before)


@pytest.mark.parametrize(
    "teacher_shape, left_shape",
    [((2, 11), (2, 6)), ((2, 12), (2, 5)), ((2, 12), (3, 6))],
)
def test_compose_rejects_bad_shapes(teacher_shape, left_shape):
    with pytest.raises(ValueError):
        C.compose_executed_action(torch.zeros(*teacher_shape), torch.zeros(*left_shape))


# --- the section 16.4 inversion ---------------------------------------------


def test_action_to_q_des_round_trip():
    a = torch.randn(8, 6)
    assert torch.allclose(C.normalised_left_action(C.q_des_left_from_action(a)), a, atol=1e-6)


def test_zero_action_maps_to_the_default_pose():
    q = C.q_des_left_from_action(torch.zeros(1, 6))
    assert torch.allclose(q, torch.tensor(C.Q_DEFAULT_LEFT).unsqueeze(0))


def test_inversion_uses_the_left_scale_not_the_right_one():
    """0.5 vs 0.25 — swapping them is a silent factor-of-two error in left_last_action."""
    q = C.q_des_left_from_action(torch.ones(1, 6))
    expected = torch.tensor(C.Q_DEFAULT_LEFT) + C.ACTION_SCALE_LEFT
    assert torch.allclose(q.squeeze(0), expected)
    assert C.ACTION_SCALE_LEFT != C.ACTION_SCALE_RIGHT


# --- provenance: the P0.1 exit criterion ------------------------------------


def test_provenance_passes_when_the_external_left_action_is_executed():
    teacher = torch.randn(4, 12)
    left = torch.randn(4, 6)
    _, obs = _fake_step(teacher, left)
    C.check_left_provenance(obs, left, teacher_left_action=teacher[:, C.LEFT_ACTION])


def test_provenance_fails_if_teacher_left_action_reconnected():
    """The regression P0.1 exists to forbid: v3's own discarded left output fed back."""
    teacher = torch.randn(4, 12)
    left = torch.randn(4, 6)
    _, obs = _fake_step(teacher, left, reconnect_teacher=True)
    with pytest.raises(C.ProvenanceError) as exc:
        C.check_left_provenance(obs, left, teacher_left_action=teacher[:, C.LEFT_ACTION])
    assert "TEACHER" in str(exc.value), "the message must name the actual cause, not just report a mismatch"


def test_provenance_fails_on_zeroed_left_last_action():
    """Feeding zeros is the other tempting shortcut, and is also a lie (§4.2)."""
    left = torch.randn(4, 6) + 1.0
    obs = torch.zeros(4, C.OBS_DIM)
    with pytest.raises(C.ProvenanceError):
        C.check_left_provenance(obs, left)


def test_provenance_tolerance_is_tight_enough_to_catch_a_small_bias():
    left = torch.randn(4, 6)
    obs = torch.zeros(4, C.OBS_DIM)
    obs[:, C.obs_slice("left_last_action")] = left + 1e-3
    with pytest.raises(C.ProvenanceError):
        C.check_left_provenance(obs, left)


def test_provenance_rejects_a_wrongly_shaped_observation():
    with pytest.raises(ValueError):
        C.check_left_provenance(torch.zeros(4, 50), torch.zeros(4, 6))


# --- live-env cross-checks --------------------------------------------------


def test_verify_obs_layout_accepts_the_contract_order():
    C.verify_obs_layout([n for n, _ in C.OBS_TERMS], [d for _, d in C.OBS_TERMS])


def test_verify_obs_layout_rejects_reordering():
    names = [n for n, _ in C.OBS_TERMS]
    names[0], names[1] = names[1], names[0]
    with pytest.raises(C.ProvenanceError):
        C.verify_obs_layout(names, [d for _, d in C.OBS_TERMS])


def test_verify_obs_layout_rejects_a_changed_dim():
    dims = [d for _, d in C.OBS_TERMS]
    dims[-1] = 6
    with pytest.raises(C.ProvenanceError):
        C.verify_obs_layout([n for n, _ in C.OBS_TERMS], dims)


def test_verify_obs_layout_accepts_isaaclab_tuple_dims():
    """``group_obs_term_dim`` reports shapes as tuples, e.g. ``(6,)``."""
    C.verify_obs_layout([n for n, _ in C.OBS_TERMS], [(d,) for _, d in C.OBS_TERMS])


def test_verify_default_joint_pos_matches_the_anchors():
    C.verify_default_joint_pos(torch.tensor(C.Q_DEFAULT_LEFT), torch.tensor(C.Q_DEFAULT_RIGHT))


def test_verify_default_joint_pos_catches_a_moved_anchor():
    """If the articulation's default moves, every inverted left action is off by a constant."""
    bad = torch.tensor(C.Q_DEFAULT_LEFT).clone()
    bad[0] += 0.05
    with pytest.raises(C.ProvenanceError):
        C.verify_default_joint_pos(bad, torch.tensor(C.Q_DEFAULT_RIGHT))
