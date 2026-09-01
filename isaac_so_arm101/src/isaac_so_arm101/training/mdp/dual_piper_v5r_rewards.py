"""STAGE 1 / v5-R — `command_lead`, the one reward term with no in-repo precedent (§5.4).

Every other term in §5.4 already exists and is reused unchanged:
`position_command_error_tanh` and `inter_arm_collision_penalty` from
`tasks/reach/mdp`, `action_l2` and `action_rate_l2` from `isaaclab.envs.mdp`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def command_lead(
    env: "ManagerBasedRLEnv",
    action_name: str = "right_arm_action",
    hinge_rad: float = 0.10,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """`Σⱼ max(0, |q_des,j − q_j| − hinge)²`. Return the MAGNITUDE; weight is negative.

    WHY (§5.4). The bridge saturates at `|q_des − q| = qdot_max/K_BRIDGE = 0.03` rad.
    Past that, extra lead buys **no additional speed** -- it only guarantees overshoot on
    arrival, because `q_des` is still far ahead when `q` reaches the target. A policy with
    no cost on lead converges to permanent saturation: bang-bang motion with no fine
    authority near the target. That is the mechanism behind the observed end-of-trajectory
    oscillation (`traj_v5`: 78% of steps pinned on the CBF envelope).

    The hinge at 0.10 rad is **3.3x the saturation point**, so every legitimate full-speed
    motion costs exactly zero and the term cannot bias the reach or slow the approach, by
    construction. It bites only on runaway: at a 2 rad lead it costs ~3.6/s per joint,
    comparable to the whole task reward, which is the right scale for a behaviour to
    extinguish.

    `q_des` is the action term's `processed_actions` -- for `NormalisedJointPositionAction`
    that is exactly `c + s·clip(a, ±1)`, the commanded target, not the bridge's per-substep
    interpolation.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.action_manager.get_term(action_name)
    lead = (term.processed_actions - asset.data.joint_pos[:, asset_cfg.joint_ids]).abs()
    excess = (lead - hinge_rad).clamp(min=0.0)

    log = env.extras.setdefault("log", {})
    log["Metrics/v5r/command_lead_max"] = lead.max()
    log["Metrics/v5r/command_lead_p_mean"] = lead.mean()
    log["Metrics/v5r/frac_steps_lead_over_hinge"] = (
        (lead > hinge_rad).any(dim=1).float().mean()
    )
    return torch.sum(torch.square(excess), dim=1)


def joint_posture_l2(
    env: "ManagerBasedRLEnv",
    action_name: str = "right_arm_action",
    joint_names: tuple[str, ...] = ("right_joint5", "right_joint6"),
) -> torch.Tensor:
    """STAGE 1f — `Σ_{j in joint_names} q_norm_j²`. Return the MAGNITUDE; weight is negative.

    POSITION, NOT ACTION -- and the distinction is the point of the term
    ==================================================================
    `action_l2` penalises `Σa²`, the COMMANDED normalised position, summed over all six
    joints. This penalises the ACHIEVED normalised position `(q − c)/s` of two named
    joints. Two differences, both deliberate:

    * **Per-joint identity.** Stages 1b and 1c established that a sum-of-squares penalty
      over all joints cannot fix a per-joint posture problem: raising `action_l2` 5x moved
      `Σa²` by 3.8% and REDISTRIBUTED the effort it removed from j4 onto j6 (0.338 ->
      0.425), because the objective is indifferent to WHICH joint carries the magnitude.
      Naming the joints removes that degree of freedom.
    * **Achieved, not commanded.** `q_norm` is where the arm IS; `a` is where it was told
      to go. Under the D2 bridge they converge at settle (`a = q_norm` is exactly "hold",
      §2.1) but differ through every transient. The achieved position is the quantity that
      matters at deployment -- it is what determines how close the arm sits to the joint
      limits the OSCBF QP has to defend, which is the whole reason §5.2 cares about
      posture. Penalising the command would leave the plant free to sit somewhere else
      during the ~5 s the bridge needs to cross the envelope.

    `q_norm` is read from the ACTION TERM'S OWN `q_norm()`, so `c` and `s` are D1's, by
    construction, with no second copy of the envelope anywhere.

    THE ANCHOR IS THE ENVELOPE CENTRE, NOT `Q_DEFAULT` -- §2.1. `a = 0` is the joint-range
    centre under D1, which is what makes this simultaneously a posture prior and a
    limit-avoidance prior. Anchoring at `Q_DEFAULT` instead would reintroduce exactly the
    asymmetry §2.1 rejected when it discarded the `Q_DEFAULT`-anchored action space.

    TWO HONEST CAVEATS, because this term is NOT free on both joints
    ---------------------------------------------------------------
    1. **j6 is a genuine null DOF** and this term is free there: position-only tracking of
       the `right_link6` ORIGIN requires exactly 0.000 rad of j6 travel for all 2048
       sampled targets, so nothing opposes centring it. Any positive weight should drive
       it to zero.
    2. **j5 is NOT null, and the centre is not where the kinematics want it.** D1's 2048
       IK solutions put j5 in [-0.618, -0.138] rad = `q_norm` in [-0.563, -0.126]; the
       centre this term pulls toward is 0, i.e. OUTSIDE that range. So on j5 the term
       genuinely trades against the task, and it should be read as "use the least extreme
       IK-feasible posture", not "centre j5". This is why the weight is sized small and
       why metrics 1 and 2 are watched as regressions rather than assumed safe.

    A third caveat that argues the other way, recorded so the choice is not oversold:
    `gamma = 0.99` is a 3.3 s horizon at 30 Hz, while crossing j5's half-envelope at the
    0.15 rad/s plant takes 0.769/0.15 = **5.1 s**. Part of the benefit of moving a joint
    toward the centre therefore falls beyond the discount horizon while the cost is
    immediate. An ACTION-space version of this term would not have that asymmetry. If
    this term underperforms its pre-registered target, that asymmetry -- not the weight --
    is the first thing to examine.
    """
    term = env.action_manager.get_term(action_name)
    names = list(term._joint_names)
    cols = [names.index(n) for n in joint_names]     # BY NAME, never a fixed column
    qn = term.q_norm()[:, cols]

    log = env.extras.setdefault("log", {})
    for n, c in zip(joint_names, range(len(cols))):
        log[f"Metrics/v5r/qnorm_abs_{n}"] = qn[:, c].abs().mean()
    return torch.sum(torch.square(qn), dim=1)
