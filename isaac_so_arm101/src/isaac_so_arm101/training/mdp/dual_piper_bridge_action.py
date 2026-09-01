"""Absolute joint-position action whose plant is the deployment velocity bridge.

STAGE0_MODULAR_SPEC_2026-08-24.md §2.2 (D2).

What is being emulated
----------------------
``dual_policy_deploy.py`` never hands the policy's ``q_des`` to the arm. It runs
a proportional velocity bridge at 100 Hz::

    qdot_des = K_BRIDGE * (q_des - q_meas)          (dual_policy_deploy.py:619)
    qdot     = clip(qdot_des, +-qdot_max)           (CBF QP box, then
                                                     dual_env.py:132)
    -> joint velocity command

which is a ``qdot_max`` bang-bang slew everywhere the position error exceeds
``qdot_max / K_BRIDGE = 0.03`` rad, and a proportional decay inside that band.
The training plant today is an implicit PD with ``velocity_limit_sim = 1.5``:
ten times faster, and -- more importantly -- a *different shape* on final
approach, because a PD with a velocity ceiling decelerates on its own error
curve rather than on a fixed 0.03 rad zone. Final approach is where a 2 cm
acceptance bar lives, so the shape is the part that matters.

This term reproduces the bridge inside the sim's own position-control loop::

    per PHYSICS step (dt_sim), holding this policy step's q_des:
        qdot_cmd = clip(K_BRIDGE * (q_des - q_meas), +-qdot_max)
        q_cmd    = clip(q_cmd_prev + qdot_cmd * dt_sim,          <- integrating reference
                        q_meas +- effort_limit/stiffness)         <- anti-windup
        -> q_cmd is the implicit-PD position target for this physics step

Note the reference integrates its own previous value, not ``q_meas``. §2.2 wrote
``q_cmd = q_meas + qdot_cmd * dt``, and that is measurably wrong: re-reading ``q_meas``
pins the PD's position error at one increment, capping its torque at
``stiffness * qdot_max * dt`` = 0.43 N.m on ``right_joint2`` against a 25 N.m limit and
a 5.6 N.m holding requirement, so the arm falls through the target and keeps going.
A velocity servo -- which is what the deployed bridge actually feeds -- is an
integrating position reference, so integrating is the faithful model rather than a
patch. ``integrate_from="measured"`` keeps the specified behaviour available and tested.
See ``p05_results/d2_bridge/D2_RESULTS_2026-08-24.md``.

``apply_actions``, not ``process_actions`` -- and why
----------------------------------------------------
``ManagerBasedRLEnv.step`` runs::

    for _ in range(self.cfg.decimation):
        self.action_manager.apply_action()
        self.sim.step(render=False)

so ``apply_actions`` is the only hook that fires once per *physics* step.
Computing the bridge in ``process_actions`` would evaluate it once per *policy*
step and hold the result for the whole decimation window -- a 30 Hz bridge, not
the 100 Hz one the arm actually runs. At ``decimation = 2`` that is not a subtle
difference: the second substep would be commanded from a position the arm has
already left, so the emulated slew would overshoot by roughly one substep's
travel on every step.

Note this is the mirror image of the bug that ``LatchedRelativeJointPositionAction``
exists to fix. There, ``apply_actions`` re-reading ``joint_pos`` per substep was
wrong, because a *relative* term double-integrates its own increment. Here
re-reading per substep is exactly right, because the bridge is a *feedback* law
on an absolute target: re-reading is the feedback. ``q_des`` is still latched
once per policy step (in ``process_actions``); only the bridge evaluation is
per-substep. Which of the two behaviours is correct depends on whether the
quantity being held is a target or an increment -- so both terms exist.

The bridge is memoryless (§2.2, property 1): ``qdot_cmd`` is a static function of
``(q_des, q_meas)``, so the MDP stays Markov in ``(q, qdot, a_prev)`` and no
observation term is needed to make the rate limit observable.

Gains and arithmetic come from :mod:`isaac_so_arm101.bridge`, a package with no
``isaaclab`` import so it can be unit-tested without a ``SimulationApp``. The gains are
read out of ``dual_policy_deploy.py`` rather than restated.

Not in this term (deliberately)
-------------------------------
* The §2.1 normalised action box (D1). ``scale``/``offset`` are inherited
  unchanged from ``JointAction``, so D1 lands as a cfg change and nothing here
  has to move.
* ``velocity_limit_sim: 1.5 -> 0.15``, the §2.2 backstop. That is an actuator
  property, set on the articulation cfg, not on the action term.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from isaac_so_arm101.bridge import (
    apply_anti_windup,
    bridge_position_target,
    deploy_bridge,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class BridgeEmulatedJointPositionAction(JointAction):
    """Absolute joint-position action, executed through the deployment bridge.

    ``q_des`` is latched once per policy step; the bridge runs every physics step.
    """

    cfg: "BridgeEmulatedJointPositionActionCfg"

    def __init__(self, cfg: "BridgeEmulatedJointPositionActionCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)

        # Resolve the gains once, at construction, so a missing deployment source
        # fails loudly at env-build time rather than silently mid-training.
        if cfg.k_bridge is None or cfg.qdot_max is None:
            bridge = deploy_bridge(cfg.deploy_source)
            self._k_bridge = float(cfg.k_bridge if cfg.k_bridge is not None else bridge.k_bridge)
            self._qdot_max = float(cfg.qdot_max if cfg.qdot_max is not None else bridge.qdot_max)
            self._gain_provenance = bridge.provenance()
        else:
            self._k_bridge = float(cfg.k_bridge)
            self._qdot_max = float(cfg.qdot_max)
            self._gain_provenance = "explicit cfg override"

        # The physics step, NOT env.step_dt. Reading the wrong one here is the
        # 30-vs-100 Hz error this term exists to avoid, so it is asserted rather
        # than assumed.
        self._dt_sim = float(cfg.dt_sim if cfg.dt_sim is not None else env.physics_dt)
        if not self._dt_sim > 0.0:
            raise ValueError(f"dt_sim must be positive, got {self._dt_sim}")

        if cfg.integrate_from not in ("measured", "command"):
            raise ValueError(
                f"integrate_from must be 'measured' or 'command', got {cfg.integrate_from!r}"
            )
        self._from_measured = cfg.integrate_from == "measured"

        # Anti-windup lead limit, per joint, from the values actually in force in the
        # sim rather than from literals. Source of those values for this articulation:
        # robots/dual_piper/dual_piper.py:57-72 (effort_limit_sim=25.0, per-joint
        # stiffness 200..20); read here as data.joint_effort_limits / joint_stiffness so
        # a cfg edit cannot drift away from the clamp.
        self._max_lead = self._resolve_max_lead(cfg)

        self._joint_pos_target = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        # Last bridge velocity, exposed for saturation diagnostics (§2.2's
        # "does it actually reach the clamp" question).
        self._qdot_cmd = torch.zeros_like(self._joint_pos_target)

    def _resolve_max_lead(self, cfg) -> torch.Tensor | None:
        """Per-joint cap on ``|q_cmd - q_meas|``, in radians.

        ``effort_limit / stiffness`` is the lead at which the implicit PD is already
        commanding its full torque. Past that point extra lead buys nothing except a
        stored release, so clamping there is inert in normal operation and bounds the
        worst case when the joint is blocked. Zero-stiffness joints (explicit actuators)
        get an infinite cap, i.e. no clamp.
        """
        if not cfg.anti_windup:
            return None
        if cfg.max_lead is not None:
            return torch.full((1, self.action_dim), float(cfg.max_lead), device=self.device)
        k = self._asset.data.joint_stiffness[:, self._joint_ids]
        tau = self._asset.data.joint_effort_limits[:, self._joint_ids]
        return torch.where(k > 0.0, tau / k.clamp_min(1e-12), torch.inf)

    @property
    def max_lead(self) -> torch.Tensor | None:
        """The per-joint anti-windup cap actually in force, ``(1|N, J)`` rad, or None."""
        return self._max_lead

    @property
    def q_cmd(self) -> torch.Tensor:
        """The bridge's integrated position reference -- what the PD is chasing."""
        return self._joint_pos_target

    @property
    def q_des(self) -> torch.Tensor:
        """The latched policy target held across this decimation window."""
        return self._processed_actions

    @property
    def qdot_cmd(self) -> torch.Tensor:
        """Bridge velocity from the most recent physics step, ``(N, J)``."""
        return self._qdot_cmd

    @property
    def bridge_gains(self) -> tuple[float, float, float]:
        """``(k_bridge, qdot_max, dt_sim)`` actually in force."""
        return self._k_bridge, self._qdot_max, self._dt_sim

    def process_actions(self, actions: torch.Tensor):
        # Bound the action in the term, not only in the training wrapper: the
        # wrapper does not exist at deployment, where the exported policy is
        # driven directly, and an unbounded action there is the v3 failure.
        if self.cfg.clip_action is not None:
            actions = torch.clamp(actions, -self.cfg.clip_action, self.cfg.clip_action)
        self._raw_actions[:] = actions
        # Absolute target. Latched here and held for the whole decimation window,
        # exactly as the deployed 30 Hz policy tick holds q_des for the 100 Hz loop.
        self._processed_actions = self._raw_actions * self._scale + self._offset

    def apply_actions(self):
        # Per PHYSICS step. Re-reading joint_pos here IS the bridge's feedback --
        # see the module docstring on why this is the opposite call to the one
        # LatchedRelativeJointPositionAction needs.
        q_meas = self._asset.data.joint_pos[:, self._joint_ids]
        base = None if self._from_measured else self._joint_pos_target
        q_cmd, self._qdot_cmd = bridge_position_target(
            self._processed_actions, q_meas, self._k_bridge, self._qdot_max,
            self._dt_sim, base=base,
        )
        # Anti-windup. An integrating reference on a blocked joint (contact, inter-arm
        # collision, a transient limit) accumulates without bound, and there is no QP in
        # training to clip it, so the release is violent. The cap is the lead at which
        # the PD is already torque-saturated, which is why it is inert in free motion --
        # verified bit-identical, not assumed:
        # p05_results/d2_bridge/D2_ANTIWINDUP_2026-08-24.md.
        # This lands on _joint_pos_target, i.e. on the value fed back as the next step's
        # integration base, which is what actually stops the wind-up.
        q_cmd = apply_anti_windup(q_cmd, q_meas, self._max_lead)
        self._joint_pos_target = q_cmd
        self._asset.set_joint_position_target(q_cmd, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        # Reset to "hold where you are": a stale q_des would command a slew on
        # the first step after a reset.
        q_now = self._asset.data.joint_pos[env_ids][:, self._joint_ids]
        self._joint_pos_target[env_ids] = q_now
        self._processed_actions[env_ids] = q_now
        self._qdot_cmd[env_ids] = 0.0


@configclass
class BridgeEmulatedJointPositionActionCfg(JointActionCfg):
    """Configuration for :class:`BridgeEmulatedJointPositionAction`."""

    class_type: type[ActionTerm] = BridgeEmulatedJointPositionAction

    k_bridge: float | None = None
    """Bridge proportional gain. ``None`` reads ``K_BRIDGE`` from the deploy source."""

    qdot_max: float | None = None
    """Velocity clamp [rad/s]. ``None`` reads the ``--qdot-max`` default from the deploy source."""

    dt_sim: float | None = None
    """Bridge integration step [s]. ``None`` uses ``env.physics_dt`` -- which is the
    correct choice; override only in a harness that has no ``ManagerBasedEnv``."""

    deploy_source: str | None = None
    """Path to ``dual_policy_deploy.py``. ``None`` uses ``OSCBF_DEPLOY_PY`` or the default."""

    clip_action: float | None = 1.0
    """Symmetric bound on the raw action before scale/offset. ``None`` disables it.

    Not ``JointActionCfg.clip``, which takes a per-joint dict and applies after scaling.
    """

    integrate_from: str = "command"
    """What the per-step velocity increment is added to.

    ``"command"`` (**default**) integrates the bridge's own reference:
    ``q_cmd = q_cmd_prev + qdot_cmd * dt``, with the velocity law still feedback on
    measured position. This is the faithful model, not a workaround. The deployed
    bridge emits a *velocity* into the arm's own servo (``dual_policy_deploy.py:642``
    -> ``DualSimPiperEnv.apply_control`` / ``PiperRealEnv``), and a velocity servo *is*
    an integrating position reference. The reference therefore leads by however much
    the PD needs, and the integrator parks exactly where ``q_meas == q_des``.

    ``"measured"`` is §2.2 verbatim: ``q_cmd = q_meas + qdot_cmd * dt``. It is kept,
    and kept tested, so the specification as written stays reproducible -- but it is
    wrong, and the arithmetic says why. Re-reading ``q_meas`` every step pins the PD's
    position error at exactly one increment, so its whole torque budget is::

        stiffness * qdot_max * dt = 170 * 0.15 * (1/60) = 0.43 N.m

    against a 25 N.m effort limit, on a joint that needs 5.6 N.m just to hold itself up
    at the step target. Measured consequence: ``right_joint2`` falls monotonically
    through ``q_des`` and keeps going, 0.139 rad past it at t = 20 s with the bridge
    commanding a full -0.15 rad/s the whole way. It is not a slow plant, it is an
    uncontrolled one. Evidence: ``p05_results/d2_bridge/D2_RESULTS_2026-08-24.md`` §4.
    """

    anti_windup: bool = True
    """Clamp ``|q_cmd - q_meas|`` so a blocked joint cannot wind the reference up.

    On by default because ``integrate_from="command"`` is on by default and an
    integrator without anti-windup is a stored slam. Set False only to reproduce an
    unclamped run.
    """

    max_lead: float | None = None
    """Explicit anti-windup cap [rad], applied to every joint. Requires ``anti_windup``.

    ``None`` (the default) computes it per joint as ``effort_limit / stiffness`` from
    ``data.joint_effort_limits`` / ``data.joint_stiffness`` -- i.e. from the values in
    force in the sim, not from literals. For this articulation those come from
    ``robots/dual_piper/dual_piper.py:57-72`` and give 0.125 rad on ``joint1`` through
    1.25 rad on ``joint6`` (0.147 rad on ``right_joint2``). Beyond that lead the PD is
    already at its effort limit, so the clamp buys no torque and costs no fidelity.
    """
