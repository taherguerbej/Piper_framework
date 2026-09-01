"""Deployment-bridge model: the arithmetic, and the gains read from the deploy source.

A SEPARATE PACKAGE, deliberately. Everything under ``training/`` transitively imports
``isaaclab`` (``training/__init__.py`` registers gym envs, ``training/mdp/__init__.py``
re-exports the obs/reward terms), and importing ``isaaclab`` requires a live
``SimulationApp``. Anything living there is therefore unreachable from an ordinary
``pytest`` run. This is the same constraint that made ``teacher_compat/`` its own
package.

The D1 action-space map and the D2 bridge arithmetic are the parts that have to be
right, so they live here, where it can
be tested in milliseconds without a GPU. ``training/mdp/dual_piper_bridge_action.py``
imports these -- there is no second copy of the arithmetic to drift.

Spec: STAGE0_MODULAR_SPEC_2026-08-24.md §2.2, as corrected by
``p05_results/d2_bridge/D2_RESULTS_2026-08-24.md``.
"""

from .action_space import (
    JointEnvelope,
    deploy_envelope,
    deploy_limit_overrides,
    envelope_from_hard_limits,
    envelope_from_soft_limits,
    normalised_to_q_des,
    q_to_normalised,
    read_soft_limit_factor,
    read_urdf_joint_limits,
    soft_limits,
    training_envelope,
)
from .bridge_math import apply_anti_windup, bridge_position_target
from .deploy_bridge_constants import DeployBridge, deploy_bridge

__all__ = [
    # D2 - the plant
    "apply_anti_windup",
    "bridge_position_target",
    "DeployBridge",
    "deploy_bridge",
    # D1 - the action space
    "JointEnvelope",
    "deploy_envelope",
    "deploy_limit_overrides",
    "envelope_from_hard_limits",
    "envelope_from_soft_limits",
    "normalised_to_q_des",
    "q_to_normalised",
    "read_soft_limit_factor",
    "read_urdf_joint_limits",
    "soft_limits",
    "training_envelope",
]
