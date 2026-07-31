"""Isaac Lab :class:`ArticulationCfg` wrapper for a generated foliage USD.

Mirrors the pattern of ``robots/dual_piper/dual_piper.py`` (``DUAL_PIPER_CFG``)
so a foliage instance loads the same way as any other articulation in this repo.

The one structural difference from ``DUAL_PIPER_CFG``: that asset spawns from a
URDF via :class:`UrdfFileCfg`, because the Piper ships as URDF. Foliage is
authored straight to USD by :mod:`.generator`, so it spawns via
:class:`UsdFileCfg` -- no URDF round-trip, and the per-joint drive metadata the
generator writes survives intact.

Generate the USD before loading a cfg that points at it::

    python -m isaac_so_arm101.assets.foliage_gen.generator  # or call build_foliage_usd

Where this would plug into a task cfg (NOT wired in -- see the module's explicit
non-goals): add to a scene cfg alongside the robot, e.g.::

    @configclass
    class LeafDisplacementSceneCfg(InteractiveSceneCfg):
        robot: ArticulationCfg = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        plant: ArticulationCfg = FOLIAGE_CFG.replace(prim_path="{ENV_REGEX_NS}/Plant")

with the plant's ``init_state.pos`` set so the canopy sits inside both arms'
reachable workspace.
"""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .generator import FoliageGenCfg

FOLIAGE_ASSETS_DATA_DIR = Path(__file__).resolve().parent / "generated"
"""Where :mod:`.generator` writes instances by default (git-ignored)."""

DEFAULT_FOLIAGE_USD = FOLIAGE_ASSETS_DATA_DIR / "foliage_seed0.usd"

# Joint-name regexes. The generator names branch joints `trunk_to_branch_*` /
# `branch_to_branch_*` and leaf joints `petiole_*`, so the two groups are
# unambiguous and can carry different compliance.
BRANCH_JOINT_EXPR = ["trunk_to_branch_.*", "branch_to_branch_.*"]
PETIOLE_JOINT_EXPR = ["petiole_.*"]


def make_foliage_cfg(
    usd_path: str | Path = DEFAULT_FOLIAGE_USD,
    gen_cfg: FoliageGenCfg | None = None,
) -> ArticulationCfg:
    """Build an :class:`ArticulationCfg` for a generated foliage USD.

    The generator already bakes a zero-target angular drive onto every revolute
    joint, which is the spring. Isaac Lab's actuator model overrides USD drive
    gains at load time, so the same stiffness/damping are restated here as
    :class:`ImplicitActuatorCfg` -- otherwise the springs would silently be
    replaced by Isaac Lab's defaults. Units here are per RADIAN (Isaac Lab's
    convention), not the per-degree values written into the USD.

    Args:
        usd_path: a USD produced by :func:`~.generator.build_foliage_usd`.
        gen_cfg: the cfg that generated it, used for the actuator gains. Defaults
            to :class:`FoliageGenCfg` defaults; pass the real one if you changed
            any compliance parameter, or the springs will not match the asset.
    """
    gen_cfg = gen_cfg or FoliageGenCfg()
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                # Off for the same reason the generator disables it in USD: a
                # canopy of 100+ leaf links makes self-collision the dominant
                # solver cost and the compliant leaves jitter at rest.
                enabled_self_collisions=False,
                solver_position_iteration_count=gen_cfg.solver_position_iterations,
                solver_velocity_iteration_count=gen_cfg.solver_velocity_iterations,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            # Rest pose is the authored pose: every spring sits at its zero.
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        actuators={
            "branches": ImplicitActuatorCfg(
                joint_names_expr=BRANCH_JOINT_EXPR,
                effort_limit_sim=5.0,
                velocity_limit_sim=10.0,
                stiffness=gen_cfg.branch_stiffness,
                damping=gen_cfg.branch_damping,
            ),
            "petioles": ImplicitActuatorCfg(
                joint_names_expr=PETIOLE_JOINT_EXPR,
                # Deliberately tiny: a leaf must yield to a light push. Capping
                # effort here also bounds how hard a leaf can shove the gripper.
                effort_limit_sim=0.05,
                velocity_limit_sim=20.0,
                stiffness=gen_cfg.petiole_stiffness,
                damping=gen_cfg.petiole_damping,
                armature=gen_cfg.petiole_armature,
            ),
        },
        soft_joint_pos_limit_factor=0.95,
    )


FOLIAGE_CFG = make_foliage_cfg()
"""Default instance, mirroring ``DUAL_PIPER_CFG``.

Points at :data:`DEFAULT_FOLIAGE_USD`, which must be generated first -- the cfg
object constructs fine either way; the path is only resolved at spawn time.
"""
