"""STAGE 1 — `v5-R`, the reacher. Right arm only, on the D1 action space and D2 plant.

`STAGE0_MODULAR_SPEC_2026-08-24.md` §5. Both arms are present because the collision
reward needs them; only the right arm is trained.

    ACTION   6-D, D1 normalised: q_des = c + s·clip(a, ±1) over the 0.9 envelope
    PLANT    D2 bridge emulator, integrate_from="command", K=5.0, qdot_max=0.15
    LEFT     exogenous, P0.2 sources, anchor randomised over the 0.9 envelope
    ESTIMATE parametric contract: force_visible=True + an INDEPENDENT burst dropout
    ACTOR    26-D · CRITIC 39-D (asymmetric, obs_groups)

WHAT IS DELIBERATELY NOT HERE, and why
--------------------------------------
* **No left-arm term in the `policy` group.** §5.1's headline rejection.
* **No `inter_arm_min_distance` in the `policy` group** -- 0.2% of v3's layer-0 weight
  energy and 0.9% of the P0.2 gap. It is a CRITIC term and a REWARD term only.
* **No `joint_pos_limits` reward** -- redundant under §2.1; metric 7 logs it instead.
* **No `joint_vel_l2`** -- the plant already caps velocity and the term fights
  time-to-target.
* **No `left_camera_pointing` reward.** v3 had it; here the left arm is exogenous and
  owns nothing, so rewarding its pointing would be rewarding a disturbance.
"""

from __future__ import annotations

import copy
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaac_so_arm101.tasks.reach.mdp as reach_mdp
import isaac_so_arm101.training.mdp as teacher_mdp
from isaac_so_arm101.robots import DUAL_PIPER_CFG
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    ORANGE_SPHERE_VIS_CFG,
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaac_so_arm101.training.mdp.dual_piper_left_exogenous_action import (
    ExogenousLeftArmActionCfg,
)
from isaac_so_arm101.training.mdp.dual_piper_j5_clipped_action import (
    J5ClippedNormalisedJointPositionActionCfg,
)
from isaac_so_arm101.training.mdp.dual_piper_normalised_action import (
    NormalisedJointPositionActionCfg,
)

_LEFT_COLLISION_LINKS = ["left_link3", "left_link4", "left_link5", "left_link6"]
_RIGHT_COLLISION_LINKS = ["right_link3", "right_link4", "right_link5", "right_link6"]

#: §5.7. The contract-level dropout: mean 90 visible / 45 occluded policy steps = 3.0 s
#: and 1.5 s at 30 Hz, i.e. a stationary occluded fraction of 1/3 and dwell times that
#: actually reach the 30-step staleness cap. `extra_dropout_prob`'s i.i.d. coin flip
#: cannot produce that regime at all (`dropout.py:8-15`), which is why §5.7 asks for the
#: Markov chain by name.
BURST_MEAN_VISIBLE_STEPS = 90.0
BURST_MEAN_OCCLUDED_STEPS = 45.0


@configclass
class V5RSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    robot: ArticulationCfg = MISSING
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


@configclass
class CommandsCfg:
    """v3's box, unchanged. §5.7: changing it would break A′ comparability."""

    right_ee_pose = reach_mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(12.0, 12.0),
        debug_vis=True,
        ranges=reach_mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.40),
            pos_y=(-0.30, -0.05),
            pos_z=(0.25, 0.45),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ActionsCfg:
    # Declaration order fixes the action-vector layout. The left term is 0-D, so the
    # policy's 6 outputs are the right arm's and nothing else.
    left_arm_action = ExogenousLeftArmActionCfg(asset_name="robot")
    right_arm_action = NormalisedJointPositionActionCfg(
        asset_name="robot",
        joint_names=["right_joint.*"],
        integrate_from="command",
        clip_action=1.0,
    )


@configclass
class ObservationsCfg:
    @configclass
    class EstimateCfg(ObsGroup):
        """The parametric perception contract. Declared FIRST, referenced by NOBODY.

        `estimated_target_position` publishes its delayed estimate as
        `env.dp_target_estimator`, which policy terms 4, 5 and 7 read. It therefore has to
        run BEFORE the policy group -- `ObservationManager.compute` walks groups in
        declaration order -- but its own 3-D world-frame output must NOT reach the actor:
        §5.1's term 4 is `target_pos_rightbase`, the adapter's output, not a world-frame
        point. Leaving it in the policy group made that group 29-D, which the first dry
        run caught.
        """

        estimated_target_position = ObsTerm(
            func=teacher_mdp.estimated_target_position,
            params={
                "command_name": "right_ee_pose",
                "body_name": "left_link6",
                "offset_pos": ZED_OPTICAL_OFFSET_POS,
                "offset_quat": ZED_OPTICAL_OFFSET_QUAT,
                "half_fov_deg": teacher_mdp.POINTING_CONE_HALF_FOV_DEG,  # 55.0, unchanged; renamed 2026-09-01 so the camera field could move alone
                "noise_std": 0.01,
                "bias_mag": 0.01,
                # D4/D5: availability must NOT be a function of where the left arm
                # points. force_visible bypasses the geometric cone entirely; the burst
                # chain then supplies dropout from an INDEPENDENT process.
                "force_visible": True,
                "burst_mean_visible_steps": BURST_MEAN_VISIBLE_STEPS,
                "burst_mean_occluded_steps": BURST_MEAN_OCCLUDED_STEPS,
                "ee_body_name": "right_link6",
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PolicyCfg(ObsGroup):
        """26-D. Every term is computable at deployment from encoders, FK and §7.2."""

        right_q_norm = ObsTerm(
            func=teacher_mdp.right_q_norm,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
        )
        right_qdot_norm = ObsTerm(
            func=teacher_mdp.right_qdot_norm,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
        )
        right_last_action = ObsTerm(
            func=reach_mdp.last_action, params={"action_name": "right_arm_action"}
        )
        target_pos_rightbase = ObsTerm(func=teacher_mdp.target_pos_rightbase)
        ee_to_target = ObsTerm(func=teacher_mdp.ee_to_target_rightbase)
        staleness = ObsTerm(func=teacher_mdp.estimate_staleness)
        confidence = ObsTerm(func=teacher_mdp.target_confidence)

        def __post_init__(self):
            # §5.1: Unoise(±0.01) on terms 1 and 2 ONLY (sensor noise). Terms 4-7 already
            # carry the contract's error model; noise on top would double-count it.
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """13-D privileged supplement. Discarded at deployment (§5.5)."""

        true_target_pos_rightbase = ObsTerm(func=teacher_mdp.true_target_pos_rightbase)
        true_ee_to_target = ObsTerm(func=teacher_mdp.true_ee_to_target_rightbase)
        inter_arm_min_distance = ObsTerm(
            func=teacher_mdp.inter_arm_min_distance,
            params={
                "left_asset_cfg": SceneEntityCfg("robot", body_names=_LEFT_COLLISION_LINKS),
                "right_asset_cfg": SceneEntityCfg("robot", body_names=_RIGHT_COLLISION_LINKS),
            },
        )
        left_q_norm = ObsTerm(
            func=teacher_mdp.left_q_norm,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class MetricsCfg(ObsGroup):
        """Logging only. `obs_groups` never points at this, so no network sees it."""

        v4a = ObsTerm(
            func=teacher_mdp.v4a_metrics,
            params={
                "left_asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"]),
                "right_asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"]),
                "left_action_name": "left_arm_action",
                "right_action_name": "right_arm_action",
            },
        )
        v5r = ObsTerm(
            func=teacher_mdp.v5r_diagnostics,
            params={
                "left_asset_cfg": SceneEntityCfg("robot", body_names=_LEFT_COLLISION_LINKS),
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # Declaration order IS execution order. `estimate` must precede `policy`.
    estimate: EstimateCfg = EstimateCfg()
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    metrics: MetricsCfg = MetricsCfg()


@configclass
class EventCfg:
    reset_right_joints = EventTerm(
        func=reach_mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"]),
        },
    )
    # The LEFT arm is NOT reset by scale: its posture anchor is drawn uniformly over the
    # 0.9 envelope by ExogenousLeftArmAction.reset, which is a strictly wider and
    # deployment-legal distribution. Scaling the default here as well would bias it back
    # toward Q_DEFAULT_LEFT, which is exactly what §5.7 forbids.


@configclass
class RewardsCfg:
    """§5.4. Weights are per-second rates (§2.3, verified at reward_manager.py:149)."""

    # -- TASK: v3's funnel, exactly. Privileged (true target), never the estimate.
    right_ee_position_tracking = RewTerm(
        func=reach_mdp.position_command_error_tanh,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["right_link6"]),
            "std": 0.3,
            "command_name": "right_ee_pose",
        },
    )
    right_ee_position_tracking_fine = RewTerm(
        func=reach_mdp.position_command_error_tanh,
        weight=3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["right_link6"]),
            "std": 0.1,
            "command_name": "right_ee_pose",
        },
    )
    right_ee_position_tracking_ultra = RewTerm(
        func=reach_mdp.position_command_error_tanh,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["right_link6"]),
            "std": 0.02,
            "command_name": "right_ee_pose",
        },
    )

    # -- SAFETY: privileged, absent from the actor's observation.
    inter_arm_collision_penalty = RewTerm(
        func=reach_mdp.inter_arm_collision_penalty,
        weight=-10.0,
        params={
            "left_asset_cfg": SceneEntityCfg("robot", body_names=_LEFT_COLLISION_LINKS),
            "right_asset_cfg": SceneEntityCfg("robot", body_names=_RIGHT_COLLISION_LINKS),
            "threshold": 0.05,
            "sharpness": 50.0,
        },
    )

    # -- REGULARISATION
    action_l2 = RewTerm(func=reach_mdp.action_l2, weight=-0.01)
    action_rate_l2 = RewTerm(func=reach_mdp.action_rate_l2, weight=-0.01)
    command_lead = RewTerm(
        func=teacher_mdp.command_lead,
        weight=-1.0,
        params={
            "action_name": "right_arm_action",
            "hinge_rad": 0.10,
            "asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"]),
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=reach_mdp.time_out, time_out=True)


@configclass
class DualPiperV5REnvCfg(ManagerBasedRLEnvCfg):
    scene: V5RSceneCfg = V5RSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2                 # 30 Hz policy == POLICY_DT at deploy
        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation
        self.episode_length_s = 36.0        # 3 targets at 12 s
        self.viewer.eye = (3.5, 3.5, 3.5)

        # deepcopy, NOT .replace() alone: `actuators` is a dict of shared mutable cfg
        # objects on the module-level DUAL_PIPER_CFG, so writing velocity_limit_sim
        # through a shallow copy would silently change v3's and v4a's envs too.
        robot_cfg = copy.deepcopy(DUAL_PIPER_CFG).replace(prim_path="{ENV_REGEX_NS}/Robot")
        joint_pos = dict(robot_cfg.init_state.joint_pos)
        joint_pos["left_joint1"] = -1.0     # Q_DEFAULT_LEFT; only the RESET pose, and the
                                            # exogenous term immediately re-anchors it
        robot_cfg = robot_cfg.replace(
            init_state=robot_cfg.init_state.replace(joint_pos=joint_pos)
        )
        # §5.3: the 10x sim-to-real plant gap, closed at the actuator as a backstop so the
        # arm stays legal even if the D2 emulator is ever bypassed.
        robot_cfg.actuators["right_arm"].velocity_limit_sim = 0.15
        # RIGHT ARM ONLY, and the left arm is deliberately LEFT AT 1.5 -- measured, not
        # assumed. Clamping the left actuator to 0.15 as well looks right (the deployed
        # left arm is clamped by the same bridge) and is actively harmful in sim: it made
        # `left_joint4` creep STEADILY THROUGH ITS HARD LIMIT, 1.58 rad past it by step 200
        # in 14/64 envs, with the PD error growing to 2.03 rad unbounded. A low
        # `velocity_limit_sim` on an implicit actuator cannot generate the corrective
        # velocity a joint-limit violation needs, so the limit stops being enforced. At 1.5
        # the same postures hold to within 13.7 mrad of the soft envelope.
        #
        # The left arm's rate legality is therefore enforced where it is real -- on the
        # COMMAND, by the sources' own 0.005 rad/step limiter -- and the measured rate is
        # reported rather than clamped. See v5r_dry_run.py.
        self.scene.robot = robot_cfg

        self.commands.right_ee_pose.body_name = "right_link6"
        self.commands.right_ee_pose.goal_pose_visualizer_cfg = ORANGE_SPHERE_VIS_CFG


@configclass
class DualPiperV5REnvCfg_PLAY(DualPiperV5REnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class DualPiperV5RA05EnvCfg(DualPiperV5REnvCfg):
    """STAGE 1b — the single-variable `action_l2` sweep. **One weight changes, nothing else.**

    Stage 1 passed its headline gate (metric 3, worst case 0.9956) but failed metrics 4
    and 5: the policy pins `right_joint5` at |a| ~= 1.0 (RMS 0.998) and lets the null DOF
    `right_joint6` drift to |a| = 0.28, when D1 measured that the ENTIRE target box needs
    at most |a| = 0.636. The Stage 1 hand-back attributes this to sizing: at −0.01,
    `action_l2` cost 0.30% of the +4.90/s task funnel — §5.4 sized it for "< 1% with ~4x
    headroom" and hit that exactly, which is the defect rather than the compliance.

    −0.05 is the TOP OF §5.4's OWN PRE-REGISTERED RANGE (−0.005 … −0.05), a 5x increase
    that still costs only ~1.5% of the task reward. It is not a new hyperparameter.

    Deliberately a SUBCLASS. `action_l2.weight` is the only field that differs, and
    `scripts/analysis/v5r_a05_config_diff.py` asserts that against the parent by walking
    both config trees — the single-variable claim is checked, not asserted.

    NOT TOUCHED, per the task brief: `command_lead` (still −1.0 at a 0.10 rad hinge),
    `action_rate_l2` (−0.01), every task and safety weight, the plant, the action space,
    the observation, and all metrics code.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_l2.weight = -0.05


@configclass
class DualPiperV5RCWeightEnvCfg(DualPiperV5REnvCfg):
    """STAGE 1c-weight — `command_lead` weight −1.0 -> −5.0. Hinge UNCHANGED at 0.10 rad.

    `action_l2` stays at Stage 1's −0.01: Stage 1b falsified −0.05 (5x price bought a
    3.8% reduction in Σa², and the effort removed from j4 was REDISTRIBUTED onto the null
    DOF j6 rather than reduced), so that change is not carried forward.

    Rationale. At −1.0 `command_lead` cost 5.6% of the +4.90/s task funnel while its
    hinge was exceeded on 99.6% of steps — a permanent tax rather than the rare-event
    brake §5.4 designed. This asks whether it is simply underpriced. §5.4's stated range
    is −0.5 … −2.0, so −5.0 is DELIBERATELY OUTSIDE it: inside the range the term is
    already known not to bind, and the point is to find out whether price alone can move
    the behaviour at all.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.command_lead.weight = -5.0


@configclass
class DualPiperV5RCHingeEnvCfg(DualPiperV5REnvCfg):
    """STAGE 1c-hinge — `command_lead` hinge 0.10 -> 0.04 rad. Weight UNCHANGED at −1.0.

    `action_l2` stays at Stage 1's −0.01, as above.

    Rationale. The bridge saturates at `qdot_max / K_BRIDGE = 0.03` rad, past which extra
    lead buys NO additional speed and only guarantees overshoot. §5.4 put the hinge at
    0.10 = 3.3x that, arguing "every legitimate full-speed motion costs exactly zero".
    Measured, the policy sits at a settled p95 lead of 0.31-0.34 rad, so the hinge is
    3x exceeded in the settled phase and the zero-cost region is where the pathology
    lives. 0.04 places the hinge just above where saturation actually begins, which is
    the quantity the term was meant to cap.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.command_lead.params["hinge_rad"] = 0.04


@configclass
class DualPiperV5RProbeEnvCfg(DualPiperV5REnvCfg):
    """STAGE 1d — Stage 1 baseline **plus a logging-only probe**. MEASUREMENT ONLY.

    The reward, action space, plant, observation groups the networks see, and every
    weight are Stage 1's, untouched. The ONLY change is one extra term in the `metrics`
    observation group, which `obs_groups` never references and which returns a zero
    scalar. It draws no random numbers, so it cannot shift the RNG stream.

    That non-perturbation is VERIFIED, not asserted: this run must reproduce Stage 1
    seed 0's iteration-100 block exactly (reward 52.17, ee_error_true 0.1074). If it does
    not, the probe is not passive and the measurement is invalid --
    `scripts/analysis/v5r_1d_verify_identical.py` checks precisely that.
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.metrics.j5_probe = ObsTerm(
            func=teacher_mdp.j5_action_probe,
            params={"action_name": "right_arm_action", "joint_name": "right_joint5"},
        )


@configclass
class DualPiperV5RJ5ClipEnvCfg(DualPiperV5RProbeEnvCfg):
    """STAGE 1e — Stage 1 baseline with `|a_j5| <= 0.7`. DIAGNOSTIC, not a fix.

    Inherits the Stage 1d probe so the j5 trace is logged for this run too, on the same
    footing as the baseline it is compared against. Every reward weight, the plant, the
    observation, the PPO settings and the other five joints are Stage 1's, untouched.

    The action term is swapped for the subclass that narrows ONE column. Swapping the
    term (rather than adding a reward) is what makes this a clean test of the question
    "is the gentle solution capable of the task", instead of another pricing experiment:
    the constrained policy cannot choose saturation at any price.
    """

    def __post_init__(self):
        super().__post_init__()
        old = self.actions.right_arm_action
        self.actions.right_arm_action = J5ClippedNormalisedJointPositionActionCfg(
            asset_name=old.asset_name,
            joint_names=old.joint_names,
            integrate_from=old.integrate_from,
            clip_action=old.clip_action,
            clipped_joint_name="right_joint5",
            clipped_joint_limit=0.7,
        )


@configclass
class DualPiperV5RPostureEnvCfg(DualPiperV5RJ5ClipEnvCfg):
    """STAGE 1f — Stage 1e plus a PER-JOINT posture penalty on j5 and j6 only.

    Base is 1e (the `|a_j5| <= 0.7` clip retained): Stage 1e measured that basin at
    parity with the saturated policy (+2.3% reward, same accuracy), so there is no reason
    to remove a working constraint while testing an unrelated term.

    WEIGHT = -0.025, and the arithmetic is stated rather than tuned:
        target share  = `action_l2`'s OWN measured share in Stage 1 = 0.30% of the task
                        funnel, which is +4.90/s  ->  0.0147/s of penalty
        typical value = Sum q_norm^2 over {j5, j6} at 1e's converged posture
                        = 0.700^2 + 0.333^2 = 0.601
        w             = 0.0147 / 0.601 = 0.0245  ->  **-0.025**
        check         : 0.025 x 0.601 = 0.0150/s = 0.31% of the task funnel
    Sized to match what `action_l2` actually cost, so the term gets the same budget a
    magnitude penalty had -- and any difference in outcome is attributable to per-joint
    IDENTITY rather than to spending more.

    ONLY j5 AND j6. j1-j4 carry task-relevant motion (D1's IK needs j1 in [0, 0.709],
    j2 in [1.123, 1.971], j3 in [-1.796, -0.635], j4 in [-0.598, 0]) and must not be
    pulled toward any particular value.

    NOT TOUCHED, per the brief: `action_l2` (-0.01), `command_lead` (-1.0 / 0.10 rad),
    `action_rate_l2`, `entropy_coef`, `init_noise_std`, and every task and safety weight.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_posture_l2 = RewTerm(
            func=teacher_mdp.joint_posture_l2,
            weight=-0.025,
            params={
                "action_name": "right_arm_action",
                "joint_names": ("right_joint5", "right_joint6"),
            },
        )


#: THE STANDARD v5-R REACHER CONFIG, adopted 2026-08-25 (Stage 1g).
#:
#: `|a_j5| <= 0.7` is NOT provisional. The evidence, measured with the same definition
#: `tools/check_traj_margin.py` uses for the deployed stack (margin to the nearer
#: 0.9-envelope wall, PINNED below 0.01 rad):
#:
#:     traj_v3.npz  (recorded)                        44.1% of steps pinned
#:     traj_v5.npz  (recorded -- THE HARDWARE FAILURE) 77.7%
#:     v5-R unconstrained                             89.5%   <-- WORSE than v5
#:     v5-R with |a_j5| <= 0.7                          0.2%   (0.15-0.21% over 2 seeds)
#:
#: The unconstrained reacher sits on the CBF barrier MORE than the trajectory that
#: produced the v3 hardware failure, because j5 at |a| = 0.998 leaves a margin of
#: s*(1-|a|) = 1.098 * 0.002 = 0.0022 rad. The clip leaves 0.329 rad, 33x the pinned
#: threshold. Stage 1e separately measured the constrained policy at PARITY on the task
#: (+2.3% reward, settled error 1.77 cm vs 1.91 cm), so the constraint costs nothing.
#:
#: The historical ids stay pointed at the historical configs so every prior stage remains
#: reproducible; this alias is what new work should use.
DualPiperV5RStandardEnvCfg = DualPiperV5RJ5ClipEnvCfg
