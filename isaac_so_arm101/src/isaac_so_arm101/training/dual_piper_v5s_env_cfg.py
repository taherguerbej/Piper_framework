"""STAGE 3 — `v5-S`, the searcher. LEFT arm only, on the D1 action space and D2 plant.

`STAGE0_MODULAR_SPEC_2026-08-24.md` §6, and the mirror image of `dual_piper_v5r_env_cfg`:
the roles of the two arms swap. The LEFT arm is trained to keep the target in the wrist
camera's view; the RIGHT arm is an exogenous disturbance that owns no policy output.

    ACTION   6-D, D1 normalised: q_des = c + s·clip(a, ±1) over the 0.9 envelope
    PLANT    D2 bridge emulator, integrate_from="command", K=5.0, qdot_max=0.15
    RIGHT    exogenous, randomised REACH TARGETS, anchor randomised over the 0.9 envelope
    TARGET   v5-R's `right_ee_pose` command box, unchanged, resampled every 12 s
    ACTOR    23-D · CRITIC 29-D (asymmetric, obs_groups)

THE ONE PRE-REGISTERED GATE
---------------------------
Fraction of time the target is in view (the existing 55° cone) under RANDOMISED right-arm
motion, divided by the same fraction with the right arm STATIC. **Bar ≥ 0.95.** This is
P0.2 inverted: the decoupling has to hold in both directions. `scripts/rsl_rl/eval_v5s.py`
computes it as a PAIRED comparison -- `ExogenousRightArmAction.reseed` makes both
conditions draw the same posture anchors, so the ratio isolates right-arm MOTION from
right-arm POSTURE.

WHAT IS DELIBERATELY NOT HERE, and why
--------------------------------------
* **No world-frame target position and no `left_camera_frame_pose` in ANY group the actor
  reads.** §6.1's immunity argument: the actor's target input is a camera-frame BEARING,
  so at deployment it comes from the real camera and the policy self-corrects for whatever
  `T_link6_cam` turns out to be. Either of those terms would compose `T_base_cam`, import
  the unmeasured hand-eye error and the open 5.8% `fx` defect into the policy input, and
  destroy that immunity **for zero information** -- camera pose is a pure FK function of
  `left_q_norm`, which the actor already has. This is a prohibition, not a preference.
* **No perception dropout / staleness / confidence.** The target is privileged today
  (`camera_target_geometry` reads the true command). Adding partial observability without
  §6.2's track-after-loss memory feature would make the problem harder than the spec says,
  for no gain against this stage's one gate. `dual_piper_v5s_obs`'s docstring records it.
* **No j5 clip on the left arm.** v5-R measured that pathology on the RIGHT arm; the brief
  forbids pre-emptive posture tuning on an arm where it has not been measured. The pinned
  fraction is LOGGED (`Metrics/v5s/frac_pinned_on_envelope`) so it stays visible.
* **No metric table.** One gate, plus sanity numbers.
"""

from __future__ import annotations

import copy

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaac_so_arm101.tasks.reach.mdp as reach_mdp
import isaac_so_arm101.training.mdp as teacher_mdp
from isaac_so_arm101.robots import DUAL_PIPER_CFG
from isaac_so_arm101.teacher_compat.left_arm_sources import (
    DEPLOY_RATE_LIMIT_RAD_PER_STEP,
)
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    ORANGE_SPHERE_VIS_CFG,
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaac_so_arm101.training.dual_piper_v5r_env_cfg import CommandsCfg, V5RSceneCfg
from isaac_so_arm101.training.mdp.dual_piper_normalised_action import (
    NormalisedJointPositionActionCfg,
)
from isaac_so_arm101.training.mdp.dual_piper_right_exogenous_action import (
    ExogenousRightArmActionCfg,
)

_LEFT_COLLISION_LINKS = ["left_link3", "left_link4", "left_link5", "left_link6"]
_RIGHT_COLLISION_LINKS = ["right_link3", "right_link4", "right_link5", "right_link6"]

#: The optical frame, written ONCE and splatted into every term that needs it. Every
#: consumer -- the two observation terms, the three shaping rewards, the metric -- must
#: use the SAME camera, or "where the camera points" means different things in the reward
#: and in the gate. Reconciled with the URDF chain on 2026-08-14 to 0.0026 mm / 0.00035°.
_CAM = {
    "body_name": "left_link6",
    "offset_pos": ZED_OPTICAL_OFFSET_POS,
    "offset_quat": ZED_OPTICAL_OFFSET_QUAT,
    "command_name": "right_ee_pose",
}

#: The exogenous right arm slews 1.5x faster than the 0.15 rad/s deployment clamp.
#:
#: STATED AS A DEVIATION, because it is one: 0.0075 rad/step = 0.225 rad/s is faster than
#: any right arm the deployed bridge can produce, so the disturbance the searcher is
#: trained and gated against is STRICTLY HARDER than the real one. That is the safe
#: direction -- a policy that holds the target under a 1.5x disturbance holds it under a
#: 1.0x one -- and it does not affect the gate's validity, which is a RATIO of two
#: conditions that share this rate. It does mean the gate is conservative rather than
#: exactly deployment-faithful.
RIGHT_SLEW_SCALE = 1.5
RIGHT_MAX_STEP_RAD = RIGHT_SLEW_SCALE * DEPLOY_RATE_LIMIT_RAD_PER_STEP


@configclass
class ActionsCfg:
    """Declaration order fixes the action-vector layout.

    `right_arm_action` is 0-D (`ExogenousRightArmAction.action_dim == 0`), so the policy's
    6 outputs are the LEFT arm's and nothing else -- `ActionManager.process_actions`
    slices `action[:, idx : idx + term.action_dim]` and the exogenous term consumes an
    empty slice. Exactly the arrangement v5-R used, with the arms swapped.
    """

    right_arm_action = ExogenousRightArmActionCfg(
        asset_name="robot", max_step_rad=RIGHT_MAX_STEP_RAD
    )
    left_arm_action = NormalisedJointPositionActionCfg(
        asset_name="robot",
        joint_names=["left_joint.*"],
        integrate_from="command",
        clip_action=1.0,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """23-D. Every term is computable at deployment from encoders, FK and the camera.

        Terms 4 and 5 are the target's DIRECTION and RANGE in the optical frame. That is
        "true target position + camera pose", already fused into the only quantity the
        pointing task is a function of -- and fused in the one frame that makes the policy
        immune to hand-eye error. See the module docstring's prohibition.
        """

        left_q_norm = ObsTerm(
            func=teacher_mdp.left_q_norm,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
        )
        left_qdot_norm = ObsTerm(
            func=teacher_mdp.left_qdot_norm,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
        )
        left_last_action = ObsTerm(
            func=reach_mdp.last_action, params={"action_name": "left_arm_action"}
        )
        target_bearing_cam = ObsTerm(func=teacher_mdp.target_bearing_cam, params=dict(_CAM))
        target_range_norm = ObsTerm(func=teacher_mdp.target_range_norm, params=dict(_CAM))
        # UNLIKE v5-R, this IS an actor term. There the trained arm reached into a box the
        # exogenous arm rarely occupied; here the trained arm sweeps 0.1-0.5 m of camera
        # translation per radian through the workspace the other arm is moving in, so
        # clearance is something the searcher must be able to act on rather than only be
        # graded on. It is measurable at deployment from the two encoder sets and FK.
        inter_arm_min_distance = ObsTerm(
            func=teacher_mdp.inter_arm_min_distance,
            params={
                "left_asset_cfg": SceneEntityCfg("robot", body_names=_LEFT_COLLISION_LINKS),
                "right_asset_cfg": SceneEntityCfg("robot", body_names=_RIGHT_COLLISION_LINKS),
            },
        )

        def __post_init__(self):
            # Unoise(±0.01) on terms 1 and 2 ONLY (sensor noise), exactly as §5.1 does for
            # the reacher. Terms 4-6 are privileged geometry with no error model yet;
            # noise on them would be inventing one.
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """6-D privileged supplement. Discarded at deployment.

        **`right_q_norm` is CRITIC-ONLY, and that is the entire point of the exercise.**
        The right arm is an exogenous disturbance during training; the critic may
        attribute reward variance to it, the actor may not see it. That asymmetry is the
        mechanism P0.2 spent its whole budget isolating, in the other direction.
        """

        right_q_norm = ObsTerm(
            func=teacher_mdp.right_q_norm,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class MetricsCfg(ObsGroup):
        """Logging only. `obs_groups` never points at this, so no network sees it."""

        v5s = ObsTerm(
            func=teacher_mdp.v5s_diagnostics,
            params={
                **_CAM,
                "left_asset_cfg": SceneEntityCfg("robot", body_names=_LEFT_COLLISION_LINKS),
                "right_asset_cfg": SceneEntityCfg("robot", body_names=_RIGHT_COLLISION_LINKS),
                "action_name": "left_arm_action",
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    metrics: MetricsCfg = MetricsCfg()


@configclass
class EventCfg:
    reset_left_joints = EventTerm(
        func=reach_mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"]),
        },
    )
    # The RIGHT arm is NOT reset by scale: its posture anchor is drawn uniformly over the
    # 0.9 envelope (ground-clearance screened) by ExogenousRightArmAction.reset, which is
    # a strictly wider and deployment-legal distribution. Mirrors v5-R exactly.


@configclass
class RewardsCfg:
    """§6.4. Weights are per-second rates (§2.3, verified at reward_manager.py:149).

    TASK FUNNEL = +4.0/s (1.0 coarse + 2.0 fine + 1.0 cone), against v5-R's +4.9/s, so
    the regularisation weights carried over from v5-R cost a comparable RELATIVE share
    without being re-derived. Nothing here is retuned pre-emptively.
    """

    # -- TASK. Privileged (true target); no perception estimate exists for this stage.
    camera_align_coarse = RewTerm(
        func=teacher_mdp.camera_align_coarse, weight=1.0, params=dict(_CAM)
    )
    camera_align_fine = RewTerm(
        func=teacher_mdp.camera_align_fine, weight=2.0, params=dict(_CAM)
    )
    # v3's cone, REUSED AS-IS -- the pre-registered in-view definition and the gate's
    # numerator, kept in the reward so the thing being measured is also being optimised.
    # Its zero-gradient tail outside 55° is what `camera_align_coarse` exists to cover.
    left_camera_pointing_cone = RewTerm(
        func=teacher_mdp.left_camera_pointing_cone,
        weight=1.0,
        params={**_CAM, "half_fov_deg": teacher_mdp.POINTING_CONE_HALF_FOV_DEG},
    )

    # -- SAFETY.
    #
    # THRESHOLD 0.12, not v5-R's 0.05. These are link ORIGIN distances, and §6.4 records
    # that at 0.05 m between origins the links have already interpenetrated. v5-R could
    # live with that because its trained arm reached into a box the other arm rarely
    # entered; the searcher sweeps the camera through the shared workspace by design, so
    # the penalty has to start before contact rather than after it.
    inter_arm_collision_penalty = RewTerm(
        func=reach_mdp.inter_arm_collision_penalty,
        weight=-10.0,
        params={
            "left_asset_cfg": SceneEntityCfg("robot", body_names=_LEFT_COLLISION_LINKS),
            "right_asset_cfg": SceneEntityCfg("robot", body_names=_RIGHT_COLLISION_LINKS),
            "threshold": 0.12,
            "sharpness": 50.0,
        },
    )

    # -- REGULARISATION. v5-R's STARTING weights, verbatim. Not re-derived, not retuned.
    action_l2 = RewTerm(func=reach_mdp.action_l2, weight=-0.01)
    action_rate_l2 = RewTerm(func=reach_mdp.action_rate_l2, weight=-0.01)
    # Retained at v5-R parity. It does NOT slow the searcher: the bridge saturates at
    # `qdot_max / K_BRIDGE` = 0.03 rad of lead, so lead past the 0.10 rad hinge buys no
    # additional speed and only guarantees overshoot on arrival.
    command_lead = RewTerm(
        func=teacher_mdp.command_lead,
        weight=-1.0,
        params={
            "action_name": "left_arm_action",
            "hinge_rad": 0.10,
            "asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"]),
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=reach_mdp.time_out, time_out=True)


@configclass
class DualPiperV5SEnvCfg(ManagerBasedRLEnvCfg):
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
        # through a shallow copy would silently change v3's, v4a's and v5-R's envs too.
        robot_cfg = copy.deepcopy(DUAL_PIPER_CFG).replace(prim_path="{ENV_REGEX_NS}/Robot")

        # §5.3's 10x sim-to-real plant gap, closed at the actuator as a backstop on the
        # TRAINED arm so it stays legal even if the D2 emulator is ever bypassed.
        robot_cfg.actuators["left_arm"].velocity_limit_sim = 0.15
        # The EXOGENOUS arm is deliberately LEFT AT 1.5 -- roles swapped from v5-R, same
        # measured reason. Clamping the exogenous actuator to 0.15 looks right (the
        # deployed arm is clamped by the same bridge) and is actively harmful in sim: it
        # made `joint4` creep STEADILY THROUGH ITS HARD LIMIT, 1.58 rad past it by step
        # 200 in 14/64 envs, with the PD error growing unbounded. A low velocity_limit_sim
        # on an implicit actuator cannot generate the corrective velocity a joint-limit
        # violation needs, so the limit stops being enforced. The exogenous arm's rate
        # legality is enforced where it is real -- on the COMMAND, by this term's own
        # per-step limiter.
        self.scene.robot = robot_cfg

        self.commands.right_ee_pose.body_name = "right_link6"
        self.commands.right_ee_pose.goal_pose_visualizer_cfg = ORANGE_SPHERE_VIS_CFG


@configclass
class DualPiperV5SEnvCfg_PLAY(DualPiperV5SEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class DualPiperV5SVel15EnvCfg(DualPiperV5SEnvCfg):
    """STAGE 3f — `velocity_limit_sim` on the LEFT (trained) arm, 0.15 -> 1.5. DIAGNOSTIC.

    **One field changes. Nothing else.** The D2 bridge, D1's clip, every reward weight, the
    observation, the exogenous right arm and the PPO settings are the baseline's.

    WHY, and why the baseline's value was a mistake of MECHANISM, not of value
    -------------------------------------------------------------------------
    The baseline copied `velocity_limit_sim = 0.15` from v5-R **by role** -- "this is the
    trained arm, the trained arm gets the deployment clamp as an actuator backstop". That
    reasoning is incomplete, and Stage 1g had already recorded why: a low
    `velocity_limit_sim` on an IMPLICIT actuator **cannot generate the corrective velocity
    a joint-limit violation needs, so the limit stops being enforced.** v5-R measured
    exactly that on its own exogenous arm (`left_joint4` creeping 1.58 rad through its HARD
    limit, PD error growing unbounded) and deliberately left that arm at 1.5.

    v5-R's TRAINED arm survived 0.15 because nothing pushed it: its exogenous partner
    rarely entered its target box. **v5-S's trained arm is pushed by design.** It sweeps
    the camera through the shared workspace, and Stage 3e measured `min_inter_arm_dist`
    never leaving ~0.058 m for an entire 1500-iteration run -- below the 0.12 m penalty
    threshold and near the 0.05 m interpenetration point. Continuous near-contact is the
    OPERATING REGIME here, not a tail event, so the condition Stage 1g describes is met
    continuously rather than never.

    Consistent with that, Stage 3e measured `envelope_margin_min_rad` at -1 to -6 rad for
    the whole run: the trained arm sitting MULTIPLE RADIANS outside its 0.9 soft envelope,
    which D1's clip makes impossible for the COMMAND to request. Something is pushing the
    arm out and it is not coming back.

    RATE LEGALITY IS NOT LOST BY THIS CHANGE. It is enforced where it is real -- on the
    COMMAND, by the D2 bridge's own `qdot_max` clamp, which is untouched here. Stage 1g §3
    is explicit that the plant's velocity legality never rested on the DOF limit anyway:
    it rests on the PD gains and the anti-windup lead cap. The actuator limit was only ever
    a backstop, and Stage 1g measured it being violated 3x regardless.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators["left_arm"].velocity_limit_sim = 1.5


#: THE STANDARD v5-S SEARCHER CHECKPOINT, adopted 2026-08-29 (Stage 3h).
#:
#: Train it with task id `Isaac-Dual-Piper-Search-v5S-standard` (400 iterations, seed 0,
#: 4096 envs); evaluate it with `scripts/rsl_rl/eval_v5s.py`, defaults unchanged.
#:
#: The env config below is NOT modified by the adoption -- unlike v5-R, whose standard was
#: a reward change, v5-S's standard is a TRAINING LENGTH. See
#: `DualPiperV5SStandardPPORunnerCfg` for the 400 and the evidence behind it.
#:
#: Evidence, from `HANDOFF_stage3g_v5s_competent_2026-08-29.md` (held-out seed 12345,
#: 512 envs x 1050 steps, 3.0 s settle):
#:
#:     gate = in_view_frac(moving) / in_view_frac(static)   bar >= 0.95
#:         @399   0.8081 / 0.7786 = 1.0379   PASS
#:         @1499  0.4135 / 0.4495 = 0.9199   FAIL   (Stage 3e, the collapsed checkpoint)
#:
#: Reproducible rather than merely archived: training is bit-deterministic at seed 0 on
#: this rig, so a fresh 400-iteration run reproduces this checkpoint exactly.
#:
#: KNOWN OPEN ITEMS -- all four deliberately DEFERRED, none blocking adoption. The full
#: statement is in `HANDOFF_stage3h_v5s_standard_2026-08-29.md` §3:
#:   1. `left_joint2` saturated at RMS|a| ~0.998 (same pathology class as v5-R's j5).
#:   2. Continuous near-contact regime, `min_inter_arm_dist` ~0.06 m; the anchor-sampler
#:      inter-arm screening is still the candidate fix and is still not done.
#:   3. `frac_pinned_on_envelope` metric split (Stage 3f) not yet applied to these numbers.
#:   4. The training collapse (0.7613 @377 -> 0.3150 @1499). **Not a property of this
#:      checkpoint** -- it is a STABILITY question about the training setup, and it must be
#:      understood before this policy is fine-tuned further or this setup is reused for a
#:      later module.
V5S_STANDARD_CHECKPOINT = "logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt"

#: Training length that defines the standard searcher. Kept beside the checkpoint so the
#: two cannot drift apart; `DualPiperV5SStandardPPORunnerCfg.max_iterations` must match.
V5S_STANDARD_MAX_ITERATIONS = 400
