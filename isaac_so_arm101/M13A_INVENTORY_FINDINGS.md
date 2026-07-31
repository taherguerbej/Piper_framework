# M1.3a Inventory: Existing Grasp/Lift Assets

Read-only inventory for M1.3a (dual-Piper cube grasp+lift, right/task arm, estimated-pose
observations). Repo: `/mnt/data/isaac_so_arm101`. IsaacLab editable install resolves to
`/mnt/data/IsaacLab-v2.3.0/source/isaaclab_tasks/` (confirmed via `.venv` editable-install
shims — not real source, just finder `.pth` files).

**Headline finding:** the repo already has a complete, trained single-arm Piper lift-cube
task (`Isaac-Piper-Lift-Cube-v0`), forked from IsaacLab's generic Franka lift task. But its
gripper action is currently broken (references joint names that don't exist in the
committed URDF), and the dual-Piper robot has **no gripper DOF at all** — both fingers are
fixed joints. This is the single biggest gap for M1.3a.

---

## 1. Lift/grasp/pick task modules

**Repo** — `src/isaac_so_arm101/tasks/lift/__init__.py`, all `ManagerBasedRLEnv` (manager-based):

| gym id | env cfg class | file | robot | verdict |
|---|---|---|---|---|
| `Isaac-SO-ARM100-Lift-Cube-v0` / `-Play-v0` | `SoArm100LiftCubeEnvCfg` / `_PLAY` | `joint_pos_env_cfg.py` | SO-ARM100 | adapt (wrong robot) |
| `Isaac-SO-ARM101-Lift-Cube-v0` / `-Play-v0` | `SoArm101LiftCubeEnvCfg` / `_PLAY` | `joint_pos_env_cfg.py` | SO-ARM101 | adapt (wrong robot) |
| `Isaac-Piper-Lift-Cube-v0` / `-Play-v0` | `PiperLiftCubeEnvCfg` / `_PLAY` | `piper_joint_pos_env_cfg.py` | single Piper | **adapt — closest analog** |
| `Isaac-Nero-Lift-Cube-v0` | `NeroLiftCubeEnvCfg` | `nero_joint_pos_env_cfg.py` | Nero | adapt (wrong robot) |

Base classes: `LiftEnvCfg` in `src/isaac_so_arm101/tasks/lift/lift_env_cfg.py` (used by
SO-ARM100/101/Nero) and a **duplicated** `LiftEnvCfg` in
`src/isaac_so_arm101/tasks/lift/piper_lift_env_cfg.py` (Piper-only fork; diverges slightly:
command ranges `pos_x=(0.3,0.35)`, object reset range `x=(0.0,0.2)`, a roll/yaw
degrees-vs-radians bugfix comment).

**No lift/grasp/pick task exists for `dual_piper` anywhere in the repo.** `tasks/lift/` has
no `dual_piper_*` files; `training/` (the dual-arm stack) only has the v3 *reach* env.

**Training-log identification:** `logs/rsl_rl/lift/2026-06-11_12-54-08/params/{env,agent}.yaml`
→ `experiment_name: lift` (from `LiftCubePPORunnerCfg`,
`tasks/lift/agents/rsl_rl_ppo_cfg.py`), joint names `piper_finger_joint7/8` and
FrameTransformer target `link6` in `env.yaml` → **conclusively `Isaac-Piper-Lift-Cube-v0`**.
Recorded `asset_path` at that point:
`.../piper_description/urdf/piper_description_v100_realsense_camera_v2_dark.urdf` — this
file/subfolder **no longer exists** in the current tree (see §3).

**IsaacLab** — `/mnt/data/IsaacLab-v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/`:
`lift_env_cfg.py` (`LiftEnvCfg`, `ObjectTableSceneCfg`, `CommandsCfg`, `ActionsCfg`,
`ObservationsCfg`, `EventCfg`, `RewardsCfg`, `TerminationsCfg`, `CurriculumCfg` — the repo's
`lift_env_cfg.py` is a near-byte-identical fork of this), `mdp/{observations,rewards,terminations}.py`,
`config/franka/{joint_pos_env_cfg.py,ik_abs_env_cfg.py,ik_rel_env_cfg.py,agents/rsl_rl_ppo_cfg.py}`
registering `Isaac-Lift-Cube-Franka-v0`/`-Play-v0`/`-IK-Abs-v0`/`-IK-Rel-v0`,
`Isaac-Lift-Teddy-Bear-Franka-IK-Abs-v0` (all manager-based). **Verdict: reusable as
template only**, already adapted once by this repo.

Other IsaacLab Lift/Pick/Cabinet hits (less relevant, noted for completeness — verdict:
missing/not applicable to this arm):
- `manager_based/manipulation/pick_place/__init__.py`: `Isaac-PickPlace-GR1T2-Abs-v0`,
  `Isaac-PickPlace-GR1T2-WaistEnabled-Abs-v0`, `Isaac-PickPlace-G1-InspireFTP-Abs-v0` (humanoid, manager-based).
- `manager_based/locomanipulation/pick_place/__init__.py`:
  `Isaac-PickPlace-Locomanipulation-G1-Abs-v0`, `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-v0`.
- `direct/franka_cabinet/__init__.py`: `Isaac-Franka-Cabinet-Direct-v0` (direct-workflow).
- `manager_based/manipulation/dexsuite/config/kuka_allegro/__init__.py`:
  `Isaac-Dexsuite-Kuka-Allegro-Lift-v0`/`-Play-v0` (dexterous-hand lift, manager-based).

---

## 2. Object/rigid-body scene cfg for a graspable cube

`src/isaac_so_arm101/tasks/lift/piper_joint_pos_env_cfg.py` (`PiperLiftCubeEnvCfg.__post_init__`,
~lines 54-70) — **reusable as-is**:
```python
self.scene.object = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Object",
    init_state=RigidObjectCfg.InitialStateCfg(pos=[0.2, 0.0, 0.015], rot=[1, 0, 0, 0]),
    spawn=UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
        scale=(0.5, 0.5, 0.5),
        rigid_props=RigidBodyPropertiesCfg(
            solver_position_iteration_count=16, solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0, max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0, disable_gravity=False,
        ),
    ),
)
```
Same pattern (prim path `Object`) in `nero_joint_pos_env_cfg.py`, `joint_pos_env_cfg.py`
(SO-ARM, scale 0.5) and IsaacLab's Franka equivalent (scale 0.8, `pos=[0.5,0,0.055]`).
**No mass or physics-material override anywhere** — USD defaults only; no randomization
event exists in the repo (see §6).

**Pose reset randomization** — `EventCfg` in `piper_lift_env_cfg.py` (~lines 148-162,
identical in `lift_env_cfg.py`) — **reusable as-is**:
```python
reset_object_position = EventTerm(
    func=mdp.reset_root_state_uniform, mode="reset",
    params={"pose_range": {"x": (0.0, 0.2), "y": (-0.1, 0.2), "z": (0.0, 0.0)},
            "velocity_range": {}, "asset_cfg": SceneEntityCfg("object", body_names="Object")},
)
```
`mdp.reset_root_state_uniform` → `isaaclab.envs.mdp.events.reset_root_state_uniform`
(`/mnt/data/IsaacLab-v2.3.0/source/isaaclab/isaaclab/envs/mdp/events.py:1052`), re-exported
via `tasks/lift/mdp/__init__.py: from isaaclab.envs.mdp import *`. Signature:
`reset_root_state_uniform(env, env_ids, pose_range: dict[str,tuple], velocity_range: dict[str,tuple], asset_cfg=SceneEntityCfg("robot"))`.

---

## 3. Gripper action wiring

### Robot asset cfgs

**`DUAL_PIPER_CFG`** — `src/isaac_so_arm101/robots/dual_piper/dual_piper.py` — **MISSING gripper**:
actuators dict has only `"left_arm"` (`joint_names_expr=["left_joint.*"]`) and `"right_arm"`
(`joint_names_expr=["right_joint.*"]`) — confirmed via direct read, no gripper entry.
`dual_piper.urdf`'s finger joints `left/right_joint7`/`left/right_joint8` are all
`type="fixed"` (confirmed lines 260, 287, and mirrored on the right arm), and
`UrdfFileCfg(merge_fixed_joints=False)` is explicitly set, so they persist as inert fixed
links. **There is no functioning gripper DOF on the dual-arm robot at all.**
`init_state.joint_pos`: `left_joint1=-1.0, left_joint2=0.8, left_joint3=-1.2, left_joint4=0.0,
left_joint5=-0.6, left_joint6=0.0` (mirrored right, `right_joint1=0.0`). `right_arm` actuator:
`effort_limit_sim=25.0, velocity_limit_sim=1.5`,
`stiffness={j1:200,j2:170,j3:120,j4:80,j5:50,j6:20}`, `damping={j1:100,j2:60,j3:70,j4:24,j5:20,j6:10}`,
`soft_joint_pos_limit_factor=0.9`.

**`PIPER_CFG`** (single-arm) — `src/isaac_so_arm101/robots/piper_description/piper.py` —
**gripper action currently broken**: spawns `piper.urdf` (same dir), `merge_fixed_joints`
not set → defaults `True`, so `joint7`/`joint8` (both `type="fixed"`, confirmed lines 263,
290) are merged away and don't even exist in the articulation. Actuators dict has only
`"arm"` (`joint_names_expr=["joint.*"]`, `effort_limit_sim=25.0`, `velocity_limit_sim=1.5`,
per-joint stiffness/damping j1-6) — **no `"gripper"` actuator entry.** Joint limits (from
`piper.urdf`): j1 `[-2.618,2.618]` eff100 vel5; j2 `[0,3.14]`; j3 `[-2.967,0]`;
j4 `[-1.745,1.745]`; j5 `[-1.22,1.22]`; j6 `[-2.0944,2.0944]` vel3.

**Confirmed broken:** `piper_joint_pos_env_cfg.py` (`Isaac-Piper-Lift-Cube-v0`, lines 45-49)
still declares
```python
self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
    asset_name="robot", joint_names=["piper_finger_joint7", "piper_finger_joint8"],
    open_command_expr={"piper_finger_joint8": -0.05, "piper_finger_joint7": 0.05},
    close_command_expr={"piper_finger_joint8": -0.001, "piper_finger_joint7": 0.0},
)
```
but joint names `piper_finger_joint7/8` do not exist anywhere in the current
`PIPER_CFG`/`piper.urdf` (current fixed joints are named plainly `joint7`/`joint8`, and are
merged away besides). This action term will fail to resolve at env build.

**Historical working version, recoverable:** untracked `.bak` files exist —
`src/isaac_so_arm101/robots/piper_description/piper.py.bak`,
`src/isaac_so_arm101/tasks/lift/piper_lift_env_cfg.py.bak`,
`src/isaac_so_arm101/tasks/lift/__init__.py.bak` (confirmed present). The `.bak` piper.py
shows the actuator that produced the `logs/rsl_rl/lift/` runs:
```python
"gripper": ImplicitActuatorCfg(
    joint_names_expr=["piper_finger_joint7", "piper_finger_joint8"],
    effort_limit_sim=22, velocity_limit_sim=1.5, stiffness=800.0, damping=20.0,
)
```
against `asset_path=f"{TEMPLATE_ASSETS_DATA_DIR}/urdf/piper_description_v100_realsense_camera_v2_dark.urdf"`
— no longer present in this repo, but the identical file exists in a sibling checkout
(confirmed present): `/mnt/data/oscbf-piper-fork/oscbf/assets/piper_description_v100_realsense_camera_v2_dark.urdf`
(and `.../oscbf/assets/piper/...` variant). In that URDF, `piper_finger_joint7/8` are real
`type="prismatic"` joints driving links `piper_finger_7`/`piper_finger_8`. **This is the file
to restore/adapt if the historically-working actuated Piper gripper is wanted back.**

**Working reference patterns elsewhere in the repo** (for how to wire a 2-joint gripper once
finger DOFs exist):
- **SO-ARM100/101** — `src/isaac_so_arm101/robots/trs_so100/so_arm100.py`: single actuated
  `"gripper"` joint (one real revolute DOF, no mimic pair):
  `ImplicitActuatorCfg(joint_names_expr=["gripper"], effort_limit_sim=2.5, velocity_limit_sim=1.5, stiffness=60.0, damping=20.0)`;
  action: `BinaryJointPositionActionCfg(joint_names=["gripper"], open_command_expr={"gripper":0.5}, close_command_expr={"gripper":0.0})`.
- **Nero** — `src/isaac_so_arm101/robots/nero_description/nero.py`: `urdf/nero_gripper.urdf`
  has real `type="prismatic"` joints `gripper_joint1`/`gripper_joint2` — two
  *independently actuated* joints, no `<mimic>` tag anywhere. Actuator:
  `ImplicitActuatorCfg(joint_names_expr=["gripper_joint1","gripper_joint2"], effort_limit_sim=22, velocity_limit_sim=1.5, stiffness=800.0, damping=20.0)`
  — numerically identical to the recovered Piper `.bak` gripper actuator (the codebase's
  canonical 2-finger actuator pattern). Action:
  `BinaryJointPositionActionCfg(joint_names=["gripper_joint1","gripper_joint2"], open_command_expr={"gripper_joint2":-0.05,"gripper_joint1":0.05}, close_command_expr={"gripper_joint2":-0.001,"gripper_joint1":0.0})`.

**No mimic-joint handling exists anywhere** (`<mimic>` absent from every urdf/xacro in the
repo). Every two-finger gripper here is two independently-actuated joints driven by one
`BinaryJointPositionActionCfg` with a two-entry open/close dict, never true URDF mimic coupling.

**Dual-arm reach env confirms gripper is unwired there too:**
`training/dual_piper_teacher_env_cfg.py`'s `ActionsCfg` has only `left_arm_action`/
`right_arm_action` fields (`ActionTerm = MISSING`) — **no `gripper_action` field exists in
this class at all**; it must be added.

**Section 3 verdicts:**
- **MISSING, must build:** a gripper joint+actuator on `DUAL_PIPER_CFG`/`dual_piper.urdf`
  (currently fixed/non-existent DOF) — restore prismatic finger joints (mirrored both arms)
  using the oscbf-piper-fork URDF as a template, or regenerate xacro with actuated fingers.
- **Adapt:** copy the canonical gripper `ImplicitActuatorCfg` (`effort_limit_sim=22,
  velocity_limit_sim=1.5, stiffness=800, damping=20`, identical in Nero + recovered Piper
  `.bak`) onto the right arm's finger joints once they exist.
- **Reusable as-is:** the `BinaryJointPositionActionCfg` two-joint wiring pattern (correct
  joint names + a new `ActionsCfg.gripper_action` field on whatever dual-Piper lift
  `ActionsCfg` gets created).

---

## 4. MDP terms relevant to grasp/lift

**Repo** — `src/isaac_so_arm101/tasks/lift/mdp/`:
- `observations.py::object_position_in_robot_root_frame(env, robot_cfg=SceneEntityCfg("robot"), object_cfg=SceneEntityCfg("object")) -> Tensor` — reusable as-is.
- `rewards.py`:
  - `object_is_lifted(env, minimal_height: float, object_cfg=SceneEntityCfg("object")) -> Tensor` — reusable as-is.
  - `object_ee_distance(env, std: float, object_cfg=..., ee_frame_cfg=SceneEntityCfg("ee_frame")) -> Tensor` — tanh-kernel EE-object distance via `FrameTransformer`; adapt (retarget `ee_frame_cfg` to right arm).
  - `object_goal_distance(env, std, minimal_height, command_name, robot_cfg=..., object_cfg=...) -> Tensor` — adapt (retarget robot_cfg).
  - `object_ee_distance_and_lifted(env, std, minimal_height, object_cfg=..., ee_frame_cfg=...) -> Tensor` — repo-only combined reach+lift reward, not in IsaacLab generic; adapt.
- `terminations.py::object_reached_goal(env, command_name="object_pose", threshold=0.02, robot_cfg=..., object_cfg=...) -> Tensor` — adapt.
- `mdp/__init__.py` re-exports `isaaclab.envs.mdp.*` plus the three modules above, so
  `action_rate_l2`, `joint_vel_l2`, `time_out`, `root_height_below_minimum` (drop
  termination), `reset_scene_to_default`, `reset_root_state_uniform`,
  `modify_reward_weight` all come through this wildcard import — reusable as-is.

Concrete usage in `piper_lift_env_cfg.py`'s `RewardsCfg`/`TerminationsCfg` (all reusable-as-is patterns):
- `reaching_object = RewTerm(func=mdp.object_ee_distance, params={"std":0.05}, weight=1.0)`
- `lifting_object = RewTerm(func=mdp.object_is_lifted, params={"minimal_height":0.025}, weight=15.0)`
- `object_goal_tracking(_fine_grained)` (weights 16.0 / 5.0)
- `action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)`, curriculum-ramped to
  `-1e-1` over 10000 steps via `CurriculumTermCfg(func=mdp.modify_reward_weight, ...)`
- `joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, ...)`, also curriculum-ramped
- `object_dropping = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")})` — the drop termination.

**IsaacLab generic equivalents** — `isaaclab_tasks/manager_based/manipulation/lift/mdp/`:
`observations.py::object_position_in_robot_root_frame` (same signature, uses
`root_pos_w`/`root_quat_w` vs. repo's `root_state_w[:,:3]`/`[:,3:7]` — functionally
equivalent, minor API-vintage difference), `rewards.py::object_is_lifted`,
`object_ee_distance`, `object_goal_distance` (repo forked these verbatim) — template only,
already adapted once.

**IsaacLab core** — `isaaclab/isaaclab/envs/mdp/`:
- `terminations.py`: `time_out(env)`, `root_height_below_minimum(env, minimum_height, asset_cfg=SceneEntityCfg("robot"))`,
  `bad_orientation`, `joint_pos_out_of_limit(_manual_limit)`, `joint_vel_out_of_limit(_manual_limit)`,
  `joint_effort_out_of_limit`, **`illegal_contact(env, threshold, sensor_cfg)`** — contact-sensor
  termination, general grasp/contact candidate, **currently unused anywhere in the repo**
  (`activate_contact_sensors=False` on all Piper/Nero/dual-Piper URDFs) — missing, must build.
- `rewards.py`: `action_rate_l2`, `action_l2`, `joint_vel_l2/l1`, `joint_acc_l2`,
  `joint_torques_l2`, `joint_pos_limits`, `joint_vel_limits`, `applied_torque_limits`, and
  contact-based **`undesired_contacts(env, threshold, sensor_cfg)`**,
  **`desired_contacts(env, sensor_cfg, threshold=1.0)`**, **`contact_forces(env, threshold, sensor_cfg)`**
  — generic ContactSensor reward primitives usable for finger-object grasp detection once a
  `ContactSensor` + `activate_contact_sensors=True` is added to the dual-Piper URDF
  (**entirely missing from this repo's asset pipeline**).
- `events.py`: see §6.

**Duplicate/leftover noted:** `src/isaac_so_arm101/tasks/reach/mdp/terminations.py` contains
the identical `object_reached_goal` function (copy-paste leftover from the lift module,
present despite being lift-specific and unused by any reach task). `tasks/reach/mdp/rewards.py`
has generic `position_command_error`, `position_command_error_tanh`,
`orientation_command_error` — reusable as generic EE-to-target reward primitives (including
a grasp-approach reward).

**Verdict:** reach/lift EE-distance, height, drop, action-rate machinery is fully present
and directly reusable (needs a dual-arm-aware wrapper selecting the right-arm `ee_frame`/body).
**Grasp/contact detection via `ContactSensor` is completely absent as an implementation**
(contact sensors disabled on all current URDFs) — must be newly wired if a contact-based
grasp-success signal is wanted, using `illegal_contact`/`undesired_contacts`/`contact_forces`
as the template.

---

## 5. The repo's v3 dual-Piper reach env (base to extend)

- Env cfg: `src/isaac_so_arm101/training/dual_piper_teacher_env_cfg.py` (`DualPiperTeacherEnvCfg`)
  + `dual_piper_teacher_joint_pos_env_cfg.py` (`DualPiperTeacherJointPosEnvCfg`, `_PLAY`).
- MDP module: `src/isaac_so_arm101/training/mdp/dual_piper_teacher_obs.py`.
- Gym id: `Isaac-Dual-Piper-Teacher-Reach-v0` (+ `-Play-v0`), registered in
  `src/isaac_so_arm101/training/__init__.py`.
- `experiment_name = "dual_piper_reach_est_v3"` in `DualPiperTeacherPPORunnerCfg`,
  `src/isaac_so_arm101/training/agents/rsl_rl_ppo_cfg.py`.

**`estimated_target_position` full signature** (`dual_piper_teacher_obs.py`, class ~line 126,
`__call__` at line 197):
```python
class estimated_target_position(ManagerTermBase):
    STALENESS_CAP = 30.0

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        command_name: str = "right_ee_pose",
        body_name: str = "left_link6",
        offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        half_fov_deg: float = 55.0,
        noise_std: float = 0.01,
        bias_mag: float = 0.01,
        extra_dropout_prob: float = 0.0,
        ee_body_name: str = "right_link6",
    ) -> torch.Tensor:
```
Also implements `__init__(self, cfg, env)` (pre-acquisition box-center init) and
`reset(self, env_ids=None) -> dict[str, float]` (per-episode bias resample); registers
itself as `env.dp_target_estimator` so `estimated_ee_to_target(env, ee_body_name="right_link6", asset_cfg=SceneEntityCfg("robot"))`
and `estimate_staleness(env)` (plain functions, same file) can read
`env.dp_target_estimator.output_estimate`/`.output_staleness`. Also in this file:
`left_camera_pointing_cone(env, body_name, offset_pos, offset_quat, command_name="right_ee_pose", half_fov_deg=55.0, asset_cfg=SceneEntityCfg("robot"))`
reward, and helper `_optical_frame_world_pose`.

**Action space confirmed:** 12D = `left_arm_action` + `right_arm_action` only
(`JointPositionActionCfg` over `left_joint.*`/`right_joint.*`, scale 0.5/0.25) — **no
gripper_action field in this env's `ActionsCfg`** (see §3: this is the class to add a
`gripper_action` field to).

**Verdict:** correct base to extend for the dual-arm right-arm-targeting pattern, the
`estimated_target_position` observation term, and inter-arm-collision reward
(`reach_mdp.inter_arm_collision_penalty` from `tasks/reach/mdp/dual_piper_rewards.py`) — all
directly reusable. Zero lift/grasp reward or gripper machinery yet; must be merged in from
`tasks/lift/`.

---

## 6. Event/randomization utilities

**Repo-local** — only these EventTerms exist anywhere in the repo:
- `reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")` —
  `tasks/lift/{lift_env_cfg,piper_lift_env_cfg}.py`. Reusable as-is.
- `reset_object_position = EventTerm(func=mdp.reset_root_state_uniform, mode="reset", params={"pose_range": {...}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("object", body_names="Object")})` —
  same files (§2). Reusable as-is.
- `randomize_left_joint1` in `training/dual_piper_teacher_joint_pos_env_cfg.py` uses
  `isaaclab.envs.mdp.reset_joints_by_offset(env, env_ids, position_range, velocity_range, asset_cfg)`
  — joint-space (not object-pose) reset randomizer. Reusable as-is.
- `reset_robot_joints` in `training/dual_piper_teacher_env_cfg.py` uses
  `reach_mdp.reset_joints_by_scale` (i.e. `isaaclab.envs.mdp.events.reset_joints_by_scale`),
  `params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)}`. Reusable as-is.

**No physics-material/friction randomization and no mass randomization EventTerm exists
anywhere in the repo** (zero hits for `randomize_rigid_body_material`/
`randomize_rigid_body_mass`/`physics_material` outside static Hydra log dumps of default
USD material). **Clean gap — missing, must build from the IsaacLab generics below.**

**IsaacLab generic** — `isaaclab/isaaclab/envs/mdp/events.py`:
- `class randomize_rigid_body_material(ManagerTermBase)` (line 150) —
  `__call__(self, env, env_ids, static_friction_range: tuple[float,float], dynamic_friction_range: tuple[float,float], restitution_range: tuple[float,float], num_buckets: int, asset_cfg: SceneEntityCfg, make_consistent: bool=False)`.
  Samples `num_buckets` material combos once at init, reassigns per env at each call
  (docstring warns it's intended for `mode="startup"`/low-frequency reset use — CPU-tensor
  overhead). Missing from repo, must add.
- `class randomize_rigid_body_mass(ManagerTermBase)` (line 281) —
  `__call__(self, env, env_ids, asset_cfg: SceneEntityCfg, mass_distribution_params: tuple[float,float], operation: Literal["add","scale","abs"], distribution: Literal["uniform","log_uniform","gaussian"]="uniform", recompute_inertia: bool=True)`.
  Missing from repo, must add.
- `reset_root_state_uniform(env, env_ids, pose_range, velocity_range, asset_cfg=SceneEntityCfg("robot"))`
  (line 1052) — already reused by the repo (§2).
- Also present (not currently used, available if needed): `randomize_rigid_body_scale`,
  `randomize_rigid_body_com`, `randomize_rigid_body_collider_offsets`,
  `randomize_physics_scene_gravity`, `apply_external_force_torque`, `push_by_setting_velocity`,
  `reset_root_state_with_random_orientation`, `reset_root_state_from_terrain`,
  `reset_joints_by_scale`, `reset_joints_by_offset`, `reset_nodal_state_uniform`,
  `reset_scene_to_default(env, env_ids, reset_joint_targets=False)`.

**Verdict:** friction/mass randomization must be newly added as
`EventTerm(func=mdp.randomize_rigid_body_material, mode="reset"/"startup", params={...})` /
`EventTerm(func=mdp.randomize_rigid_body_mass, ...)` directly against the cube
`RigidObjectCfg` — drop-in importable via the existing `tasks/lift/mdp/__init__.py`'s
`from isaaclab.envs.mdp import *` (no new import wiring needed, just new `EventTerm` entries
in a new dual-Piper lift `EventCfg`).

---

## Recommended base

**Graft from:** `src/isaac_so_arm101/tasks/lift/piper_lift_env_cfg.py` (`LiftEnvCfg`) for the
scene/reward/termination/event stack, merged onto
`src/isaac_so_arm101/training/dual_piper_teacher_env_cfg.py` (`DualPiperTeacherEnvCfg`) for
the dual-arm scene, right-arm command, and `estimated_target_position` observation stack —
mirroring how `training/dual_piper_teacher_joint_pos_env_cfg.py` already forks the generic
reach env for the dual robot. Concretely: new file(s) under `training/` (or a new
`tasks/lift/dual_piper_*` tree, whichever naming convention M1.3a settles on) that import
`RigidObjectCfg`/`EventCfg`/`RewardsCfg` patterns from `piper_lift_env_cfg.py` and the
scene/actions/observations base from `dual_piper_teacher_env_cfg.py`.

**~5 biggest gaps vs. the M1.3a target (dual-arm scene, 13D actions with continuous gripper,
7D noisy pose-estimate obs, gated reward stack):**

1. **No gripper DOF on the dual-Piper robot at all.** `DUAL_PIPER_CFG`/`dual_piper.urdf` has
   fixed (non-actuated) finger joints on both arms — a prismatic gripper joint pair must be
   restored/added (the oscbf-piper-fork URDF at
   `/mnt/data/oscbf-piper-fork/oscbf/assets/piper_description_v100_realsense_camera_v2_dark.urdf`
   has a working `piper_finger_joint7/8` prismatic pair to use as a template) before any
   gripper action can be wired at all. This blocks the 13D action space (12 arm + 1
   continuous gripper) entirely until resolved.
2. **The single-arm reference gripper action is itself currently broken** — `Isaac-Piper-Lift-Cube-v0`'s
   `gripper_action` references joint names absent from the current `piper.urdf`/`PIPER_CFG`.
   Even the working single-arm pattern needs restoring (from the `.bak` files / oscbf-piper-fork
   URDF) before it can be adapted to the dual-arm case.
3. **No continuous gripper action pattern exists anywhere** — every gripper in this codebase
   (SO-ARM, Nero, historical Piper) uses `BinaryJointPositionActionCfg` (open/close, not a
   continuous command). M1.3a's "13D actions with continuous gripper" implies a
   `JointPositionActionCfg` (not binary) on the finger joint(s) — a new pattern, not a
   straight copy.
4. **No grasp/contact-detection signal exists** — no `ContactSensor` is enabled on any URDF
   in the repo (`activate_contact_sensors=False` everywhere). If grasp success/quality needs
   a contact-based signal (vs. just height-threshold lift), a `ContactSensor` + IsaacLab's
   generic `illegal_contact`/`undesired_contacts`/`contact_forces` must be newly wired —
   nothing to adapt, only a generic template to follow.
5. **No friction/mass randomization exists anywhere in the repo** — needed for sim-to-real
   grasp robustness but must be built fresh from IsaacLab's generic
   `randomize_rigid_body_material`/`randomize_rigid_body_mass` event terms (already
   importable via the existing `from isaaclab.envs.mdp import *` wildcard, so this is
   config-only work, not new plumbing).

Secondary/smaller gaps: the dual-arm reach env's `ActionsCfg`/`ObservationsCfg` classes have
no `gripper_action`/object-observation fields yet (straightforward additions, not
architectural gaps); the lift reward functions (`object_ee_distance`, `object_is_lifted`,
`object_goal_distance`) assume a single `ee_frame`/`robot_cfg` and will need an explicit
right-arm-only retarget wherever they're reused in a dual-arm scene.
