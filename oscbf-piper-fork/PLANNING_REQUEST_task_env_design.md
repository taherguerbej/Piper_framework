# Planning request — designing the environment for a dual-arm, CBF-filtered picking task

*Self-contained. Written 2026-07-30. This is a **planning** request, not a debugging
one: the previous investigation is closed and we are choosing what to build next.
A companion document, `ADVICE_REQUEST_closed_loop_divergence.md`, covers the
investigation whose conclusion constrains this design; its findings are summarised
in §4 so this reads standalone.*

**"Environment" here means both the simulated training environment AND the physical
workcell — they have to be designed as one thing.** §2 describes the sim env as it
stands, §6 describes the real cell and the places where the two already disagree.
The questions in §7 cover both, and several of them are specifically about which
should lead and what has to be measured before either is written.

---

## 1. The project

Build a safe, vision-driven picking policy on two AgileX Piper 6-DOF arms sharing a
workspace (0.32 m base separation). The endgame is **orange picking**. Split across
two repos:

- **`isaac_so_arm101`** — policy factory. Isaac Lab 2.3.0 + RSL-RL + PPO. Exports
  `policy.pt`.
- **`oscbf-piper-fork`** — safety layer + deployment. A CBF QP filters every command
  before it reaches hardware. This is a hard safety requirement and cannot be
  weakened or bypassed.

Physical arrangement: the **left arm carries a wrist-mounted ZED camera** and acts as
an active sensor; the **right arm** is the task arm. This is deliberate — the camera
must be servoed to keep the target in view, so perception and manipulation are
coupled in one policy.

---

## 2. What exists today: the v3 environment

Registered as `Isaac-Dual-Piper-Teacher-Reach-v0`
(`training/dual_piper_teacher_env_cfg.py`, `..._joint_pos_env_cfg.py`).

**Task.** The right arm reaches to a target pose; the left arm keeps that target
inside its camera FOV cone. Trained, converged, deployed to hardware.

**The target is virtual.** It is a `UniformPoseCommand` sampled per episode in
`pos_x=(0.25,0.40)`, `pos_y=(-0.30,-0.05)`, `pos_z=(0.25,0.45)`, resampled every
4.0 s. It is drawn as an orange sphere **marker** (`ORANGE_SPHERE_VIS_CFG`) — a
visualisation prim, not a rigid body. **There is no physical object in the scene**,
nothing to collide with, contact, or grasp.

**Perception is simulated analytically, not rendered.** There is no camera prim.
`estimated_target_position` (`training/mdp/dual_piper_teacher_obs.py:126-277`)
models the pipeline the real ZED would produce:
- per-episode constant bias ~ U(−0.01, 0.01) m per axis
- per-step Gaussian noise σ = 0.01 m, only while visible
- FOV-conditional dropout: visible iff the angle between the optical +Z axis and the
  ray to the true target is < 55°; while not visible the estimate **freezes** and a
  staleness counter grows (capped at 30 steps)
- pre-acquisition regime: before the first detection of an episode the term outputs
  the constant centre of the sampling box with staleness pinned at the cap
- 1-step delay on both estimate and staleness

Rewards remain **privileged** (computed from the true target); only observations are
degraded. The ZED optical frame is an analytic offset from `left_link6`:
pos `(-0.08374, 0.00111, 0.035)`, quat `(0.92388, 0, 0, -0.38268)` wxyz.

**Observation — 51D flat, one `policy` group:**

| block | dims |
|---|---|
| left `joint_pos_rel`, `joint_vel_rel`, `last_action` | 18 |
| right `joint_pos_rel`, `joint_vel_rel`, `last_action` | 18 |
| `estimated_target_position` | 3 |
| `est_ee_to_target` | 3 |
| `estimate_staleness` (normalised /30) | 1 |
| `inter_arm_min_distance` | 1 |
| `left_camera_frame_pose` (pos + quat wxyz) | 7 |

`joint_pos_rel` / `joint_vel_rel` carry Unoise ±0.01; `enable_corruption = True`.

**Action — 12D**, joint position targets, `use_default_offset=True`:
`scale=0.5` left, `scale=0.25` right. `q_des = Q_DEFAULT + scale · a`.

```
Q_DEFAULT_LEFT  = [-1.0, 0.8, -1.2, 0.0, -0.6, 0.0]   # left_joint1 = -1.0 turns
Q_DEFAULT_RIGHT = [ 0.0, 0.8, -1.2, 0.0, -0.6, 0.0]   # the camera toward the right
```

**Rewards.** Three nested `position_command_error_tanh` terms on `right_link6`
(weights 2.0 / 3.0 / 4.0 at std 0.3 / 0.1 / 0.02), `left_camera_pointing_cone`
(0.15), `inter_arm_collision_penalty` (−10.0, threshold 0.05 m, sharpness 50),
`action_rate_l2` (−0.001), per-arm `joint_vel_l2` (−0.0005).

**Events.** `reset_joints_by_scale` (0.5–1.5), plus `left_joint1` offset-randomised
±0.6 rad so ~1/3 of episodes start with the target outside the FOV cone, forcing the
policy to learn a search behaviour.

**Terminations.** Time-out only, `episode_length_s = 20.0`. No success termination,
no failure termination.

**Sim/algo.** `dt = 1/60`, `decimation = 2` → 30 Hz policy. 4096 envs.
PPO: `[256,128]` ELU actor/critic, `init_noise_std=1.0`, `entropy_coef=0.005`,
`lr=5e-4` adaptive, `gamma=0.99`, 1500 iterations,
**`empirical_normalization = False`**.

**Robot asset.** `DUAL_PIPER_CFG` (`robots/dual_piper/dual_piper.py`), URDF, implicit
actuators, `effort_limit_sim=25.0`, `velocity_limit_sim=1.5`, per-joint stiffness
200→20 and damping 100→10 from base to wrist, `soft_joint_pos_limit_factor=0.9`,
`enabled_self_collisions=True`.

**No gripper.** `left_joint7`, `left_joint8`, `right_joint7`, `right_joint8` are
`type="fixed"` in `dual_piper.urdf` (lines 260, 287, 630, 657). The arms cannot
open or close anything today. The same conversion is pending on the single-arm URDF.

---

## 3. What exists on the deployment side

`DualPiperFullConfig` (`oscbf/dual_arm/dual_config.py`) — a CBF QP over
**12-DOF state `z = [q_left, q_right]`, control `u = [qdot_left, qdot_right]`**,
identity objective, `alpha(h) = 15·h`. Barrier groups:

- joint limits (shrunk to `mid ± 0.5·range·factor`, deploy runs `factor = 0.9`)
- table plane (12-sphere model)
- self-collision (5-sphere, arm-local)
- base keep-out
- inter-arm collision (every left sphere vs every right sphere, 0.03 m margin)
- velocity box `|u| ≤ qdot_max`, deploy default **0.15 rad/s**

Deployment chain, 100 Hz:
```
policy (30 Hz) -> q_des = Q_DEFAULT + scale·a
               -> qdot_des = 5.0 · (q_des - q)
               -> CBF QP -> qdot_safe -> CAN joint velocity command
```

Hardware realities that constrain any design:
- Sustained commands into a hard joint stop **tripped a motor driver fault and
  self-disabled an arm** (2026-07-16). The 0.9 envelope exists because of this.
- LEFT j6 is soft-clamped to +1.30 rad (physical resistance measured at +1.401,
  likely the ZED cable). RIGHT is unclamped.
- The right arm's ZED bracket is physically mounted 180° flipped; `zed_mirrored=True`
  stays.
- Motion is slow: `qdot_max = 0.15` binds ~100% of steps.
- The validated production path is **record → replay** (open loop). Closed-loop
  deploy is what we are trying to make viable.
- A PyBullet twin is now a **trusted proxy** for the plant — a passive twin fed the
  identical `qdot_safe` reproduced hardware traces to 0.033 rad. Designs can be
  validated in sim before a single hardware confirmation run.

---

## 4. The finding that constrains this design

We just closed an investigation into why the **closed loop oscillates while the open
loop is clean**. Summary of the confirmed root cause:

- The exported policy has **no output squashing**. `|a|` reaches 10–12 against a ±1
  action space.
- So `q_des` lands ~1 rad outside the CBF's 90% envelope on 8 of 12 joints. The CBF
  pins the arm exactly on the boundary; the policy, seeing it is not arriving, keeps
  pushing. `|qdot_des|` is 8–25 rad/s while `|qdot_safe|` is 0.19–0.52 — the filter
  strips ~97% of commanded magnitude on ~100% of steps.
- **Nothing clipped the action, in training or in deployment.** Verified at four
  independent sites in the Isaac Lab stack: no `clip` on the action cfg,
  `clip_actions` never set on the runner (base default `None`),
  `set_joint_position_target` does not clamp, and the articulation only buffers.
- **The 0.9 soft envelope was inert during training.**
  `soft_joint_pos_limit_factor=0.9` is set and computed into
  `_data.soft_joint_pos_limits` by *exactly the formula deploy uses* — but every
  framework consumer of that field is a reward / termination / observation term, and
  the v3 env uses **none** of them. In training the joints were bounded only by PhysX
  hard stops, with no penalty for commanding past them.
- Therefore the policy learned that overshooting is free, because the plant absorbed
  it. Deploy reproduces that faithfully and then stops the arm 10% earlier than
  training's plant would have.
- Rate and smoothing knobs do not help: 30 → 10 Hz changed the ripple's *frequency*,
  not its amplitude; an EMA on `q_des` bought −17% RMS. The target is unreachable,
  not badly timed.

**The lesson we are carrying into this design: the training environment had no
representation of the constraint the deployment enforces.** We do not want to
re-learn this on the next policy.

---

## 5. The gap to the endgame

To go from v3 to orange picking, the missing pieces are roughly:

1. A **physical orange** — a rigid body with mass and collision geometry, spawned and
   randomised, presumably resting on a table surface that also needs to exist as a
   collision body (the CBF already models a table plane; the sim scene has only a
   ground plane).
2. A **working gripper** — convert `joint7`/`joint8` from `fixed` to `prismatic` on
   both arms in `dual_piper.urdf`, add an actuator group, add a gripper action term.
   This takes the action space from 12D to 14D.
3. **Grasp/lift reward structure** — approach, alignment, contact, closure, lift,
   and probably success/failure terminations, which v3 does not have at all.
4. **Object-state observations**, and a decision about whether the object pose is
   observed through the same simulated-perception channel as the current target
   estimate.
5. A **deployment story for the gripper**, which does not exist: the OSCBF dual
   config is hard-coded 12-DOF (`N_DOF = 6`, `n = m = 2·N_DOF`), and the real
   gripper is not currently commanded by any of our deploy scripts.

---

## 6. The physical environment — and where it already disagrees with sim

**This is half the question.** The training environment and the real workcell have to
be designed *together*; a reward function is not much use if the geometry it assumes
is not the geometry on the bench. Today the real cell is largely undescribed in the
configs, and where it *is* described we have already found disagreements.

### 6a. Base layout — a live, unverified discrepancy

- **Sim (training):** `dual_piper.urdf.xacro` attaches both arms to a shared rigid
  `base_link`, **left at y = +0.15, right at y = −0.15** — exactly 0.30 m apart, both
  facing +x, coplanar, no yaw offset, `fix_base=True`.
- **Deploy:** `dual_policy_deploy.py:91-92` matches that convention. But
  `dual_config.py` / `dual_env.py` use the **opposite sign** (left −0.15, right
  +0.15) — a legacy of a Genesis demo. Using the wrong one put every world-frame
  observation 0.30 m off in y and made the policy emit garbage. That was caught and
  fixed, but the two conventions still coexist in the codebase.
- **Real:** described elsewhere as **0.32 m** base separation. **Never measured
  against the rig.** The code comment at `dual_policy_deploy.py:89-90` says so
  explicitly: *"The CBF's inter-arm barrier must use the PHYSICAL layout — set to
  match training here, verify against the real rig before trusting the clearance
  numbers."*

The inter-arm barrier margin is **0.03 m**. A 0.02 m error in assumed base separation
is two-thirds of that margin. Unresolved questions about the real rig: are the two
bases actually coplanar in z? Co-oriented in yaw? Rigidly coupled, or independently
clamped and therefore able to drift between sessions? Is the 0.30/0.32 m figure
centre-to-centre of the mounting flange or something else?

### 6b. There is no table in the sim scene

`DualPiperTeacherSceneCfg` contains a `GroundPlaneCfg` at z = 0, a dome light, and
the robot. **No table, no work surface, no object.** Meanwhile the CBF models a table
plane at `table_z = 0.0 + table_margin = 0.05`.

For a reach task to a virtual mid-air point this never mattered. For picking an
object that **rests on a surface**, it is the entire task. We need to settle:

- Where is world z = 0 physically — the arms' mounting plane, the floor, or the
  work surface? These are currently conflated.
- Are the arms mounted **on** the same surface the orange sits on, or above/beside it?
- The picking surface has to exist in sim as a collision body, because the gripper
  will approach to within millimetres of it and the fingers will contact it.
- Does the CBF's single table *plane* remain the right model once the arm is
  deliberately working near that plane, or does the 0.05 m margin become an
  obstruction to grasping?

### 6c. The object

There is no object in sim, and the real object is a real orange. Real-world
properties the sim will have to represent or randomise: diameter ~65–80 mm and
varying, mass ~130–200 g, near-spherical so it **rolls** when nudged, waxy/specular
skin (which degrades stereo depth), and colour that varies with ripeness and
lighting. A single fixed sphere in sim would train a policy for one orange.

### 6d. Perception hardware vs the analytic model

- The **real detector** is an HSV blob threshold — `HSV_LO = [5,120,120]`,
  `HSV_HI = [25,255,255]` in `oscbf/dual_arm/visual_track_task.py` — plus ZED depth.
  It is brittle to lighting and to anything else orange in frame.
- The **sim model** is the analytic bias/noise/FOV-cone/dropout term of §2. Its
  parameters (σ = 0.01 m, bias 0.01 m, 55° half-FOV, 30-step staleness cap) were
  chosen plausibly, **not calibrated against measurements of the real detector.**
- The ZED optical frame is a hardcoded analytic offset from `left_link6`
  (`(-0.08374, 0.00111, 0.035)`, quat `(0.92388,0,0,-0.38268)`). Whether this is
  CAD-nominal or has been calibrated against the physical bracket is not recorded.
- The right arm's ZED bracket is physically mounted **180° flipped**
  (`zed_mirrored=True`); a re-zero on 2026-07-23 fixed the encoder frame but did not
  un-flip the bracket. Both were real defects at once.
- ZED cameras have a **minimum usable depth**. The command sampling box puts targets
  0.25–0.45 m in z and 0.25–0.40 m in x; whether the camera arm can actually resolve
  depth across that whole volume from its reachable poses is unverified.

### 6e. Workspace validity

The virtual target box (`x 0.25–0.40, y −0.30…−0.05, z 0.25–0.45`, robot-root frame)
defines where the policy has learned to operate. For the real cell we need to know
that this volume is simultaneously: reachable by the task arm without hitting the
0.9 joint envelope, viewable by the camera arm at usable depth, clear of the other
arm, and — new for picking — **coincident with a surface the orange can rest on**.
Nothing has checked that these four constraints have a non-empty intersection.

### 6f. Things about the real cell we have not written down anywhere

Lighting (fixed? overhead? does the arm shadow the object?), background (is anything
else in frame orange?), whether the workcell is repeatable session-to-session, how
the orange gets *placed* for each trial and whether that placement is measured, and
what "success" is physically observable as.

---

## 7. What we want from you

We want a **design and a staged plan**, not code. Specifically:

1. **Staging.** Is there a defensible intermediate between "reach to a virtual pose"
   and "pick up an orange"? Candidates we see: (i) reach to a *physical* object with
   no gripper — real collision geometry, real occlusion, real object dynamics, but no
   grasp; (ii) full pick in one step; (iii) a constraint-faithful re-do of the v3
   reach task first, to validate the §4 fix before adding task complexity. Rank
   these, and say what each one *buys* and what it *defers*.

2. **How to make the deployment constraint real in training.** Given §4, what is the
   right way to make the policy aware of the 90% envelope and the 0.15 rad/s velocity
   box? Options we can see: an action `clip` on the action term; `clip_actions` on the
   runner; a `joint_pos_limits` penalty reading `soft_joint_pos_limits`; a
   `joint_vel_limits` penalty; a tanh-squashed policy head; or putting a differentiable
   CBF-like projection *inside* the training loop so the policy trains against the
   same filter it will be deployed behind. Which of these actually change what the
   policy *learns*, versus which merely mask the symptom? Is training-in-the-loop with
   the safety filter the principled answer, and what does it cost?

3. **Velocity realism.** Training used `velocity_limit_sim = 1.5` rad/s and a PD
   position drive; deployment integrates a velocity command capped at 0.15 rad/s —
   a 10× mismatch, and the cap binds ~100% of steps. Should the training env model
   the deployment velocity limit directly? Does that risk making the task
   unlearnable within a 20 s episode, and if so what is the right way to close that
   gap (curriculum on the cap, action-rate penalties tuned to it, a different action
   space such as joint velocity or delta-position)?

4. **Action space.** Is joint-position-target with `use_default_offset` still the
   right choice for a task involving contact, or should the next env move to
   delta-position or velocity actions given that the deployment bridge is a velocity
   bridge anyway? What breaks in the 51D observation contract if we change this?

5. **Perception.** The v3 analytic estimate (bias + noise + FOV dropout + delay +
   staleness) is cheap and has transferred once. For a graspable object we will need
   orientation and possibly size/shape, and the real pipeline is currently an HSV
   blob detector on the ZED. Should we extend the analytic model, or is this the
   point where rendered images / a separate perception module earns its cost? If we
   extend the analytic model, what failure modes of a real HSV-blob-plus-depth
   pipeline are worth simulating that we are not simulating now (partial occlusion by
   the task arm itself, depth dropout on specular surfaces, detection latency jitter,
   false positives)?

6. **The gripper as a deployment problem.** Adding a gripper means the CBF must
   either ignore the finger DOFs or model them. Which is correct? What changes when
   the robot is allowed to be in sustained contact with an object — do the existing
   collision barriers (table, self, inter-arm) need a notion of "intended contact",
   and how is that usually handled in CBF-filtered manipulation?

7. **Reward design for grasping under a safety filter.** Standard lift-task shaping
   assumes the policy's commands reach the plant. Ours are filtered. Does that change
   what shaping is appropriate — e.g. does a filtered policy need reward terms that
   are aware of filter intervention, or is that the same mistake as (2) in a different
   dress?

8. **Designing the real cell and the sim scene together.** Given §6, what is the
   right order of operations? Our instinct is that the *physical* cell should be
   specified and measured first, and the sim scene built to match it — rather than
   designing a sim task and then trying to reproduce it on the bench. Is that right,
   or is there a reason to let the sim lead? Concretely: what is the minimum set of
   physical quantities we should measure and freeze **before** writing the new env
   (base separation and coplanarity, table height relative to the mounting plane,
   camera extrinsics, working volume, lighting), and what tolerance does each need?

9. **Which sim/real mismatches actually matter.** We can enumerate mismatches
   indefinitely; we would like them ranked by consequence for *this* task. Our
   candidates: base separation error vs a 0.03 m inter-arm margin (§6a); the absence
   of a work surface in a task that is entirely about a work surface (§6b); an
   uncalibrated perception noise model (§6d); object property variation (§6c).
   Which of these will actually break a transfer, and which are second-order?

10. **Calibrating the perception model instead of guessing it.** Is it worth running
    a measurement campaign on the real ZED + HSV detector — logging detection rate,
    position error, and dropout as a function of range, angle, and lighting — and
    fitting the sim's noise/dropout parameters to it? Or is that over-investment
    relative to just rendering images in sim? What would you measure, and how much
    data is enough?

11. **Domain randomisation scope.** For a task with this much unmeasured geometry,
    what should be randomised in training (base separation, table height, camera
    extrinsics, object size/mass/friction, lighting) and over what ranges? Where is
    the line past which randomisation just makes the task unlearnable rather than
    robust?

12. **What are we not asking that we should be?**

---

## 8. Constraints on any plan

- The CBF stays. It is the point of the project.
- Retraining is affordable (1500 iterations, 4096 envs); rebuilding the hardware
  stack is not.
- Sim is a trusted proxy for the plant, so proposals can be validated in sim and
  confirmed on hardware in a single run.
- We prefer changing **assets** over refactoring code when the two disagree (URDF
  link/joint renames rather than config churn), because deploy scripts and trained
  checkpoints reference the code-side names.
- Anything that changes obs or action dimensionality breaks the deploy contract in
  `oscbf/dual_arm/dual_policy_deploy.py` and must be called out explicitly.
- We would rather be told the staging is wrong now than discover it after a training
  run. We have already been wrong twice in the previous investigation.
- The physical cell is ours to design — the arms' mounting, the work surface, the
  lighting, and the object presentation are all things we can change. Nothing about
  the real environment should be treated as immovable except the two arms and the
  wrist-mounted ZED. If the right answer is "rebuild the bench so it matches a
  cleaner sim scene", that is on the table.
