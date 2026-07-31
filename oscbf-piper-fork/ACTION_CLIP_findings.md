# Action-clip findings (Part A)

**Date:** 2026-07-27. Read-only investigation; no code changed.
Repos: `/mnt/data/isaac_so_arm101` (training), `/mnt/data/oscbf-piper-fork` (deploy),
`/mnt/data/IsaacLab-v2.3.0` (framework).

## VERDICT: **(iii) — neither clips.**

And the finding is sharper than option (iii) as written. Not only did neither side
clip the action — **the 90% soft joint envelope was never enforced during training
at all.** It exists as data in the articulation and no term in the v3 teacher env
consumes it. The only thing that bounded a joint in training was the PhysX hard
stop. The CBF's 90% envelope is therefore a **deployment-only constraint, 10%
tighter than anything the policy ever experienced.**

This means clipping the action to ±1 would **not** "restore training behaviour" —
training had no such clip. It would be a new constraint, not a restored one.

---

## A1. Does training clip the action?  **No.**

Four independent places it could have happened; none do.

1. **Action term** — `training/dual_piper_teacher_joint_pos_env_cfg.py:59-70`:
   ```python
   self.actions.left_arm_action = base_mdp.JointPositionActionCfg(
       asset_name="robot", joint_names=["left_joint.*"],
       scale=0.5, use_default_offset=True)
   self.actions.right_arm_action = base_mdp.JointPositionActionCfg(
       asset_name="robot", joint_names=["right_joint.*"],
       scale=0.25, use_default_offset=True)
   ```
   **No `clip` field on either.**

2. **rsl_rl wrapper** — `isaac_so_arm101/scripts/rsl_rl/train.py:187`
   `env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)`.
   `DualPiperTeacherPPORunnerCfg` (`training/agents/rsl_rl_ppo_cfg.py`, whole file)
   **never sets `clip_actions`**, and the base default is
   `clip_actions: float | None = None` (`IsaacLab-v2.3.0/.../rsl_rl/rl_cfg.py:178`).
   The wrapper then does nothing:
   `vecenv_wrapper.py:154-155` — `if self.clip_actions is not None: torch.clamp(...)`.

3. **Action application** — `isaaclab/envs/mdp/actions/joint_actions.py:194-196`:
   `apply_actions()` calls `set_joint_position_target(self.processed_actions, ...)`
   with **no clamp**.

4. **The articulation** — `Articulation.set_joint_position_target`
   (`articulation.py:1057+`) only fills a buffer; it does not clamp.

**What actually bounded the joints in training: PhysX hard limits only.** The
processed action is a PD *setpoint*. An out-of-range setpoint is legal; the joint
simply drives to its hard stop and stalls there against the drive. Nothing
penalised it, so the behaviour was free.

### A1b. The 90% soft envelope was INERT during training

- `soft_joint_pos_limit_factor=0.9` is set at
  `robots/dual_piper/dual_piper.py:97`.
- It is turned into `_data.soft_joint_pos_limits` as
  `mean ± 0.5 * range * factor` (`articulation.py:721-727`, and again at
  `:1627-1633`). **This is exactly the formula deploy uses** — see A4.
- Framework consumers of `soft_joint_pos_limits`:
  `mdp/rewards.py:191,194` (limit penalty), `mdp/terminations.py:87`,
  `mdp/events.py:1246,1286`, `mdp/observations.py:231`.
- **The v3 teacher env uses NONE of them.** `grep` for
  `joint_pos_limits|joint_limit|joint_deviation|joint_vel_limits` across
  `dual_piper_teacher_env_cfg.py` and `dual_piper_teacher_joint_pos_env_cfg.py`
  returns nothing.

So the 0.9 factor was computed and stored, and never read by any reward,
termination, or observation in this task.

---

## A2. Does deploy clip?  **No.**

Trace, `oscbf/dual_arm/dual_policy_deploy.py`:

| step | line | transformation | clip? |
|---|---|---|---|
| network output | `:248-251` | `DualReachPolicy.__call__` returns raw `net(obs)` | none |
| to target | `:253-259` | `q_des = Q_DEFAULT + ACTION_SCALE * a` | none |
| to velocity | `~:408` | `qdot_des = K_BRIDGE * (q_des - q)`, `K_BRIDGE=5` | none |
| safety | QP | CBF clamps the **velocity** `u`, never the target `q_des` | n/a |

The same chain in the `record` path of `dual_policy_record_replay.py` (`~:189-200`).
**No clip anywhere on either side.** The CBF constrains where the arm may *go*, not
what the policy may *ask for*, so `q_des` is free to sit permanently outside the
envelope — which is exactly what we measured (8 of 12 joints).

---

## A3. Does `last_action` match?  **Yes — no mismatch.**

- **Training:** `dual_piper_teacher_env_cfg.py:143-144,157-158` use
  `reach_mdp.last_action` with an `action_name`. With `action_name` set,
  `isaaclab/envs/mdp/observations.py:663` returns
  `env.action_manager.get_term(action_name).raw_actions` — the **raw**,
  pre-scale, pre-offset action.
- **Deploy:** `dual_policy_deploy.py:160` initialises
  `self.last_action = zeros(12)`; the loop sets `obs_builder.last_action = a.copy()`
  where `a` is the **raw** network output; it is read back at `:224,227`.

Both store the raw action. This observation channel is **not** a contributor.

---

## A4. Constants verified against source (not handoffs)

| quantity | training source | deploy | match |
|---|---|---|---|
| `Q_DEFAULT_LEFT` | `dual_piper.py:38-43` init_state `[-1.0, 0.8, -1.2, 0.0, -0.6, 0.0]` (used as the offset via `use_default_offset=True`) | `[-1.0, 0.8, -1.2, 0.0, -0.6, 0.0]` | ✅ |
| `Q_DEFAULT_RIGHT` | `dual_piper.py:44-49` `[0.0, 0.8, -1.2, 0.0, -0.6, 0.0]` | `[0.0, 0.8, -1.2, 0.0, -0.6, 0.0]` | ✅ |
| `action_scale_left` | `0.5` (`..._joint_pos_env_cfg.py:62`) | `0.5` | ✅ |
| `action_scale_right` | `0.25` (`:68`) | `0.25` | ✅ |
| envelope formula | `mean ± 0.5·range·0.9` (`articulation.py:723-727`) | `mid ± 0.5·(hi−lo)·0.9` (`dual_config.py:_single_arm_h`) | ✅ same formula |

The constants are all correct. **The mismatch is not in the numbers — it is in
whether the envelope is enforced at all.**

---

## What this means for the fix

The prompt's hypothesis was "training clips, deploy doesn't → add the clip." That
is **refuted**. The real asymmetry is:

| | training | deploy |
|---|---|---|
| action clipped | no | no |
| `q_des` clamped to limits | no | no |
| joint bounded by | **PhysX hard stop** (100% of range) | **CBF barrier at 90% of range** |
| out-of-range target penalised | **no** | n/a — it is silently held at the boundary |
| policy feedback when blocked | joint stalls at stop, target still outside, no penalty | identical shape, but 10% earlier |

The policy was **trained to command far past the limits** because doing so was free
and the plant absorbed it. Deploy reproduces that behaviour faithfully; the CBF
then holds the arm 10% short of where training's plant would have held it. So:

1. **Clipping `a` to ±1 is a defensible mitigation but is NOT "matching training."**
   It would put 11/12 joints' `q_des` inside the envelope (L j5 lands flush at
   −1.100 vs a −1.098 floor), which is why the numbers look designed for it — but
   the design intent is inferred, not documented anywhere in the configs.
2. **The cheaper, more faithful option is to relax the deployment envelope toward
   what training actually had** (`joint_limit_factor` closer to 1.0), since 0.9 was
   never active in training. This trades against the reason 0.9 was adopted at
   deploy: a right-j6 motor fault from grinding a hard stop (2026-07-16). That
   safety rationale is real and independent of training.
3. **Neither option addresses the root cause**, which is that the policy has no
   representation of the constraint. Any fix that leaves `q_des` outside the
   feasible set leaves the policy pushing against a wall it cannot perceive.

Recommend deciding between (1) and (2) explicitly, and measuring both — the
comparison harness in Part B is what makes that a measurement rather than an
argument. **Not implemented here, per the task's instruction.**
