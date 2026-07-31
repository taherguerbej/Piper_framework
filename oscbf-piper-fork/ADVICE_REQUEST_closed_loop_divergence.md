# Advice request — RL policy fights a CBF joint-limit barrier. Plant exonerated.

*Self-contained; paste into Claude web. Attach `par_compare.png` (live real-vs-sim,
5 panels) and `loop_diagnosis.png` (closed vs open loop, 4 panels) if you can —
both are described inline so it reads without them.*

**Status: root cause is identified and confirmed on hardware. We want a review of
the diagnosis and a ranked recommendation on the fix — not help finding the bug.**

---

## 1. The system

Two AgileX Piper 6-DOF arms (12 DOF combined), reach task, frozen RL policy
trained in Isaac Lab, deployed through a CBF safety filter.

**Closed loop ("deploy") — the one that oscillates:**
```
policy (30 Hz, frozen .pt, 51D obs -> 12D act)
  -> q_des = Q_DEFAULT + action_scale * a
  -> qdot_des = K_BRIDGE * (q_des - q)         K_BRIDGE = 5.0
  -> CBF QP at 100 Hz: min ||u - qdot_des||^2  s.t. barriers, |u| <= 0.15 rad/s
  -> qdot_safe -> joint velocity command
```
```
Q_DEFAULT_LEFT  = [-1.0, 0.8, -1.2, 0.0, -0.6, 0.0]   action_scale_left  = 0.5
Q_DEFAULT_RIGHT = [ 0.0, 0.8, -1.2, 0.0, -0.6, 0.0]   action_scale_right = 0.25
```
**Observation (51D):** per arm `joint_pos_rel = q - Q_DEFAULT` (6), `joint_vel_rel`
(6; finite-difference on hardware), `last_action` (6, raw); then target pos (3),
ee-to-target (3), staleness (1), inter-arm min distance (1), camera pose (7).

**CBF barriers:** joint limits shrunk to **90% of URDF range about the midpoint**,
plus table, self-collision, base keep-out, inter-arm. `alpha(h) = 15*h`, identity
objective. The velocity box enters the same QP as 24 extra rows.

**Open loop ("replay") — the same filter and plant, and it works.** Tracks a
pre-recorded trajectory: `qdot_des = K_TRACK*(q_ref - q) + qdot_ff`, `K_TRACK = 3`.
On hardware: max joint error 0.048 rad, flat, no faults. It is the current
production path.

---

## 2. What we measured

### 2a. Live experiment: real arms + sim twin, same commands, same tick

We ran the closed loop on hardware with a PyBullet twin seeded at the real start
pose, receiving the **identical `qdot_safe`** every 100 Hz tick (passive — it never
generates commands). So any real-vs-twin difference is **pure plant** (actuator
lag, CAN latency, velocity tracking); neither trace can compound its own policy
reactions differently. Run ended by operator Ctrl-C at 8.4 s because the arms were
oscillating aggressively.

| | real arms | sim twin |
|---|---|---|
| steps | 845 (8.4 s) | 845 |
| max real-vs-twin joint divergence | **0.0332 rad (R j5)** | — |
| `first joint_limit-bound at` | **t = 2.30 s** | **t = 2.30 s** |
| `barrier_defl` median | **0.1542** | **0.1542** |
| `\|action\|` max / 99th pct | **10.00 / 9.48** | 10.00 / 9.48 |
| `q_des` outside envelope | L j2 99%, L j5 88%, L j6 97%, R j4 62%, R j5 69%, R j6 66% | identical |
| joints AT envelope (margin<1e-3) | L j2 72%, L j3 36%, R j5 12% | L j2 61%, L j3 36%, R j5 13% |

**The plant is exonerated.** Every panel overlaps. Sim reproduces the hardware
behaviour faithfully.

### 2b. The mechanism

- **Actions are ~10x their own space.** `|a|` reaches 10–12 against an action space
  of ±1. The exported network has **no output squashing**.
- **So `q_des` lands far outside the 90% envelope** — e.g. L j6 commanded to −3.6
  against a −1.885 floor; L j2 to −0.95 against a +0.157 floor.
- **The CBF pins the arm exactly on the boundary** (margin 0.000 on six joints)
  and the policy, seeing it is not arriving, keeps pushing.
- `barrier_defl` rises as a **staircase** (0 → 0.15 → 0.26 → 0.34 → 0.37, flat
  between steps) as joints reach the envelope one after another.
- `|qdot_des|` is 8–25 rad/s while `|qdot_safe|` is 0.19–0.52. The filter strips
  ~97% of commanded magnitude on ~100% of steps.
- **Open-loop replay never touches the joint-limit barrier at all**
  (`barrier_defl` ≈ 0.012, limiting group `control_limit` 100%) because `q_ref` is
  feasible by construction.

### 2c. What did NOT help (4-cell A/B, 30 s each, sim)

| change | ripple RMS | ripple p2p | period |
|---|---|---|---|
| baseline (30 Hz) | 0.0072 | 0.0318 | 0.16 s |
| policy 30 → **10 Hz** | 0.0071 (no change) | 0.0357 (**12% worse**) | 0.50 s |
| **EMA 0.3** on q_des | 0.0060 (−17%) | 0.0289 (−9%) | 0.28 s |
| both | 0.0071 | 0.0345 | 0.60 s |

Slowing the policy changes the ripple's *frequency* (it tracks the policy period)
but not its *amplitude* — consistent with "the target is unreachable, not badly
timed."

---

## 3. Training-vs-deployment audit (verified in source, with file:line)

We checked whether training clipped the action. **It does not — and neither does
deployment.** Four places it could have happened:

1. `JointPositionActionCfg(scale=0.5/0.25, use_default_offset=True)` — **no `clip`
   field** (`dual_piper_teacher_joint_pos_env_cfg.py:59-70`).
2. `RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)`
   (`train.py:187`), but the runner cfg **never sets `clip_actions`** and the base
   default is `None` (`isaaclab_rl/rsl_rl/rl_cfg.py:178`), so
   `vecenv_wrapper.py:154` skips the clamp.
3. `JointPositionAction.apply_actions()` → `set_joint_position_target(...)` with
   **no clamp** (`joint_actions.py:194-196`).
4. `Articulation.set_joint_position_target` only fills a buffer.

**And the 90% envelope was INERT during training.**
`soft_joint_pos_limit_factor=0.9` is set (`dual_piper.py:97`) and computed into
`_data.soft_joint_pos_limits` (`articulation.py:721-727`) — the *same formula*
deploy uses — but the framework's consumers of that field are reward /
termination / observation terms, and **the v3 teacher env uses none of them**.
Nothing read it. In training, joints were bounded **only by PhysX hard stops**,
with no penalty for commanding past them.

`last_action` matches on both sides (raw action; `observations.py:663`), and
`Q_DEFAULT` / `action_scale` / the envelope formula all match exactly. **The
mismatch is not in the numbers — it is in whether the constraint is enforced.**

| | training | deployment |
|---|---|---|
| action clipped | no | no |
| `q_des` clamped | no | no |
| joint bounded by | PhysX hard stop (100% of range) | CBF barrier at **90%** |
| penalty for out-of-range target | **none** | none — silently held at the boundary |

The policy learned that overshooting is free because the plant absorbed it. Deploy
reproduces that faithfully, then stops the arm 10% earlier than training's plant
would have.

---

## 4. Our diagnosis

The policy has **no representation of the constraint**. It emits targets ~1 rad
outside the feasible set; the CBF holds the arm on the boundary; the policy keeps
pushing. The vibration is the policy fighting a wall it cannot perceive. Rate and
smoothing knobs cannot help because the target is *unreachable*.

---

## 5. Questions

1. **Is the diagnosis right, and what contradicts it?** We would rather be
   corrected than agreed with — we have already been wrong twice in this
   investigation (we predicted the start pose was the cause; it was not, and
   starting *at* `Q_DEFAULT` is *worse*).

2. **Rank these three fixes**, with the cheapest discriminating experiment for
   each:
   - **(a) Clip `a` to ±1 before `to_q_des`.** Puts 11/12 joints' `q_des` inside
     the envelope; L j5 lands flush at −1.100 vs a −1.098 floor — suspiciously
     well-fitted, which hints `Q_DEFAULT`/`action_scale`/envelope were designed
     together assuming `|a| ≤ 1`. But this is a **new** constraint, not a restored
     one, and the policy never experienced it.
   - **(b) Relax `joint_limit_factor` 0.9 → ~1.0**, matching training's de-facto
     constraint. Costs the safety margin that exists *because* sustained pushing
     into a hard stop previously tripped a motor driver fault and self-disabled an
     arm.
   - **(c) Retrain** with the deployment constraint in the loop. Correct but
     expensive; last resort.

3. **On (a) specifically: what breaks?** Clipping the action makes the target
   reachable, but the policy's closed-loop assumption (that `q_des` is what will be
   tracked) is now violated in a *different* way. Is there an **integrator-windup
   analogue** here, and a known anti-windup form for this structure
   (position-target policy → P velocity bridge → QP with hard velocity box)?
   Does clipping risk a limit cycle at the clip boundary instead?

4. **Is `|a| ≈ 10` itself diagnostic of something else?** With
   `empirical_normalization = False` and no action clipping anywhere, PPO's
   Gaussian mean had no pressure to stay bounded. Is a policy that habitually
   outputs 10x its action space *usable at all*, or is that evidence the
   checkpoint is degenerate and (c) is the only honest answer?

5. **The observation channel.** `joint_vel_rel` comes from a finite difference on
   hardware; training used exact simulator velocities. Our twin experiment shows
   this is NOT causing the divergence (traces overlap) — but does it matter for
   whether a fix generalises?

6. **Is there a better fix we have not considered?** E.g. projecting `q_des` onto
   the feasible set rather than clipping the action; adding a barrier-aware term
   to the bridge; or feeding the policy a constraint-violation signal it can react
   to.

---

## 6. Constraints on any fix

- Policy checkpoint is **frozen**; retraining is possible but expensive.
- The CBF is a **hard safety requirement** (two arms sharing a workspace, 0.32 m
  base separation) and cannot be weakened or bypassed.
- Sustained commands into a hard joint stop previously **tripped a motor driver
  fault and self-disabled an arm** — "just let it push" is not acceptable.
- Open-loop record→replay already works on hardware and is the production path.
  Closed loop is what we are trying to make viable.
- **Sim is now a trusted proxy** (§2a), so any proposed fix can be validated
  without hardware until a single confirmation run.
