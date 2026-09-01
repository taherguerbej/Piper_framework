# STAGE 0 — Modular student architecture: frozen design specification

**Date:** 2026-08-24 · **Status:** Stage-0 contract. Once approved, implementation prompts follow
this without reopening the architecture debate. · **Scope:** simulation + the deployment seam. No
hardware bring-up, no training, no repository modification.

**Supersedes** `STUDENT_ARCHITECTURE_DESIGN_2026-08-22.md` (v1 design), which it absorbs and extends.
**Amends** `TEACHER_STUDENT_STRATEGY_V2.md` §4.5, §9.2, §9.3, §16.4 (see §10).
**Preserves** `TEACHER_STUDENT_STRATEGY_V2.md` §8 (perception), §16.1–16.3, §16.5, and every P0 result.

**Repository state:** nothing was created, modified or deleted in either repo to produce this. Three
read-only verifications were run this session (CPU, seconds): the soft-envelope constants against
`dual_piper.urdf`, `rsl_rl`'s asymmetric actor-critic support, and IsaacLab's reward-weight `dt`
convention. They are marked **[VERIFIED 08-24]** where used.

---

## 0. What this document freezes, and what it deliberately leaves open

| frozen here | left open, with an owner |
|---|---|
| The action space of both policies (§2.1) | The camera resolution (§4.1) — blocked on the P0.5 re-run |
| The plant model both policies train against (§2.2) | The physical target object (§10, Q1) — blocks perception data collection only |
| The observation set of both policies, term by term (§5.1, §6.1) | The left-arm velocity clamp (§10, Q2) — blocks Stage 3 only |
| Every reward term, its formula, sign and weight (§5.4, §6.4) | `τ_detect`, `N`, `τ_lo`, `τ_hi` (§10) — tuned on a metric, not guessed |
| The perception output contract and loss (§4) | Network capacity at every module — tuned after run 1 |
| The inter-module contract: frames, units, timing, ownership (§7) | |
| Acceptance criteria and early-abort rules for all three modules | |
| The training order and its unlock gates (§8) | |

**Naming.** Only the perception module is a *student* — it is the one place a privileged teacher
(the analytic `estimated_target_position`, which reads the true target) is replaced by a sensory
network across a real information boundary. The other two are trained from reward and have no
teacher. This document calls them **`v5-R`** (reacher, right arm) and **`v5-S`** (searcher, left
arm), and **`P1`** (perception student). "Student" in the prompt's sense = "module"; nothing here
clones v3.

**v3's remaining jobs:** the A′ baseline, the interface definition mirrored by
`dual_policy_deploy.py:311-326`, and the P0.2 harness with its validated intervention seam
(`teacher_compat/`). It is never a supervisor and never a deployed controller.

---

## 1. §F — The four layers, and the rule that keeps them separate

The v3 and v4a failures are both *layer confusions*. Stating the layers first is what stops the
third one.

| layer | definition | who owns it | what a mistake here looks like |
|---|---|---|---|
| **ACTION SPACE** | what the network's output vector *means* — its units, bounds, and anchor | the env's action term | v3: `scale=0.25` about `Q_DEFAULT` covers **0.0%** of v3's own target box, so `\|a\|≈2.9`–`4.7` was *mandatory* just to reach |
| **PLANT** | how a command physically executes — rate, lag, saturation, limits | the simulator's actuator + bridge model | v3/v4a: `velocity_limit_sim = 1.5` rad/s in sim against a **0.15 rad/s** deployment clamp — a **10× sim-to-real plant gap under every policy in this repo** |
| **REWARD** | what the RL objective actually maximises | the reward manager | v4a: the pointing term is `(cosθ − cos55°).clamp(min=0)` — **exactly zero outside the cone**, so a rate-limited searcher has no gradient at all |
| **POLICY LOSS** | the PPO objective: clipping, entropy, value, KL | the agent config | v4a: `entropy_coef` 0.005→0.001 to stop the policy pinning against a clamp — a *loss* fix for an *action-space* defect |

**The rule, stated so it can be enforced in review:**

> A defect in one layer must be fixed in that layer. Compensating in another layer buys the metric
> and keeps the defect.

Three concrete prohibitions that follow, each traceable to a real event in this repo:

1. **Do not fix action magnitude with a loss term.** v4a lowered entropy because the action was
   pinned against a clamp. The action space was undersized *and* unbounded; that is where the fix
   belongs (§2.1).
2. **Do not fix rate behaviour with a reward term.** `piper_reach` at `action_rate` = −0.005
   converged to RMS `Δa = 0.093`/joint/step. Clamp legality under our scales needs
   `|Δa| ≤ 0.002–0.005` — **20–45× smaller than the best a well-behaved rate penalty has produced
   here.** Rate legality is structural or it does not exist (§2.2).
3. **Do not fix a plant mismatch with deployment-time clipping.** `ACTION_CLIP_findings.md` already
   established that clipping v3's actions at deploy is not viable: 100% of steps need `|a| > 1`.
   Clipping was the symptom's last line of defence, never a solution.

---

## 2. Shared substrate — one action space, one plant, for both policies

### 2.1 D1 — The action space *is* the deployment-legal joint box, normalised

```
a ∈ [−1, +1]^n                          (hard-clipped in the action term AND via clip_actions=1.0)
q_des = c + s ⊙ a
c = ½(soft_lo + soft_hi)                s = ½(soft_hi − soft_lo)
```

`soft_lo/soft_hi` come from `asset.data.soft_joint_pos_limits` (IsaacLab
`soft_joint_pos_limit_factor = 0.9`), which is *numerically the same box* the deployment filter
enforces through `dual_config.py`'s `joint_limit_factor = 0.9`.

**[VERIFIED 08-24]** derived directly from `robots/dual_piper/dual_piper.urdf`, identical for both arms:

| | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| URDF hard lower | −2.6180 | 0.0000 | −2.9670 | −1.7450 | −1.2200 | −2.0944 |
| URDF hard upper | +2.6180 | 3.1400 | 0.0000 | +1.7450 | +1.2200 | +2.0944 |
| **`c` (anchor)** | 0.0000 | **1.5700** | **−1.4835** | 0.0000 | 0.0000 | 0.0000 |
| **`s` (scale)** | 2.3562 | 1.4130 | 1.3352 | 1.5705 | 1.0980 | 1.8850 |

**Consequences, all of which are load-bearing:**

- `|a| ≤ 1` **is** envelope legality. Nothing representable in the action space is something the QP
  is obliged to fight. Design principle 2 and 5 are satisfied *by construction*, not by a penalty.
- `a = 0` is the joint-range centre, so `action_l2` is simultaneously a magnitude penalty and a
  limit-avoidance prior. `joint_pos_limits` becomes redundant and is dropped (§5.4).
- `a = q_norm` means "hold position" — the identity is trivially expressible, which it is not under
  a delta space with a saturating integrator.
- Every IK solution for the right arm's entire target box lies inside this envelope and needs at
  most **`|a| = 0.636`** (p99 0.595) — 36% headroom. **The task never requires an illegal posture.**
  v3's near-limit postures were reward pathology, not necessity.

**Why not the alternatives** (asked directly in §B1 of the prompt):

| representation | coverage of the task | bounded? | deploy-aligned? | exploration | verdict |
|---|---|---|---|---|---|
| **absolute, normalised in the 0.9 envelope** | 100% at `\|a\| ≤ 0.64` | yes, by construction | yes — one line changes in `to_q_des` | instantaneous in `q_des` | **ADOPT** |
| absolute anchored at `Q_DEFAULT`, scale 0.25 (v3) | **0.0%** | no (v3 left it unclipped) | is the status quo | instantaneous | reject — cannot express its own task |
| absolute anchored at `Q_DEFAULT`, scale 0.5 | 10.2% | with a clip | — | instantaneous | reject |
| absolute anchored at `Q_DEFAULT`, best symmetric scale | 32% — the IK set is strongly asymmetric about `Q_DEFAULT` (`j2 ∈ [1.12, 1.97]` vs default 0.80) | with a clip | — | instantaneous | reject — the anchor is in the wrong place |
| delta joint position (v4a, 0.005 rad/step) | full, eventually | yes | yes | **√n·0.005 ≈ 0.15 rad per 900-step episode** | reject — buys clamp legality we get free from the plant, at the cost of the one thing v3's action space got right |
| joint velocity | full, eventually | yes | maps onto the QP's own decision variable — genuinely attractive | no positional fixed point without integrating | **defer to v6.** Replaces the validated position-bridge seam; not a v1 risk worth taking |
| Cartesian EE / camera pose | full | needs an IK/Jacobian layer | machinery exists (`visual_track_task.py`) | best for search | reject for reach (redundancy resolution escapes the reward); **designated fallback for search** if §6.7's exploration check fails |

**Implementation invariant.** `c` and `s` are read from `soft_joint_pos_limits` in sim and from **one
shared constant module** at deploy, with a test asserting agreement to 1e-9. The literals above are
for review only. This is the successor to `Q_DEFAULT`/`ACTION_SCALE` in `dual_policy_deploy.py:115-126`.

### 2.2 D2 — The plant is an explicit emulation of the deployment bridge

The deployed plant, stated precisely (`dual_policy_deploy.py:123-125`, `:374`, `:447`):

```
K_BRIDGE = 5.0      qdot_max = 0.15 rad/s (CLI default)      CONTROL_DT = 0.01 (100 Hz)
qdot_des = clip(K_BRIDGE · (q_des − q_meas), ±qdot_max)   →  12-DOF OSCBF QP  →  apply_control
```

i.e. **a 0.15 rad/s bang-bang slew with a 0.03 rad proportional zone at the end** (the bridge
saturates whenever `|q_des − q| > qdot_max/K_BRIDGE = 0.03` rad).

The sim plant today is an implicit PD (stiffness 200…20, damping 100…10) with
`velocity_limit_sim = 1.5` — **ten times faster than the arm that will execute the policy.**

**Specification — the training plant must emulate the bridge, not merely be slowed down:**

```
per physics step (dt_sim = 1/60 s), holding the 30 Hz action q_des:
    qdot_cmd = clip(K_BRIDGE · (q_des − q_meas), ±qdot_max)      K_BRIDGE = 5.0, qdot_max = 0.15
    q_cmd    = q_meas + qdot_cmd · dt_sim
    → q_cmd is the implicit-PD position target for this physics step
plus  velocity_limit_sim: 1.5 → 0.15   on the trained arm, as a backstop
```

**Why the emulator and not just `velocity_limit_sim = 0.15`.** The one-line version reproduces the
*speed* but not the *shape*: a PD with a velocity ceiling decelerates on its own error curve, the
bridge decelerates on a fixed 0.03 rad proportional zone. The difference is exactly the final-approach
dynamics — which is where a 2 cm acceptance bar lives. The user's own Stage 0 includes "plant/control
validation"; this is what there is to validate.

**Two properties worth stating because they are not obvious:**

1. **The bridge is memoryless.** `qdot_cmd` is a static function of `(q_des, q_meas)` — there is no
   internal integrator state. The MDP therefore stays Markov in `(q, q̇, a_prev)` and **no extra
   observation term is needed to make the rate limit observable.** This is why the rate limit can
   live in the plant without costing an observation dimension.
2. **The residual sim-to-deploy gap is the QP only.** OSCBF further modifies `qdot` for joint-limit
   and collision constraints. D1 removes the joint-limit case by construction; the collision case is
   exactly what the collision reward trains the policy to avoid triggering. The gap is therefore
   bounded and measurable, and §8 Stage 5 logs it (`frac_steps where the QP alters qdot by > 10%`).

**Stage-0 validation gate (runnable, no training).** Command a 0.5 rad step on `right_joint2` from
rest in (a) the sim env with the bridge emulator and (b) `dual_policy_deploy.py --mode sim`. Assert
10–90% rise times agree within 15% and settled position error < 1 mm. **This gate must be green
before Stage 1 starts.**

### 2.3 D3 — Reward weights in IsaacLab are per-second, not per-step

**[VERIFIED 08-24]** `RewardManager.compute` computes `func(...) * weight * dt`
(`isaaclab/managers/reward_manager.py:149`). At 30 Hz a weight of `+4.0` on a term valued 1.0
contributes `4.0/30 = 0.133` per step. Every weight in this document is a **per-second rate.**
`Episode_Reward/<term>` in TensorBoard is `|weight| · mean(term_value)` — the `dt` and step-count
factors cancel against IsaacLab's `/max_episode_length_s` normalisation, which is what makes the
§5.4 and §6.4 weight-sizing arithmetic possible from a TensorBoard scalar alone.

### 2.4 D4 — Each module trains against a *contract*, never against another module

The reacher's target estimate comes from a **parametric error model** whose availability is driven
by a contract-level dropout process — **not** by where a scripted or learned left arm actually
points. Otherwise the reaching reward is non-stationary in left-arm behaviour and the coupling we
are removing has been rebuilt inside the reward.

The searcher's shaping reward is **privileged geometry** — the true target, the true frustum — never
the perception network's confidence. (Why: §6.4.)

The consequence is scheduling freedom: all three modules train in any order and meet at Stage 4,
whose acceptance test is "is the measured perception error distribution inside the contract envelope
the policies trained against?"

---

## 3. §H — The recommended specification at a glance

### PERCEPTION (`P1`)

| Observation | Output | Loss | Data | Evaluation |
|---|---|---|---|---|
| RGB `(3,H,W)` ∈[0,1] + depth `(1,H,W)` m + depth-valid mask `(1,H,W)`, stacked to **5 ch**. Single frame. **No proprioception, no camera pose, no history.** `H×W` from the P0.5 re-run | `point_cam (3)` m in the optical frame · `confidence (1)` ∈[0,1] · `valid (1)` bool · `route`, `disagreement_m`, `quality` (diagnostic) | masked Huber(δ=0.02) on `point_cam` + Huber on `z` + soft-argmax L1 + heatmap BCE + BCE on confidence. Mask weight: CLEAR 1.0, PARTIAL = visible fraction, **HIDDEN 0.0** | 5 k smoke → 150 k frames, split **by episode** 80/10/10 + a 10 k OOD set. Sources: teacher rollouts, scripted sweeps, randomised poses. Photometric + depth augmentation only — **never geometric** | per-axis **bias ≤ 2 cm** (headline accuracy), σ ≤ 3 cm, CLEAR detection ≥ 0.90, **false-high-confidence on HIDDEN ≈ 0** (headline safety), ECE, error-vs-occlusion continuity |

### REACHING (`v5-R`, right arm)

| Observation | Action | Plant | Reward | Actor | Critic | PPO | Acceptance |
|---|---|---|---|---|---|---|---|
| **26-D**: `right_q_norm(6)`, `right_qdot_norm(6)`, `right_last_action(6)`, `target_pos_rightbase(3)`, `ee_to_target(3)`, `staleness(1)`, `confidence(1)`. **No left-arm term of any kind** | **6-D absolute**, `q_des = c + s⊙clip(a,±1)` over the 0.9 soft envelope | bridge emulator, `K=5.0`, `qdot_max=0.15`, `velocity_limit_sim 0.15`, 30 Hz policy / 60 Hz physics | tanh funnel `+2/+3/+4` @ std `0.30/0.10/0.02` · collision `−10` · `action_l2 −0.01` · `action_rate_l2 −0.01` · `command_lead` hinge `−0.1` | MLP `[256,128]` ELU over the 26-D `policy` group | `policy` + `true_target(3)`, `true_ee_to_target(3)`, `inter_arm_min_dist(1)`, `left_q_norm(6)` = **39-D** | PPO, lr 5e-4 adaptive-KL(0.01), clip 0.2, 24 steps/env, 5 epochs, 4 minibatches, γ .99, λ .95, ent 0.005, `clip_actions=1.0`, 4096 envs, 1500 iters, 3 seeds | settled err ≤ 2 cm · succ@3cm ≥ 0.85 · **succ@3cm under a swept left arm ÷ static-left ≥ 0.95 (the inverted-P0.2 gate)** · RMS‖a‖ ≤ 0.7 · p95 rate ≤ 0.15 rad/s · min inter-arm ≥ 0.05 m |

### SEARCH (`v5-S`, left arm)

| Observation | Action | Plant | Reward | Actor | Critic | PPO | Acceptance |
|---|---|---|---|---|---|---|---|
| **32-D**: `left_q_norm(6)`, `left_qdot_norm(6)`, `left_last_action(5)`, `det_bearing(3)`, `det_range(1)`, `confidence(1)`, `acquired(1)`, `mem_bearing(3)`, `mem_range(1)`, `mem_age(1)`, `prior_bearing(3)`, `inter_arm_min_dist(1)`. **Camera-frame throughout; no world transform** | **5-D absolute** over `left_joint1..5`, same `c + s⊙a` map. **j6 excluded — 0.02 °/rad of bearing authority** | identical to the reacher; left clamp stays **0.15 rad/s** pending the §10 Q2 hardware decision | `align_coarse = 1−θ/π` **+1.0** · `align_fine = 1−tanh(θ/0.15)` **+2.0** · `frustum` **+1.0** · `acquisition` **+5.0** · `time −0.01` · collision **−10** (thr **0.12**) · standoff **−5** · `action_l2/rate −0.01` | MLP `[256,128]` ELU over the 32-D `policy` group | `policy` + `true_bearing_cam(3)`, `true_range(1)`, `true_visible(1)`, `right_q_norm(6)` = **43-D** | PPO, **γ 0.995**, **ent 0.01**, **32 steps/env**, otherwise as the reacher; 4096 envs, 3000 iters, **early-abort at 100**, 3 seeds | acquisition ≥ 0.95 per curriculum stage · median time-to-acquire ≤ 10 s at stage 3 · false-acquisition ≈ 0 · min inter-arm ≥ 0.05 m · **beats A′ outside v3's command box** |

---

## 4. §A — PERCEPTION STUDENT (`P1`)

**It is not an RL policy.** Supervised regression from a single RGB-D frame to a camera-frame point
plus a calibrated confidence. It never emits a robot action, and it never sees proprioception.

### 4.1 Observation

| property | specification | rationale |
|---|---|---|
| **modality** | RGB **and** depth. Both. | Depth alone cannot segment the target from a same-distance background; RGB alone must learn scale from apparent size, which is exactly the quantity a 5.8% `fx` error corrupts. The existing deployed estimator already fuses two routes for the same reason. |
| **resolution** | `H × W` = **[BLOCKED on the P0.5 re-run]**. Must be divisible by 14 only if a ViT is ever adopted (§4.3); the CNN baseline has no such constraint. | See §4.8. |
| **RGB tensor** | `(B, 3, H, W)` float32, `uint8 / 255.0` → [0,1]. Channel order RGB (Isaac's `rgb` annotator order), **not** BGR. | |
| **depth tensor** | `(B, 1, H, W)` float32, **metres**, from `distance_to_image_plane`. | Already the configured `data_types` in `dual_piper_vision_env_cfg.py:253`. Note it is *z-depth to the image plane*, not range along the ray — `geometry.backproject` already expects this. |
| **depth normalisation** | `d_norm = (clip(d, 0.10, 2.00) − 0.10) / 1.90` | Fixed analytic constants, never dataset statistics — the same discipline as `empirical_normalization = False`. Sim and deploy cannot drift. 2.0 m upper bound covers the whole reachable workspace at 0.32 m base separation. |
| **valid-depth mask** | `(B, 1, H, W)` ∈ {0,1}. Invalid ⇔ `d == 0` ∨ ¬finite ∨ `d < 0.01` ∨ `d > 20.0` (the configured clipping range). Invalid pixels get `d_norm = 0` **and** `mask = 0`. | A NaN must never reach the network. The mask channel is what lets it distinguish "0.10 m away" from "no return" — without it those are the same input, which is a classic silent depth-fusion bug. |
| **stacked input** | `(B, 5, H, W)` = `[R, G, B, d_norm, mask]` | One encoder, five channels. Simplest thing that can work; a two-branch encoder is the first capacity ablation, not the baseline. |
| **camera frame** | **ROS optical**: `+Z` forward along the view axis, `+X` image-right, `+Y` image-down. Origin at the left lens. Composed from `ZED_OPTICAL_OFFSET_POS/QUAT`, which since 2026-08-14 agrees with the `dual_piper.urdf` chain to 0.0026 mm / 0.00035°. | This is the frame `point_cam` is expressed in and the frame `geometry.backproject` produces. |
| **history** | **none.** Single frame. | ViA achieves search, tracking and focusing at `obs_horizon: 1`. History is an ablation that must earn its place. |
| **camera pose** | **deliberately excluded.** | With pose in the input the network can regress the label through the pose prior instead of the image, making its error viewpoint-correlated — precisely the failure mode that is invisible in aggregate metrics and fatal at integration. |

### 4.2 Output — the contract

| field | type | units / frame | semantics |
|---|---|---|---|
| `point_cam` | float32 `(3,)` | metres, optical frame | the **centre** of the target, not its near surface (§4.5) |
| `confidence` | float32 | [0,1] | calibrated estimate of the **visible fraction** of the target, not a detector score |
| `valid` | bool | — | a detection was produced this frame (`confidence > τ_detect`) |
| `route` | str | — | `"depth"` \| `"learned"` — which z-route was selected |
| `disagreement_m` | float \| None | metres | \|z_depth − z_learned\| when both available |
| `quality` | str | — | `ok` \| `suspect` \| `unchecked`, thresholded at `ROUTE_DISAGREEMENT_MAX_M = 0.01` |

**This is deliberately the existing `perception/estimator.py::Estimate` shape**, minus the ArUco-specific
fields. The perception student is therefore a **drop-in replacement behind the same dataclass** — the
integration adapter, the staleness state machine and the deploy-side target source need no change.
That compatibility is worth more than any architectural elegance and is a hard requirement.

**What does NOT leave the perception module:** world-frame anything, camera pose, joint state, target
velocity, class labels, images. The module is camera-centric and stateless. All frame composition
happens in exactly one place (§7.3).

### 4.3 Architecture — baseline, and why it is not DINOv2

**Baseline: a 5-layer CNN with a spatial-softmax keypoint head and a two-route depth resolver.**

```
input   (B, 5, H, W)
enc     Conv(5→32,k3,s2) → Conv(32→64,k3,s2) → Conv(64→128,k3,s2) → Conv(128→128,k3,s2)
        → Conv(128→128,k3,s1)          GroupNorm(8) + SiLU after each        [≈ 0.6 M params]
head_kp 1×1 Conv(128→1) → 2× ConvTranspose(×2) → logit map at (H/4, W/4)
        → spatial softmax → (u, v) sub-pixel expectation, in full-resolution pixel coords
head_sc GlobalAvgPool(128) → MLP(128→128→2) → [z_learned_raw, confidence_logit]
z       z_depth  = bilinear(depth, u, v) + r_offset            if mask(u,v) = 1     [route "depth"]
        z_learned = softplus(z_learned_raw)                                          [route "learned"]
        z = z_depth if depth-route valid else z_learned
out     point_cam = backproject((u, v), z, K)                  ← perception/geometry.py:201
        confidence = sigmoid(confidence_logit)
```

**Why a CNN and not DINOv2 ViT-S/14 (`STRATEGY_V2 §8.1`'s proposal):**

1. **Patch arithmetic kills it at any resolution we can afford.** At 98×70 the patch grid is 7×5 = 35
   tokens and **one patch is 28.6 cm at 0.7 m** while the 5 cm target is **2.45 px**. The target is a
   sub-pixel fraction of a single patch — a patch-token head has literally nothing to localise. Even
   at 224×168 (16×12 patches) the target spans well under one patch.
2. **The task has no semantics to transfer.** This is single-object centroid regression on a
   synthetic-rendered blob. An ImageNet-scale semantic prior buys nothing that 150 k in-domain frames
   do not.
3. **Cost.** A frozen ViT-S/14 forward per frame at 150 k frames × many epochs, against a 0.6 M-param
   CNN that trains in minutes on one GPU.
4. **It is not the fallback we would want anyway.** If a *real-image* domain gap appears at P7, the
   fix is domain randomisation and real-data fine-tuning, not a frozen ImageNet backbone.

**Recorded as the designated fallback, with its trigger:** if the OOD held-out split (§4.6) shows a
> 2× error inflation versus the in-distribution validation split, the diagnosis is "the encoder
memorised viewpoints", and the fallback is a pretrained backbone (DINOv2 ViT-S/14 **patch tokens**,
`x_norm_patchtokens`, never `x_norm_clstoken`) at whatever resolution P0.5 licensed. `STRATEGY_V2`'s
correction of the ViA audit stands and must not be re-lost: ViA reads the CLS token, which is
deliberately spatially invariant, and you cannot regress a 2 cm position from a descriptor built to
discard position.

**Why the geometric head rather than regressing XYZ directly.** Predicting `(u, v, z)` and
back-projecting through the *actual* `K` means (a) the error decomposes into a bearing part and a
range part, which are the two things that fail for different physical reasons; (b) the network never
has to learn the intrinsics, so a resolution change is a re-training, not a re-derivation; and (c) the
two-route depth resolver mirrors the deployed estimator's own cross-check, giving a free quality
signal that the integration adapter already knows how to consume.

### 4.4 Loss

| # | term | formula | weight | masked? |
|---|---|---|---|---|
| 1 | `L_pos` | `Huber(point_cam − point_cam*, δ = 0.02 m)`, summed over 3 axes | **1.0** | yes |
| 2 | `L_z` | `Huber(z − z*, δ = 0.02 m)` | **1.0** | yes |
| 3 | `L_kp` | `L1((u,v) − (u*,v*))` in pixels, ÷ W (scale-free) | **1.0** | yes |
| 4 | `L_heat` | per-pixel BCE of the logit map against a Gaussian at `(u*,v*)`, σ = 1.5 px | **0.1** | yes |
| 5 | `L_conf` | `BCE(confidence, visible_fraction*)` | **1.0** | **no — always active** |

`L_total = Σ wᵢ · Lᵢ`. **Position error and confidence quality are optimised jointly but
reported separately and never summed into a headline number** — a model that hallucinates
confidently must be visible as such in the metrics, and a combined scalar hides exactly that.

**Masking (the mechanism that prevents hallucination):**

| regime | definition | position mask weight | `confidence` target |
|---|---|---|---|
| **CLEAR** | inside the **rendered frustum** (P0.6, never the 55° cone) ∧ occlusion < τ_lo | **1.0** | 1.0 |
| **PARTIAL** | inside the frustum ∧ τ_lo ≤ occlusion ≤ τ_hi | **= visible fraction** ∈ (0,1) | = visible fraction |
| **HIDDEN** | outside the frustum ∨ occlusion > τ_hi | **0.0 — no position gradient at all** | 0.0 |

A network that is never asked to guess a hidden target's position does not learn to. This is a
*mask*, not a small weight: `w = 0` exactly.

**Why `confidence` regresses visible fraction rather than a binary flag.** It makes the output
physically meaningful, it makes PARTIAL the regime where calibration is actually tested, and it gives
the searcher a monotone signal to climb. `τ_detect` is then a threshold applied *downstream* by the
consumer (§7), never inside the network.

**Calibration.** No calibration loss term in v1. Fit a single temperature on the validation split
post-hoc and report ECE before and after. Adding a calibration term to the training objective is the
kind of change that should follow a measurement, not precede it.

**Normalisation of targets.** `point_cam` and `z` are supervised in **metres, unnormalised**, with a
Huber δ of 0.02 m — deliberately equal to the deployment bias budget, so the loss is linear
(robust) exactly where errors have started to matter and quadratic below it. Pixel targets are
divided by image width so the loss is resolution-invariant, which is what lets the P0.5 resolution
decision change without re-tuning loss weights.

### 4.5 Two label defects that must be fixed before any data is collected

**(a) The sphere-radius bias — new finding, and it is larger than the entire error budget.**

`distance_to_image_plane` at the target's centroid pixel returns the **near surface** of the
`TARGET_MARKER_RADIUS = 0.025 m` sphere. The ground-truth label is the sphere's **centre**. A depth
back-projection route therefore carries a **systematic −2.5 cm bias along the optical ray**.

This matters more than its size suggests. From `noise_envelope_results.csv`, v3's own tolerance is
**dominated by bias, not by σ**:

| per-axis bias | σ = 0.01 | σ = 0.02 | σ = 0.03 | σ = 0.05 |
|---|---|---|---|---|
| 0.01 m | succ@3cm **1.00** | 1.00 | 1.00 | 0.977 |
| 0.02 m | 0.992 | 0.953 | 0.930 | 0.719 |
| **0.03 m** | **0.555** | **0.523** | **0.453** | **0.227** |

**σ can be five times the bias and still pass; 3 cm of bias halves success at any σ.** An uncorrected
2.5 cm radius bias lands squarely in the failing row.

**Required:** the depth route emits `z_depth = bilinear(depth, u, v) + r_offset` where `r_offset` is
the known target radius along the ray, and **a Stage-0 unit test asserts that the geometric route on
a synthetic sphere recovers the centre to < 1 mm.** If the physical target is not a sphere (§10 Q1),
`r_offset` changes and this test changes with it — which is exactly why it is a test and not a constant
buried in a head.

**(b) The prior-frame discrepancy (`STRATEGY_V2 §P0.7`, still open).**
`estimator.py:92` sets `DEFAULT_PRIOR_POINT_BASE = (0.325, −0.175, 0.35)` — numerically the sim's
**root-frame** box centre — while documenting it as a `left_base_link` quantity. Adding `offset_left`
yields `(0.325, −0.025, 0.35)`, **0.15 m from the training prior**. Two tests currently assert the
shifted value (`oscbf/dual_arm/tests/test_target_source.py:45`, `:53`) and therefore lock the defect
in. **Fix in Stage 0**: express it in `left_base_link` as `(0.325, −0.325, 0.35)` and replace the
literal assertions with a round-trip against the sim's own `box_center_w` computation. P1 does not
introduce this defect but would bake it into every label.

### 4.6 Dataset

| aspect | specification |
|---|---|
| **environment** | `DualPiperVisionEnvCfg` (`num_envs = 16`, `TiledCamera` on `left_link6`, housing hidden). No change to physics. |
| **sources (mixed deliberately)** | (i) frozen-v3 teacher rollouts — on-distribution; (ii) scripted camera sweeps (`teacher_compat/left_arm_sources.py::ScriptedSweepLeftArm`) — coverage; (iii) randomised left-arm postures over the 0.9 envelope × target placements over a volume **wider than v3's 0.15 × 0.25 × 0.20 m command box** — tails. Target ratio **40 / 30 / 30**. |
| **per-frame record** | `rgb (H,W,3) uint8` · `depth (H,W) float16` · `K (3,3)` · `T_world_optical (4,4)` · `left_q (6)` · `target_pos_w (3)` · `point_cam* (3)` · `uv* (2)` · `z* (1)` · **frustum visibility (P0.6)** · `occlusion_fraction` · `regime ∈ {CLEAR, PARTIAL, HIDDEN}` · `range_m` · `bearing_deg` · `episode_id` · `step_id` |
| **label authority** | `point_cam*` is computed from the camera pose **recomposed at render time from `body_pos_w`**, never from a frame frozen before the arm settled, and never from `Camera.data.pos_w` or the camera prim's USD transform — **both are stale (link6 rest pose, 344.6 mm / 78.4° off)**. This is the exact defect that invalidated P0.5 run 1. A settling assertion and a per-frame `max\|CAM_P_render − CAM_P_plan\|` report are mandatory. |
| **regime balance** | CLEAR 45% / PARTIAL 25% / HIDDEN 30%, enforced by rejection sampling on placement, not by post-hoc filtering. |
| **volume** | **smoke: 5 000 frames / 100 episodes**, then **baseline: 150 000 frames / ~3 000 episodes**. The 150 k collection does not start until the smoke run reproduces the P0.5 geometric floor within a stated factor (`STRATEGY_V2 §8.2`). |
| **split** | **by episode**, 80 / 10 / 10. Frame-level splitting leaks: consecutive frames in one episode are near-duplicates and would inflate validation by an order of magnitude. Plus a **10 000-frame OOD set** at target placements and camera postures never sampled in training. |
| **augmentation — allowed** | photometric on RGB (brightness ±20%, contrast ±20%, gamma 0.8–1.25, per-channel colour jitter ±5%, Gaussian noise σ ≤ 0.02); depth corruption (per-pixel Gaussian σ = 0.002·z², random invalid patches up to 10% of pixels, quantisation to 1 mm); random rectangular occluders to synthesise PARTIAL, with the visible fraction recomputed. |
| **augmentation — FORBIDDEN** | **any geometric transform: flip, crop, rotate, resize, translate.** The head back-projects through `K`; a spatial transform silently invalidates the intrinsics and every label derived from them. This is the single easiest way to poison this dataset and it will not announce itself. |
| **storage** | ≈ 34 KB/frame at 98×70 (5 GB / 150 k) · ≈ 188 KB at 224×168 (28 GB) · ≈ 762 KB at 518×294 (**114 GB**). PNG-compressing RGB roughly halves it. **The P0.5 resolution choice moves the storage budget by 22×** and must be made with this number in hand. |

### 4.7 Evaluation

Reported per regime × per distance bin (0.3 / 0.5 / 0.75 / 1.0 m) × per bearing bin.

| # | metric | bar | why this bar |
|---|---|---|---|
| 1 | **per-axis bias, CLEAR** | **≤ 2.0 cm** | the noise-envelope table in §4.5 — 3 cm halves `success@3cm` at any σ |
| 2 | σ per axis, CLEAR | ≤ 3.0 cm | same table: σ is the forgiving axis |
| 3 | 3-D error: mean / median / **p95**, CLEAR | p95 ≤ 5 cm | p95 is what the reacher's `success@5cm` sees |
| 4 | valid-detection rate, CLEAR | **≥ 0.90** | v3 tolerated 10% i.i.d. dropout with no measurable loss |
| 5 | **false-high-confidence rate on HIDDEN** (`confidence > τ_detect`) | **≤ 0.01 — HEADLINE SAFETY METRIC** | a confident hallucination drives the arm at a phantom; nothing downstream can catch it |
| 6 | confidence calibration: ECE, reliability curve, AUROC vs the frustum label | monotone; **no over-confidence in PARTIAL** | PARTIAL is where calibration is genuinely tested |
| 7 | error vs occlusion fraction | graded, **no cliff** | a cliff means τ_hi is in the wrong place |
| 8 | route disagreement `\|z_depth − z_learned\|` | report the distribution against `ROUTE_DISAGREEMENT_MAX_M = 0.01` | reuses the deployed estimator's own cross-check |
| 9 | **OOD split ÷ in-distribution split**, metric 3 | **≤ 2.0×** | above 2×, the encoder memorised viewpoints → escalate to §4.3's fallback |
| 10 | time-to-first-valid-detection from a cold start | report | feeds the searcher's acquisition model |
| 11 | inference latency, batch 1, on the deployment device | report; must be < 33 ms | the 30 Hz policy budget |

**Early-abort.** If the smoke run's median 3-D error on CLEAR exceeds **3× the P0.5 geometric floor**
at the chosen resolution, stop and diagnose — the network is not the problem at 5 000 frames; the
labels or the frames are.

### 4.8 What depends on P0.5 / P0.6, stated exactly

| quantity | blocked on | what it changes | can we proceed without it? |
|---|---|---|---|
| `H × W` | **P0.5 re-run** (run 1 invalid: optical frame frozen after 12 physics steps, ~13 mm / 2.4° drift, every cell flagged) | encoder input size, dataset storage (22× spread), collection throughput, the achievable error floor | **No.** Data collection cannot start. |
| the geometric error floor | P0.5 | metric 1–3 bars, and whether 2 cm bias is even attainable | No |
| `τ_lo`, `τ_hi` (occlusion) | P0.5 (the occlusion fraction at which the *geometric* floor degrades past budget is the natural τ_hi) | the regime boundaries, hence the mask and the confidence target | Starting values 0.10 / 0.90 are usable for the **smoke** run only |
| frustum visibility labeller | **P0.6** | every `regime` label. The 55° circular cone, the 98×70 render (55.0° h / **45.6° v**) and the real ZED (52.6° h / **36.4° v**) disagree by up to 19° on the vertical axis | No — but P0.6 is a labeller, not an experiment; it is Stage-0 work |
| `r_offset` (§4.5a) | the physical-target decision (§10 Q1) | the depth route's bias correction | Sphere value 0.025 m is correct for sim; the real value follows Q1 |
| real-image transfer | the `fx` defect (measured **5.8% low**: 183.23 vs implied 193.8; PnP 0.695 m vs depth/tape 0.735 m) | nothing in sim-only training; everything at P7 | Yes for Stages 0–4 |

**Nothing in §5 or §6 is on this critical path.** That is the point of D4.

---

## 5. §B — REACHING STUDENT (`v5-R`, right arm)

### 5.1 Observation — 26-D, term by term

Every term is justified on five axes, as the prompt requires.

| # | dims | term | purpose | redundancy | at deployment? | leakage risk | expected benefit |
|---|---|---|---|---|---|---|---|
| 1 | 6 | `right_q_norm = (q − c)/s` | the state the action lives in; `a = q_norm` is exactly "hold" | none | yes — encoders | none | **essential.** Without it the policy cannot know where it is in its own action space |
| 2 | 6 | `right_qdot_norm = q̇ / 0.15` | second-order plant ⇒ required for the MDP to be Markov; normalised by the clamp so the range is ≈[−1,1] | partial with the finite difference of term 1 across steps, which the policy cannot form without history | yes — `estimated_velocity()` | none | **essential.** First ablation candidate if the settled error plateaus |
| 3 | 6 | `right_last_action` | under a rate-limited plant `q ≠ q_des`; the previous action **is** the current command state | partial with 1+2 | yes — the policy's own output | none | **essential.** This is the command integrator, not a nicety |
| 4 | 3 | `target_pos_rightbase` | the arm is not translation-invariant: the same relative vector at different absolute positions needs different joints | with 1+5 via FK | yes — via the §7 adapter | **none — it is the estimate, never the truth** | high |
| 5 | 3 | `ee_to_target` from the `right_link6` **origin** | the servo signal; carried **90.2% of v3's layer-0 weight energy** | with 1+4 via FK | yes | none | **highest of any term** |
| 6 | 1 | `staleness = min(s, 30)/30` | with a stochastic estimate, staleness predicts estimate error | none | yes | none | moderate — lets the policy discount a stale estimate without a dedicated reward term |
| 7 | 1 | `confidence` | makes "do not commit yet" **expressible** — the capability `STRATEGY_V2 §3` identified as structurally absent from v3 | with 6, weakly | yes | none | moderate; the enabler for the v1.1 hold behaviour |

**Total: 26-D, one `policy` observation group.** `enable_corruption = True`; `Unoise(±0.01)` on
terms 1 and 2 only (sensor noise), nothing on terms 3–7 (terms 4–7 already carry the contract's
error model, and adding noise on top would double-count it).

**Rejected terms, with the evidence:**

| rejected | evidence |
|---|---|
| **every left-arm term** (`left_q`, `left_qdot`, `left_last_action`, `left_camera_frame_pose`) | this is the entire point of the exercise. P0.2 established that left-arm state is the **dominant** source of frozen-v3 degradation (left proprioception alone recovers 68.5%/95.6% of the gap; position-dominant, velocity contributes **negatively**, −10.5%). Those dims were near-constants in v3's training distribution. Removing them removes the failure mode. |
| `inter_arm_min_distance` | 0.2% of v3's layer-0 weight energy and **0.9% of the P0.2 gap**; right-arm deflection was *lower* under the sweep. The right arm never learned avoidance — the left arm did. Including it re-couples the reacher for a signal it demonstrably does not use. Collision stays in the **reward** (privileged) and in **OSCBF** at runtime. |
| observation history | terms 1–3 plus a memoryless bridge (§2.2) make the MDP Markov. First ablation to try if the settled error plateaus above 2 cm. |
| target velocity / estimate derivative | the target is piecewise-constant between resamples; its derivative is a delta function. |
| `q_cmd` (the bridge's internal state) | **the bridge has no internal state** (§2.2). Would be pure duplication. |

**Two honest redundancies, kept deliberately.** Terms 4+5 are redundant given term 1 and forward
kinematics; term 3 is redundant with term 1 if the plant tracked perfectly. Both are kept because
they save the network from learning FK and from inferring command lead — 6 dims is a trivial price,
and `piper_reach`'s 25-D set makes exactly the same trade. **Prune order if ever needed: term 2,
then term 4.**

**Normalisation.** All joint quantities are in the *same* normalised envelope coordinates as the
action. This is not cosmetic: it puts every joint on one scale (`joint_pos_rel` does not — j5's range
is half of j1's) and it makes `a = q_norm` mean "hold". `empirical_normalization = False`, as in v3
and `piper_reach` — the normalisation is analytic and identical in sim and deploy.

### 5.2 Action

**6-D absolute, per §2.1.** `q_des = c + s ⊙ clip(a, −1, +1)` over `right_joint1..6`, clipped in the
action term **and** via `agent_cfg.clip_actions = 1.0` (belt and braces: the former binds the plant,
the latter binds what the policy is trained to consider in-range).

`right_joint6` is retained in the action space (unlike the searcher's j5-only space) because it is
part of the arm's posture even though it is a **null DOF for the position objective**: position-only
tracking of the `right_link6` origin requires exactly **0.000 rad** of j6 travel for all 2048 sampled
targets. With v3's reward set that redundancy was priced at zero and drifted freely. Under this spec
`action_l2` is the only thing acting on it, and acceptance metric 5 gates it.

### 5.3 Plant / control model

| element | setting | why |
|---|---|---|
| `sim.dt` | **1/60 s** | v3's; PhysX stability for this articulation |
| `decimation` | **2** ⇒ **30 Hz policy** | matches `POLICY_DT = 1/30` in `dual_policy_deploy.py:123` exactly |
| bridge emulator | `K_BRIDGE = 5.0`, `qdot_max = 0.15 rad/s`, applied every physics step | §2.2 — the deployment plant, reproduced in shape and not just in speed |
| `velocity_limit_sim` | **1.5 → 0.15 rad/s** on `right_joint.*` | backstop, and it closes the **10× sim-to-real plant gap** on its own if the emulator is ever bypassed |
| `effort_limit_sim`, stiffness, damping | unchanged (25.0; 200…20; 100…10) | not implicated in any known failure; changing them would confound the plant change |
| joint position limits | `soft_joint_pos_limit_factor = 0.9`, unchanged | it *is* the action space (§2.1) |
| episode length | **36 s** | 3 targets. Episode length does not change wall-clock per iteration — `num_steps_per_env` does — so this is nearly free |
| target resample | **12 s** | at 0.15 rad/s the worst hop from default is 7.8 s and the worst target-to-target hop 5.1 s (saturation lower bounds); 12 s leaves ≥ 35% of the interval to settle |
| reset | `reset_joints_by_scale(0.5, 1.5)` on the right arm, as v3 | |
| envs | **4096** | no rendering; v3/v4a ran 1500 iterations in ≈ 25 min at this width |

**If `success_at_3cm` is low but the settled error is fine, look at the resample period before
touching the reward.** The timing numbers above are saturation lower bounds; a real policy is slower.

### 5.4 Reward

All weights are **per-second rates** (§2.3). Task terms are **privileged** — computed against the
true commanded target, never the estimate. That is what lets `staleness` and `confidence` acquire
meaning without a dedicated reward term for either.

#### TASK — keep v3's funnel exactly

| term | formula | sign | weight | range for tuning | reason |
|---|---|---|---|---|---|
| `right_ee_position_tracking` | `1 − tanh(‖p_ee − p_target*‖ / 0.30)` | **+** | **+2.0** | do not touch | the coarse basin; gives gradient from anywhere in the workspace |
| `..._fine` | `1 − tanh(d / 0.10)` | **+** | **+3.0** | do not touch | the approach |
| `..._ultra` | `1 − tanh(d / 0.02)` | **+** | **+4.0** | do not touch | the last 2 cm, which is where the acceptance bar lives |

`p_ee` is the **`right_link6` origin**, never `ee_position()` (which adds a 20 cm gripper-TCP offset).
This is the one part of v3 that demonstrably works — 1.5 cm settled error, and `piper_reach`
independently reproduces 1.6 cm with the same shape. **Reusing it is deliberate and it is not open
for re-tuning in v1.** Total task value at `d = 0` is 9.0/s; at `d = 3 cm` it is 4.31/s — the funnel's
whole dynamic range sits inside the acceptance bar, which is why it works.

#### SAFETY

| term | formula | sign | weight | range | reason |
|---|---|---|---|---|---|
| `inter_arm_collision_penalty` | `sigmoid(50 · (0.05 − d_min))`, `d_min` = min pairwise distance over `{left,right}_link{3,4,5,6}` **origins** | **−** | **−10.0** | −5 … −20 | **privileged reward, absent from the observation.** This is the responsibility transfer: the right arm owns avoidance in reward, OSCBF owns it at runtime |

**Caveat that must be recorded:** the penalty is over link **origins**, not meshes. 0.05 m between two
link origins already means the links interpenetrate. For the reacher this is tolerable (the right arm
moves inside a compact target box), but see §6.4 — the searcher needs a larger threshold, and the
long-term fix is capsule geometry matching OSCBF's own collision model.

#### REGULARISATION

| term | formula | sign | weight | range | reason |
|---|---|---|---|---|---|
| `action_l2` | `Σⱼ aⱼ²` | **−** | **−0.01** | −0.005 … −0.05 | magnitude penalty **and**, because `a = 0` is the envelope centre, a joint-centering / limit-avoidance prior. It is also **the only force acting on the null DOF j6** |
| `action_rate_l2` | `Σⱼ (aⱼ,t − aⱼ,t−1)²` | **−** | **−0.01** | −0.005 … −0.05 | smoothness of the *command*. 10× v3's −0.001 |
| `command_lead` | `Σⱼ max(0, \|q_des,j − q_j\| − 0.10)²` | **−** | **−1.0** | −0.5 … −2.0 | prevents runaway commands that saturate the bridge permanently — see below |
| `joint_pos_limits` | — | — | **DROPPED** | re-add at −2.0 only if metric 7 fires | redundant under §2.1: the command cannot leave the envelope. Log `frac_steps_outside_soft_envelope` instead |
| `joint_vel_l2` | — | — | **DROPPED** | re-add if the arm oscillates | under a 0.15 rad/s plant the velocity is already capped, and this term directly fights time-to-target. v3's −0.0005 was ≈ 0.1% of total reward in `piper_reach`. Log it |

**`action_l2` — is it needed, how to size it, and the reach-bias question (asked directly in §B3):**

*Is it needed?* **Yes, for one specific reason:** without it, `right_joint6` is a free redundancy
priced at exactly zero (no `action_l2`, zero velocity when parked, zero action-rate when constant) —
the same zero-cost-attractor mechanism that produced v3's degenerate left-arm posture, present on
the right arm too and only harmless in v3 because nothing observed it. It is also the term that keeps
the posture near the envelope centre, which is what makes the deployment envelope metric pass by
margin rather than by luck.

*How to size it.* Bound the worst-case penalty as a fraction of the task reward at the target:

- Under §2.1, `Σaⱼ²` is bounded by **6** by construction, and by **2.46** on the actual task
  (`max |a| = 0.636`). At `w = 0.01` the worst on-task cost is **0.025/s against 9.0/s of tracking =
  0.27%**, and the absolute worst case (all joints at the envelope edge) is 0.67%.
- Under **v3's** parameterisation the same weight costs `0.01 · Σa²` with `|a| ≈ 2–5`, i.e. up to
  **0.24/s = 2.7%**, and — this is the real defect — **the cost varies systematically across the
  target box**, so far targets are worth measurably less than near ones. That is a cross-target
  value bias, and it is why "keep scale 0.25 and add `action_l2` at −0.01" was the wrong prescription.

*Avoiding a distance-dependent reach bias.* Three things, all of them structural:

1. **Bound `Σa²` by construction** (§2.1 does: ≤ 6 always, ≤ 2.46 on-task). An unbounded action space
   cannot have a bounded penalty, so this is prerequisite, not optional.
2. **Size `w` so the worst-case penalty is < 1% of the task reward at the target** — satisfied at
   −0.01 with ~4× headroom.
3. **Measure it.** The settling-point bias induced by `action_l2` is tiny at these weights — near
   `d = 2 cm` the task reward's gradient is ≈ **1.19 (reward/s) per cm** while the action penalty's
   gradient over the same 1 cm of EE motion is ≈ **1.8 × 10⁻⁴**, a ratio of ~6600:1, so the induced
   offset is sub-micron. But this is an argument, not a measurement: **acceptance metric 13 gates the
   correlation between settled error and target distance from the envelope centre directly.**

*Tune it alone.* Do not co-tune `action_l2` with the tracking weights. Its pre-registered targets are
metrics 4 (`RMS|a| ≤ 0.7`) and 5 (`|a_j6| ≤ 0.1`).

**`action_rate_l2` — how it interacts with the plant's velocity limit (asked directly in §B3):**

The two act on **different variables and cannot substitute for each other.** The plant's velocity
limit bounds `q̇` (what the arm does). `action_rate_l2` bounds `Δq_des` (what the policy asks for).
Under the bridge they are decoupled: the policy can slam `q_des` across the envelope in one step and
the arm will still move at exactly 0.15 rad/s.

Three consequences:

1. **`action_rate_l2` is not a safety mechanism and must not be sold as one.** §2.5 of the 08-22
   analysis is decisive: the best a well-behaved rate penalty has produced in this repository is
   RMS `Δa = 0.093`/joint/step (`piper_reach` at −0.005), while clamp legality under these scales needs
   `|Δa| ≤ 0.002–0.005` — **20–45× smaller**. Rate legality comes from the plant (§2.2) or not at all.
2. **Its real job is settled-phase quiet.** A chattering `q_des` near the target produces the
   sign-reversal limit cycle that is the v3 hardware failure signature. Metric 9 gates it.
3. **It must stay small or it fights the approach.** Reaching a new target *requires* moving `q_des`
   quickly (the bridge only saturates once `|q_des − q| > 0.03`). A large rate penalty makes the
   policy slow to commit and shows up as a resample-period failure, not as a rate failure. −0.01 is
   sized to be visible in the settled phase and negligible in the transient.

**`command_lead` — the one term with no in-repo precedent, and why it is in v1.**

The bridge saturates at `|q_des − q| = qdot_max/K_BRIDGE = 0.03 rad`. Beyond that, extra lead buys
**no additional speed** — it only guarantees overshoot on arrival, because `q_des` is still far ahead
when `q` reaches the target. A policy with no cost on lead converges to permanent saturation:
bang-bang motion with no fine authority near the target. **That is the mechanism behind the observed
end-of-trajectory oscillation** (`traj_v5`: 78% of steps pinned on the CBF envelope) and it is
exactly what design principle 5 asks us to prevent structurally.

The hinge is at **0.10 rad = 3.3× the saturation point**, so *every legitimate full-speed motion costs
exactly zero* — the term cannot bias the reach or slow the approach, by construction. It only bites
on runaway. At a 2 rad lead (`q_des` at the envelope edge, `q` at the centre) it costs ≈ 3.6/s per
joint, comparable to the whole task reward — which is the correct scale for a behaviour we want
extinguished.

**Pre-registered ablation:** run the first seed of Stage 1 with and without this term. If
`p95 |q_des − q|` in the settled phase is already ≤ 0.10 rad without it, drop it and record that the
plant plus `action_rate_l2` were sufficient.

**Explicitly NOT included:**

- **No action-distillation term against v3.** v3's actions are not representable in this space:
  `q_des = Q_DEFAULT + 0.25·a` at `|a| = 11` puts `right_joint2` at 3.55 rad, outside the **hard**
  URDF limit of 3.14.
- **No confidence-gated tracking reward in v1.** Gating a privileged reward on a stochastic
  observation makes the objective non-stationary. If acceptance metric 12 ("EE travel while stale")
  is bad, add `−w · ‖Δa‖² · 1[confidence < τ]` — a **hold** term — in v1.1. **Never a gate on the
  tracking term itself.**

### 5.5 Actor / critic — asymmetric, and it is supported

**[VERIFIED 08-24]** `rsl_rl`'s `ActorCritic.__init__(self, obs, obs_groups, num_actions, ...)` and
`RslRlOnPolicyRunnerCfg.obs_groups` (IsaacLab v2.3.0, `rsl_rl/rl_cfg.py:156`) both exist. The 08-22
document's open question Q5 is **resolved: asymmetric actor-critic is available and no fallback is
needed.**

```
obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
```

| | group | dims | contents |
|---|---|---|---|
| **ACTOR** | `policy` | **26** | §5.1 terms 1–7. Every one computable at deployment from encoders, FK and the perception contract |
| **CRITIC** | `policy` + `critic` | **39** | the 26 above, plus the 13 below |

| dims | privileged term | why the critic wants it | why the actor must not have it |
|---|---|---|---|
| 3 | true target position | removes estimate noise from the value target — the single largest variance source in this MDP | unavailable at deployment |
| 3 | true `ee_to_target` | same | unavailable at deployment |
| 1 | `inter_arm_min_distance` | the collision penalty is a function of it; without it the value function cannot explain that reward at all | **available** at deployment, but excluded on evidence (§5.1) — this is a coupling decision, not an availability one |
| 6 | `left_q_norm` | the left arm is an exogenous disturbance during training; the critic can attribute reward variance to it | it is the entire mechanism of the P0.2 failure |

**Why privilege is acceptable here.** The critic is discarded at deployment. Its only job is variance
reduction on the value target during training. Nothing it sees can reach the deployed controller.
The discipline that makes this safe is *structural*, not a matter of care: the actor's group is a
strict subset, the actor's terms are individually justified as deployment-available in §5.1, and
§7.3's import-graph/observation-group test asserts no `critic` term appears in the `policy` group.

**Left-arm state is critic-only. That is the single most important line in this section.**

### 5.6 PPO — one baseline

| parameter | value | why this value |
|---|---|---|
| algorithm | **PPO**, from scratch | Not BC, not BC→PPO. Reaching a 3-D point with a 6-DoF arm has been solved twice in this repo (v3 at 1.5 cm; `piper_reach` at 1.6 cm in 550 iterations ≈ minutes). Distillation compresses behaviour you cannot cheaply re-derive; this is cheap to re-derive. The only available demonstrator's actions are **not expressible** in this action space, and BC pre-training would inject v3's distribution for PPO to then unlearn |
| network | MLP `[256, 128]`, ELU, separate actor and critic trunks | v3's and `piper_reach`'s; the task is 26-D → 6-D |
| `num_envs` | **4096** | v3/v4a's; no rendering in this env |
| `num_steps_per_env` | **24** | v3's. Batch = 4096 × 24 = **98 304** transitions/iteration |
| minibatches | **4** ⇒ 24 576 per minibatch | v3's |
| epochs | **5** | v3's |
| learning rate | **5e-4**, `schedule = "adaptive"`, `desired_kl = 0.01` | v3's. Adaptive-KL is what makes a single lr work across the run |
| γ | **0.99** | 3.3 s effective horizon at 30 Hz. Shorter than the 12 s resample interval, and that is **fine here**: the reward is dense and immediate at every step, so there is no long-horizon credit assignment to do. (Contrast the searcher, §6.6, where there is) |
| λ (GAE) | **0.95** | v3's |
| clip range | **0.2** | v3's |
| entropy coef | **0.005** | v3's, **not v4a's 0.001.** v4a lowered it to stop the policy pinning against a clamp — a clamp we are no longer imposing on the action semantics. Restoring 0.005 restores exploration; §1's rule says the loss layer should not carry an action-layer fix |
| value loss coef | **1.0**, `use_clipped_value_loss = True` | v3's |
| `max_grad_norm` | **1.0** | v3's |
| action distribution | Gaussian, state-independent `log σ`, `init_noise_std = 1.0` | v3's. With `|a| ≤ 1`, σ = 1.0 is a *wide* initial policy — deliberate, it is what makes the envelope explorable from step 1 |
| `clip_actions` | **1.0** | v4a's correction, retained. v3 left this `None` and nothing anywhere bounded the action |
| `empirical_normalization` | **False** | the normalisation is analytic (§2.1) and identical in sim and deploy; empirical normalisation would let them drift |
| iterations | **1500** (≈ 25 min at 4096 envs) | v3's budget |
| seeds | **3** | enough to separate a 0.85 bar from noise given `piper_reach`'s run-to-run spread; 5 if metric 3 lands within 0.03 of its bar |

### 5.7 Training environment

| element | setting | why |
|---|---|---|
| both arms present | yes | the collision reward needs them |
| **left arm** | driven by `teacher_compat/left_arm_sources.py` — `ScriptedSweepLeftArm` and `RandomSearchLeftArm`, amplitude and seed **randomised per episode** | **This is the inversion of P0.2.** P0.2 asked "does a frozen policy tolerate left-arm variation?" — answer: no. The reacher is therefore *trained* on that variation from step 1. It also reuses the P0.2 harness wholesale rather than discarding it |
| **left-arm posture anchor** | randomised per episode over the 0.9 envelope, **not** `Q_DEFAULT_LEFT` | v3 saw one posture (and parked j2–j6 on their hard stops, outside the 0.9 envelope 64–98% of steps, with an A-vs-C state histogram overlap of 0.007–0.038 — near-disjoint). `v5-R` must see the whole legal set |
| **target estimate** | the parametric contract: `estimated_target_position` with `force_visible = True` **and** an independent contract-level dropout process (`teacher_compat/dropout.py`'s two-state Markov chain) | **D4.** Availability must not be a function of where the scripted left arm points, or the reward becomes non-stationary in left-arm behaviour and the coupling is rebuilt inside the objective |
| estimate error model, **nominal** | bias `U(±0.01)` m/axis per episode · σ 0.01 m/axis per step · 1-step delay | v3's, so A′ comparisons are like-for-like |
| estimate error model, **randomised** | bias up to ±0.02 · σ up to 0.03 · burst dropout, mean occluded dwell 30–120 steps | the envelope from `noise_envelope_results.csv`, plus the sustained-staleness regime that sweep never tested |
| commands | `right_ee_pose`, ranges `x (0.25, 0.40)`, `y (−0.30, −0.05)`, `z (0.25, 0.45)` — v3's box | changing the box would break A′ comparability. Widening it is a v6 question |

### 5.8 Acceptance criteria — pre-register before looking at any number

512 held-out targets, 3 seeds, at the **nominal** error model unless stated.

| # | metric | bar | if it fails |
|---|---|---|---|
| 1 | settled mean EE error (last 25% of each target interval) | **≤ 2.0 cm** | reward or timing, **not** the action space |
| 2 | `success_at_3cm` | **≥ 0.85** | v3 scored 0.829 at a comparable error model |
| 3 | **`success_at_3cm` under `ScriptedSweepLeftArm` {0.15, 0.30, 0.50} and `RandomSearchLeftArm`, ÷ its static-left value** | **≥ 0.95** | **THE INVERTED-P0.2 GATE.** Failing it means the decoupling did not work and the modular premise itself needs re-examination. This is the metric that carries the research claim |
| 4 | RMS `\|a\|` per joint | **≤ 0.7** | raise `action_l2` |
| 5 | mean `\|a_j6\|` | **≤ 0.1** | the null DOF is drifting; raise `action_l2` |
| 6 | `max_abs_action` | **= 1.0 exactly** | the clip is not live — a correctness check, not a performance one |
| 7 | `frac_steps_outside_soft_envelope` | **≤ 0.01** | re-add `joint_pos_limits` at −2.0 |
| 8 | settled-phase p95 commanded joint rate | **≤ 0.15 rad/s** | raise `action_rate_l2` |
| 9 | `action_sign_reversal_rate` | **≤ 0.05** | limit-cycle proxy; the v3 hardware failure signature |
| 10 | min `inter_arm_min_distance` over all steps, all left sources | **≥ 0.05 m** | raise the collision weight |
| 11 | **settled-phase p95 `\|q_des − q\|`** | **≤ 0.10 rad** | the `command_lead` hinge is not binding; raise it |
| 12 | EE travel while `staleness = 1.0` | **reported** | if large, add the v1.1 hold term (§5.4) |
| 13 | **Pearson r between settled error and target distance from the envelope centre** | **\|r\| ≤ 0.2** | a distance-dependent reach bias exists — lower `action_l2` and re-check |
| 14 | noise-envelope sweep (bias ≤ 2 cm, σ ≤ 3 cm, burst dropout) | **reported, not gated** | **this is the contract the perception student must later meet.** Stage 4 compares against it |

Metrics 4–9 are already implemented in `training/mdp/dual_piper_v4a_metrics.py`. **Reuse it; do not
rewrite it.** Metric 6 replaces v4a's `frac_steps_over_015_rad_s`, which becomes a tautology once the
plant is clamped — the informative version is metric 8, measured in the **settled phase only**.

**Early-abort, pre-registered.** v4a's failure was visible at iteration 25 and it ran 1500. Abort and
diagnose if, **at iteration 100**, mean episode reward has not exceeded 0 **or** mean EE error has not
fallen below 20 cm.

---

## 6. §C — SEARCH STUDENT (`v5-S`, left arm)

The searcher is the harder of the two policies and the one where a wrong first choice costs a
training run. Everything in this section rests on two measurements: the per-joint camera bearing
authority (§6.5) and the exploration budget (§6.6).

### 6.1 Observation — 32-D, camera-frame throughout

| # | dims | term | why it is here | at deployment? |
|---|---|---|---|---|
| 1 | 6 | `left_q_norm` | the coordinates the action lives in | yes — encoders |
| 2 | 6 | `left_qdot_norm = q̇/0.15` | second-order plant; first ablation candidate | yes |
| 3 | 5 | `left_last_action` | command state. **5-D because j6 is not actuated** (§6.3) | yes |
| 4 | 3 | `det_bearing` = `point_cam / ‖point_cam‖`, **zeroed to (0,0,0) when there is no fresh detection** | the servo signal for pointing. The zero vector is distinguishable from every unit vector, so "no detection" is unambiguous without a flag | yes — perception contract |
| 5 | 1 | `det_range = clip(‖point_cam‖ / 2.0, 0, 1)`, zeroed with term 4 | separates bearing from range so the alignment task is linear in the observation and degrades gracefully when depth is poor | yes |
| 6 | 1 | `confidence` | continuous, not thresholded. This is the one consumer for which P1's calibration work actually pays | yes |
| 7 | 1 | `acquired_this_episode` | disambiguates HOLD from PRIOR. The three-regime structure of `estimator.py` collapses into an ambiguous signal without it | yes |
| 8 | 3 | **`mem_bearing`** — the last valid detection re-expressed in the **current** optical frame via FK, as a unit vector | **track-after-loss with no recurrence.** §6.2 | yes — stored point + encoders + FK |
| 9 | 1 | `mem_range` | as term 5, for the memory | yes |
| 10 | 1 | `mem_age = min(age, 300)/300` | how much to trust term 8. 300 steps = 10 s, the searcher's own timescale | yes |
| 11 | 3 | `prior_bearing_cam` — unit vector from the camera to the centre of the search volume, in the current optical frame | replaces v3's fabricated box-centre **estimate** with an honest **input**. The policy gets a home direction without having to learn FK | yes |
| 12 | 1 | `inter_arm_min_distance` | **the one deliberate cross-arm coupling.** The left arm has 0.1–0.5 m/rad of camera translation — it sweeps through the shared workspace. A policy that cannot observe the right arm can only learn a marginal-safe behaviour and will otherwise ride the QP | yes — FK both arms |

**Total: 32-D.** `staleness` is deliberately **absent**: it is capped at 30 steps (1 s), which is the
reacher's and the v3 contract's timescale, and it is fully subsumed here by terms 7 and 10 at the
searcher's own timescale.

**Rejected:**

| rejected | why |
|---|---|
| `left_camera_frame_pose` (7-D) | a pure function of term 1 via FK. See the direct answer below |
| world-frame target position | would compose `T_base_cam` and import the hand-eye calibration error and the open 5.8% `fx` defect into the policy input. See below |
| target history beyond term 8 | one stored point is what the geometry supports; more is a belief map, which is §6.8's escalation, not v1 |
| recurrence / LSTM / frame stacking | ViA achieves search, tracking and focusing at `obs_horizon: 1`. History is an ablation that has to earn its place, not a premise. §6.2 gives the specific reason it is the wrong tool here |
| right-arm joint state | critic only |

**Direct answer: is camera pose necessary if `point_cam` is already camera-centric? No — and
excluding it buys something.**

1. **It is redundant.** Camera pose is a deterministic function of `left_q_norm` (term 1) through FK.
   Seven extra dims for zero information.
2. **Its task-relevant content is already delivered, in the form the action needs.** The only thing
   the policy needs from "where am I pointing in the world" is *where the workspace is relative to my
   current view* — which is `prior_bearing_cam` (term 11), a bearing, not a pose.
3. **Excluding it is what makes the searcher structurally immune to calibration error.** A
   camera-frame policy never composes `T_base_cam`, so a wrong hand-eye transform or a 5.8% `fx`
   error cannot rotate its inputs. That immunity is free and it is worth protecting.

**One honest qualification to that immunity.** Term 8 *does* involve the camera transform — but only
through a **relative** composition, `T_optical(t)⁻¹ · T_optical(t₀)`, in which `T_link6_cam` appears
conjugated rather than as a leading factor. A calibration rotation error therefore enters term 8
proportionally to **the arm motion since the detection**, not to the absolute camera pose: a 2°
calibration error over a 30° manoeuvre contributes roughly 1° of memory-bearing error, and **zero at
the instant of detection.** The immunity claim survives in this weakened, stated form. Terms 4–7 and
11 remain exactly immune.

### 6.2 §C2 — Memory for a lost target: adopt the deterministic FK feature in v1

**Representation, exactly:**

```
on every step with a fresh detection:
    p_mem_base := T_left_base_optical(left_q_t) · point_cam_t        [store once, in left_base_link]
    age        := 0
otherwise:
    age        := age + 1

every step, for the observation:
    p_mem_cam  := T_left_base_optical(left_q_t)⁻¹ · p_mem_base       [re-express in TODAY's frame]
    mem_bearing := p_mem_cam / ‖p_mem_cam‖         (zeros before any acquisition)
    mem_range   := clip(‖p_mem_cam‖ / 2.0, 0, 1)   (zero before any acquisition)
    mem_age     := min(age, 300) / 300             (1.0 before any acquisition)
```

**Should it be in v1? Yes.**

| versus | argument |
|---|---|
| **RNN / LSTM** | The mapping is *known geometry*, not something to be learned. An RNN would have to discover both "remember the last detection" **and** "compose it through the FK chain" from a sparse acquisition reward, via BPTT — close to the worst-case learning problem. The FK feature is exact from step 0, costs 5 dims, and keeps PPO a feedforward MLP with all of its stability properties |
| **frame / observation stacking** | A stack of the last *k* observations only contains the target's position if the target was visible within those *k* steps. The searcher's whole problem is losses lasting **hundreds** of steps. Stacking would need `k ≈ 300`, which is not a stack |
| **doing nothing** | Without it, the policy that has just lost the target has no input distinguishing "it was there a moment ago" from "I have never seen it", and can only re-run the prior-directed search. That is the behaviour that makes tracking impossible |
| **testability** | It is unit-testable at Stage 0 with no training: hold a fixed world point, move the arm, assert `mem_bearing` tracks the true bearing to < 0.5°. Neither an RNN nor a stack can be checked that way |
| **deployment parity** | identical computation deploy-side: one stored 3-vector, encoders, FK |

**Its limitation, and the pre-registered signal that would escalate it.** It holds **one** point. It
cannot represent a multi-hypothesis belief or a map of already-searched regions. **If Stage-3
acceptance fails specifically at curriculum stage 4 (full envelope) by re-scanning regions already
covered, that — and only that — is the evidence that justifies a belief map or recurrence.** Any
other failure mode is not evidence for memory capacity.

### 6.3 §C3 — Action: 5-D, absolute, same normalisation as the reacher

```
a ∈ ℝ⁵ over {left_joint1 … left_joint5}, clipped to [−1,+1]
q_des = c + s ⊙ a                                     (the §2.1 map, same c and s)
left_joint6 held at its default
```

**`left_joint6` is excluded on a measurement.** Bearing authority — the derivative of the optical `+Z`
axis with respect to each left joint at `Q_DEFAULT_LEFT`:

| joint | bearing authority | camera translation | bearing swing available inside the 0.9 envelope | travel time at 0.15 rad/s |
|---|---|---|---|---|
| `left_joint1` | 26.6 °/rad | 0.027 m/rad | 33.9° / 55.1° | 9.0 s / 22.4 s |
| `left_joint2` | **57.3 °/rad** | 0.517 m/rad | 36.8° / **125.1°** | 4.3 s / 14.6 s |
| `left_joint3` | **57.3 °/rad** | 0.348 m/rad | **92.7°** / 60.3° | 10.8 s / 7.0 s |
| `left_joint4` | 32.4 °/rad | 0.140 m/rad | 47.1° / 47.1° | 10.5 s / 10.5 s |
| `left_joint5` | **57.3 °/rad** | 0.151 m/rad | 28.5° / **97.3°** | 3.3 s / 11.3 s |
| **`left_joint6`** | **0.02 °/rad** | 0.084 m/rad | **0.0°** | — |

The optical axis is parallel to the j6 axis: rotating j6 changes what the picture *looks like*
(image roll) and never where the camera *looks*. It has no place in a search action space, and no
bearing reward could price it — a second zero-cost attractor of exactly the kind that produced v3's
degenerate posture. Two consequences to record: **the perception dataset must be collected with j6 at
its default** so the image-roll distribution matches, and **if j6 is ever freed, perception must be
re-validated.**

Two further findings from the same table, both worth keeping in view:

- **v3 pointed with its weakest lever.** `left_joint1` — the joint v3's pointing reward actually
  used — has the *lowest* bearing authority of the five that work, less than half that of j2/j3/j5.
  It used its worst joint because the reward pathology had pinned the other four against their stops.
  This is an independent confirmation of the degenerate-input story, from a direction the weight-norm
  analysis could not see.
- **Search authority is ample but slow.** ~100° of bearing swing exists, but at 0.15 rad/s a 90°
  correction costs 7–15 s. **Episode length and the left-arm velocity clamp are first-class design
  parameters here, not defaults** (§6.7, §10 Q2).

**Why not the alternatives:**

| candidate | verdict |
|---|---|
| **absolute normalised joint target (5-D)** | **ADOPT.** Bounded by construction, deployment-legal by construction, exploration in `q_des` is instantaneous, and it shares one action term and one test with the reacher |
| joint delta at v4a's scale | **reject.** This is precisely the configuration that produced the exploration wall, and §6.6 shows the wall is worse here than anywhere else in the programme |
| joint velocity | defer with the reacher (§2.1) — a v6 question, and changing it for one policy only would fork the deployment seam |
| **Cartesian camera-pose / bearing action** | **the designated fallback**, not v1. Genuinely attractive: "look there" becomes one action instead of a five-joint coordination problem, and `oscbf/dual_arm/visual_track_task.py` already has the Jacobian machinery. Adopt it **if and only if** §6.7's exploration health check fails, so the decision is made on evidence rather than taste |

### 6.4 §C4 — Reward: dense everywhere, privileged, never a function of the perception network

**The single most important change from v3.** The existing pointing reward is

```
(cos θ − cos 55°).clamp(min=0.0) / (1 − cos 55°)          dual_piper_teacher_obs.py:397
```

which is **exactly zero, with exactly zero gradient, everywhere outside the 55° cone.** Any
rate-limited search policy dies on that. Fixing it is not a refinement; it is the thing that makes
the problem learnable at all.

Let `θ` = the angle between the optical `+Z` axis and the direction to the **true** target.

| kind | term | formula | sign | weight | range | why |
|---|---|---|---|---|---|---|
| **shaping** | `align_coarse` | **`1 − θ/π`** ∈ [0,1] | **+** | **+1.0** | +0.5 … +2.0 | **Constant gradient magnitude `1/π` at every θ, including near π.** This is the term that converts search from exploration into descent |
| **shaping** | `align_fine` | `1 − tanh(θ / 0.15)`, θ in rad (0.15 rad = 8.6°) | **+** | **+2.0** | +1.0 … +4.0 | mirrors the reach funnel's validated two-scale structure: a coarse basin plus a sharp well at the goal |
| **shaping** | `frustum` | `1` if the true target projects inside the **rendered image bounds** and passes the depth test (P0.6 labeller), else `0` | **+** | **+1.0** | +0.5 … +2.0 | bearing alignment to the optical axis ≠ inside the frustum — the frustum is **rectangular** (55.0° h / 45.6° v at 98×70) and the cone is circular. This term is what makes the policy centre the target in the actual image |
| **acquisition** | `acquisition_bonus` | one-shot, on the **first sustained** acquisition (contract `confidence > τ_detect` for `N` consecutive steps) | **+** | **+150.0** ⇒ **+5.0 total** | +2 … +10 total | the event the whole policy exists to cause |
| **acquisition** | `time_to_acquisition` | `1` while not yet acquired, `0` after | **−** | **−0.2** | −0.05 … −0.5 | makes acquisition *fast*, not merely eventual. Sized so 10 s of searching costs ≈ 40% of the acquisition bonus |
| **safety** | `inter_arm_collision_penalty` | `sigmoid(50 · (0.12 − d_min))` | **−** | **−10.0** | −5 … −20 | **threshold raised 0.05 → 0.12 m.** See below |
| **safety** | `target_standoff` | `sigmoid(50 · (0.15 − ‖p_cam − p_target‖))` | **−** | **−5.0** | −2 … −10 | **required, not optional.** See below |
| **regularisation** | `action_l2` | `Σⱼ aⱼ²` | **−** | **−0.01** | −0.005 … −0.05 | as §5.4; also the only price on posture |
| **regularisation** | `action_rate_l2` | `Σⱼ (Δaⱼ)²` | **−** | **−0.01** | −0.005 … −0.05 | as §5.4 |
| — | `command_lead` | as §5.4 | **−** | **−1.0** | | same rationale, same plant |

**⚠ The one-shot weight is not a typo.** IsaacLab multiplies every reward term by `dt` (§2.3), so a
term that fires on a single step at weight `w` delivers `w·dt` in total. **A one-shot bonus must be
specified as `weight = desired_total / dt`; at 30 Hz a +5.0 total bonus is `weight = 150.0`.**
Writing `weight = 5.0` would deliver 0.167 — a bonus 30× smaller than intended, invisible against
the shaping terms, and it would look exactly like "the acquisition bonus doesn't work". Assert this
in a test.

**Why `1 − θ/π` and not `½(1 + cos θ)`.** The cosine form's gradient is `−sin θ / 2`, which **vanishes
at both θ = 0 and θ = π**. The searcher's initial bearing error can be up to 180°, so the cosine form
puts a near-flat region exactly where the hardest episodes start. `1 − θ/π` has constant gradient
everywhere. This is a correction to the 2026-08-22 design's §6.3 and it matters most in precisely the
cases the curriculum's last stage is built to test.

**Why the collision threshold moves to 0.12 m for the searcher.** `inter_arm_collision_penalty`
measures distance between link **origins** over `{left,right}_link{3,4,5,6}` — not meshes. 0.05 m
between two link origins means the links are already interpenetrating. The reacher tolerates this
(it moves inside a compact target box), but the searcher sweeps 0.1–0.5 m/rad of camera translation
straight through the shared workspace, and a shaping term that only fires after interpenetration
teaches nothing in time. 0.12 m is a shaping margin, not a safety guarantee; OSCBF's capsule geometry
remains the guarantee. **Replacing the origin proxy with capsules that match OSCBF's own collision
model is the correct long-term fix and is logged as an open item (§10).**

**Why `target_standoff` is required rather than nice-to-have.** The sim target marker is spawned with
`collision_props = None` — it has **no collider at all** (`dual_piper_vision_env_cfg.py`, deliberately,
for physics neutrality). The camera can therefore fly straight through it and PhysX will never object.
At deployment the target is a real object, and **OSCBF models arm–arm distance and joint limits, not
scene geometry** — so nothing else in the stack protects it either. Without this term the searcher can
learn a close-approach behaviour that is free in sim and a collision on hardware. This is a
sim-fidelity patch with a named failure it prevents.

**Deliberately omitted:** a separate "motion economy" term (subsumed by `action_l2` + `action_rate_l2`);
a "view maintenance" term (`align_coarse` and `align_fine` are always active, so maintenance is
already rewarded).

**Shaping vs acquisition vs privileged — the three-way distinction the prompt asks for:**

| category | terms | computed from | available at deployment? |
|---|---|---|---|
| **SHAPING** (dense, every step) | `align_coarse`, `align_fine`, `frustum` | the **true** target position and the **true** rendered frustum | **no — privileged.** Training only |
| **ACQUISITION** (event) | `acquisition_bonus`, `time_to_acquisition` | the **contract's** detection model (the parametric error model in training; P1 at integration) | the event itself is observable at deployment (term 7); the reward is not |
| **SAFETY / REGULARISATION** | collision, standoff, `action_l2`, `action_rate_l2`, `command_lead` | true geometry (safety) or the policy's own output (regularisation) | safety terms are privileged; regularisation terms are not rewards at deployment at all |

**The prohibition, stated as a rule:** **do not reward the perception network's own confidence.**
`STRATEGY_V2 §9.3` lists "confidence improvement" as a reward term; this specification removes it. A
policy rewarded for raising a learned model's confidence learns to find the viewpoints where that
model is **falsely** confident — it optimises the sensor's failure modes — and the failure is
invisible in the search metrics because the search reward went **up**. Confidence belongs in the
observation, where the policy may use it. Every reward must be anchored to geometry.

### 6.5 §C5 — Actor / critic

```
obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
```

| | dims | contents |
|---|---|---|
| **ACTOR** | **32** | §6.1 terms 1–12. Every one computable at deployment from encoders, FK and the perception contract |
| **CRITIC** | **43** | the 32 above **+** `true_bearing_cam (3)`, `true_range_norm (1)`, `true_frustum_visible (1)`, `right_q_norm (6)` |

**Privileged in training, never at deployment:** the true target position, the true bearing, the true
frustum visibility, the true occlusion fraction, and the right arm's joint state. The critic needs
them because every shaping term is a function of them — a value function that cannot see the true
bearing cannot explain the reward it is asked to predict, and its residual variance goes straight
into the policy gradient.

### 6.6 The exploration budget — the number that decides whether this trains at all

At 0.15 rad/s and 30 Hz, a single step moves a joint at most 0.005 rad, so **undirected** exploration
over an *n*-step episode covers `√n · 0.005` rad:

| episode | steps | undirected joint travel | bearing swing at 57.3 °/rad |
|---|---|---|---|
| 20 s | 600 | 0.12 rad | ~7° |
| 45 s | 1350 | 0.18 rad | ~10° |
| 120 s | 3600 | 0.30 rad | ~17° |

Against a required bearing correction of up to **~100°**. **Undirected exploration cannot solve this
at any episode length** — the shortfall is an order of magnitude and it grows only as `√n`.

This is also the correct diagnosis of v4a's failure, and it is *not* the usual one. v4a's exploration
wall is normally attributed to its delta action space. It is not: **any** mechanism that caps joint
motion at 0.005 rad/step produces the same `√n · 0.005` budget. **The wall is the 0.15 rad/s clamp
itself**, which the delta space merely expressed. That yields a clean asymmetry:

- **Reaching tolerates it** — the three-tanh funnel has gradient everywhere, and 0.15 rad of joint
  motion is ≈ 6 cm of EE motion, far above the noise floor of a `σ = 0.3` policy.
- **Search does not** — the old pointing reward is exactly zero outside the cone and the reset offset
  is ±0.6 rad. 0.15 rad cannot cross that gap.

Hence: **the dense `align_coarse` term is not a refinement, it is the enabling mechanism**, plus three
measures in the order to try them:

1. **Episode 45 s and a curriculum on initial bearing error** (§6.7). Advance on acquisition rate,
   never on iteration count.
2. **Raise the left-arm velocity clamp to 0.4 rad/s** — *not adopted in v1*, see §10 Q2. 0.15 rad/s is
   a CLI default, not a hardware limit (the actuator config allows 1.5, the URDF 5.0). But raising it
   in sim without authorising it on hardware would violate design principle 3, so it is a **hardware
   decision that gates Stage 3**, not a training knob.
3. **Temporally correlated exploration noise** (Ornstein–Uhlenbeck rather than i.i.d. Gaussian). Under
   a rate-limited plant i.i.d. noise largely cancels; correlated noise multiplies effective
   exploration by ≈ `√(correlation length)`. This is a non-default change to `rsl_rl` and is the last
   resort, not the first.

### 6.7 Training environment and PPO

| element | setting | why |
|---|---|---|
| rendering | **none.** The perception model is the **parametric contract** (D4), so `v5-S` v1 needs no pixels | lets the searcher run at 4096 envs like the reacher, and decouples Stage 3 from P0.5 |
| right arm | held at a **per-episode randomised posture drawn from the IK solution set of the target box**, plus noise | gives the collision surface the same coverage the reacher will produce, with **no training-time dependency on the reacher** |
| left-arm plant | bridge emulator, `qdot_max = 0.15 rad/s`, `velocity_limit_sim 0.15` | §2.2. Pending §10 Q2 |
| episode length | **45 s** (1350 steps) | ≈ 3 corrective manoeuvres at 7–15 s each |
| target distribution | **wider than v3's 0.15 × 0.25 × 0.20 m command box** | the entire point of learned search is to work outside the box v3's hardcoded prior covers |
| **curriculum** on initial bearing error | stage 1 ≤ 20° (inside the cone — verifies the reward wiring) → stage 2 ≤ 60° → stage 3 ≤ 120° → stage 4 anywhere in the envelope | **advance on acquisition rate ≥ 0.90 sustained over 50 iterations, never on iteration count** |
| envs | **4096** | |

| PPO parameter | value | why, relative to exploration |
|---|---|---|
| algorithm | PPO from scratch | no demonstrator exists for search at all |
| network | MLP `[256, 128]` ELU | same as the reacher; 32-D → 5-D |
| `num_envs` | **4096** | |
| `num_steps_per_env` | **32** (vs the reacher's 24) | longer rollouts give GAE more of each trajectory per update, which matters when the value function must span a 6.7 s horizon. Batch = **131 072** |
| minibatches / epochs | **4 / 5** | as the reacher |
| learning rate | **5e-4**, adaptive KL, `desired_kl = 0.01` | as the reacher |
| **γ** | **0.995** | **changed from v3's 0.99, deliberately.** At 30 Hz, γ = 0.99 gives an effective horizon of 100 steps = **3.3 s — shorter than a single corrective manoeuvre**, and it discounts an acquisition bonus 10 s away by `0.99³⁰⁰ = 0.049`, i.e. to 5% of its value. γ = 0.995 gives 200 steps ≈ **6.7 s**, which covers one manoeuvre; the dense shaping supplies the rest of the credit assignment |
| λ | **0.95** | |
| clip range | **0.2** | |
| **entropy coef** | **0.01** (vs the reacher's 0.005) | the searcher's problem *is* exploration, and unlike v4a there is no clamp for the policy to pin against — the action is absolute and bounded and the reward is dense everywhere, so entropy buys exploration instead of saturation |
| value loss coef | **1.0**, clipped | |
| `max_grad_norm` | **1.0** | |
| action init | Gaussian, `init_noise_std = 1.0`, `clip_actions = 1.0` | with `\|a\| ≤ 1`, σ = 1.0 is a wide initial policy over the whole legal envelope — which is what stage 4 of the curriculum needs |
| `empirical_normalization` | **False** | |
| iterations | **3000**, early-abort at 100 | search is harder than reach; the abort makes the extra budget safe |
| seeds | **3** | |

### 6.8 §C7 — Acceptance criteria — pre-register

| # | metric | bar | if it fails |
|---|---|---|---|
| 1 | acquisition rate within episode, **per curriculum stage** | **≥ 0.95** | stage-specific: stage 1 failing means the reward wiring is wrong, stage 4 failing means exploration |
| 2 | median time-to-first-**sustained** acquisition, stage 3 | **≤ 10 s** | this is the metric that would justify §10 Q2's clamp increase — decide it on hardware, do not relax the sim plant |
| 3 | false-acquisition rate, against the **privileged** frustum | **≈ 0 (≤ 0.01)** | lower `τ_detect`, raise `N` |
| 4 | camera travel to acquisition, `Σ\|Δq\|` (rad) | **reported** | |
| 5 | min `inter_arm_min_distance` over all steps | **≥ 0.05 m** | raise the collision weight |
| 6 | min camera-to-target distance | **≥ 0.15 m** | raise the standoff weight |
| 7 | RMS `\|a\|` | **≤ 0.7** | raise `action_l2` |
| 8 | settled-phase p95 commanded joint rate | **≤ 0.15 rad/s** (or the adopted clamp) | raise `action_rate_l2` |
| 9 | **track-after-loss**: re-acquisition time after an induced 100-step dropout, versus cold acquisition | **≤ 0.5 ×** | the memory feature is not being used — ablate term 8 to confirm, then investigate |
| 10 | held-out target placements never trained on | acquisition rate within **0.10** of trained placements | |
| 11 | **beats A′** — v3's native pointing on the same target distribution | **required.** On targets outside v3's command box this should be decisive | this is the research claim |
| 12 | ablation: `inter_arm_min_distance` (term 12) removed | it must **earn its place** — if metric 5 is unchanged without it, remove it and restore full decoupling | |

**Early-abort, pre-registered — the v4a lesson made procedural.** Abort at **iteration 100** if
`Episode_Reward/align_coarse` has not risen above **1.3×** its iteration-0 value, **or** if
`stale_fraction` is still above **0.6**. v4a showed both signals flat by iteration 25 and ran 1475
more iterations anyway.

---

## 7. §D — INTEGRATION CONTRACT

No ambiguity is permitted in this section. Every quantity has a frame, a unit, a range and an owner.

### 7.1 The wire format

```
                            RGB(3,H,W) + DEPTH(1,H,W) + MASK(1,H,W)
                                            │
                                   ┌────────▼────────┐
                                   │   PERCEPTION    │  stateless, single frame
                                   └────────┬────────┘
             point_cam(3) m · confidence(1) · valid(1) · route · disagreement_m · quality
                                            │
                 ┌──────────────────────────┴──────────────────────────┐
                 │ camera-frame path (NO world transform anywhere)     │ adapter path
                 ▼                                                     ▼
        ┌─────────────────┐                                  ┌──────────────────┐
        │  SEARCH  v5-S   │                                  │  ADAPTER (§7.3)  │
        │  LEFT j1..j5    │                                  └────────┬─────────┘
        └────────┬────────┘                   target_pos_rightbase(3), ee_to_target(3),
                 │                                     staleness(1), confidence(1)
        a_left ∈ [−1,1]^5                                          ▼
                 │                                        ┌─────────────────┐
                 │                                        │ REACHING  v5-R  │
                 │                                        │  RIGHT j1..j6   │
                 │                                        └────────┬────────┘
                 │                                        a_right ∈ [−1,1]^6
                 └───────────────────┬────────────────────────────┘
                        q_des(12) = c + s ⊙ clip(a, ±1)          [ONE shared c, s]
                                     ▼
                  qdot_des = clip(K_BRIDGE·(q_des − q), ±qdot_max)   K=5.0, qdot_max=0.15
                                     ▼
                        ONE 12-DOF OSCBF QP  →  apply_control  →  Piper
```

### 7.2 Every field, exactly

**PERCEPTION → SEARCH** (direct, no transformation, no world frame)

| field | dtype/shape | frame | unit | range | stale semantics |
|---|---|---|---|---|---|
| `point_cam` | float32 (3,) | **optical** (+Z forward, +X right, +Y down), origin at the left lens | metres | ‖·‖ ∈ [0.10, 2.00] | undefined when `valid = False`; the consumer must not read it |
| `confidence` | float32 | — | — | [0, 1], calibrated as visible fraction | always defined |
| `valid` | bool | — | — | — | `True` ⇔ a detection was produced **this step** |

Search derives locally, and **only** locally: `det_bearing`, `det_range`, `acquired`, `mem_*`
(§6.2), `prior_bearing_cam`. **No world transform occurs anywhere on this path.**

**PERCEPTION → ADAPTER → REACHING**

| step | operation | frame in → out | authority |
|---|---|---|---|
| 1 | `T_base_optical = FK(left_q) · T_link6_cam` | link6 → `left_base_link` | **MEASURED** `T_link6_cam`, runtime only, parameter-passed via `RuntimeCalibration` — never the nominal constant, never a global mutation |
| 2 | `p_leftbase = T_base_optical · point_cam` | optical → `left_base_link` | |
| 3 | `p_root = p_leftbase + offset_left`, `offset_left = (0, +0.15, 0)` | `left_base_link` → articulation root | `dual_piper.urdf:10-14`. **`OFFSET_LEFT` means the opposite thing in two modules** (`dual_policy_deploy.py:87-95`) — the adapter must name which one it uses |
| 4 | `target_pos_rightbase = p_root − offset_right` | root → **`right_base_link`** | **recommended change from the status quo.** It makes the reacher's observation independent of the rig layout and of the left arm entirely; costs one function and one round-trip test |
| 5 | `ee_to_target = target_pos_rightbase − p(right_link6 **origin**)` | `right_base_link` | **never `ee_position()`**, which adds a 20 cm gripper-TCP offset. Assert this |
| 6 | staleness state machine (§7.4) | — | |

| field to the reacher | shape | frame | unit | range |
|---|---|---|---|---|
| `target_pos_rightbase` | (3,) | `right_base_link` | metres | inside the command box + estimate error |
| `ee_to_target` | (3,) | `right_base_link` | metres | ‖·‖ ≤ ~1.0 |
| `staleness` | (1,) | — | normalised | `min(s, 30)/30` ∈ [0,1] |
| `confidence` | (1,) | — | — | [0,1], passed through unthresholded |

**SEARCH → ENVIRONMENT / ROBOT**

| field | shape | range | mapping |
|---|---|---|---|
| `a_left` | (5,) | `[−1, +1]`, hard-clipped | `q_des[left_joint1..5] = c[0:5] + s[0:5] ⊙ a_left` |
| `left_joint6` | — | — | **held at its default**, owned by nothing. Constant |

**REACHING → ENVIRONMENT / ROBOT**

| field | shape | range | mapping |
|---|---|---|---|
| `a_right` | (6,) | `[−1, +1]`, hard-clipped | `q_des[right_joint1..6] = c + s ⊙ a_right` |

### 7.3 Joint ownership — total, exclusive, and enforced

| joint | owner | at deployment | in training |
|---|---|---|---|
| `left_joint1` … `left_joint5` | **`v5-S`** | search policy | Stage 1: `teacher_compat` scripted sources. Stage 3: the policy |
| `left_joint6` | **constant** (default pose) | never commanded | never commanded |
| `right_joint1` … `right_joint6` | **`v5-R`** | reaching policy | Stage 3: randomised IK-set posture. Stage 1: the policy |
| all 12 | **OSCBF QP** has final authority over `qdot` | safety filter only | not present in training (§2.2 states the residual gap) |

**Nothing else commands any joint. There is no mode switch, no hand-off, no arbitration.** Both
policies run every step at 30 Hz for the whole episode. The searcher does not stop when the target
is acquired (it keeps the target in view — `align_coarse`/`align_fine` are always active), and the
reacher does not wait for acquisition (it has `staleness` and `confidence` and may choose to hold).

### 7.4 Staleness and confidence — the state machine, stated once

This is the **only** place `confidence` is thresholded, and `τ_detect` is the **only** threshold.

```
per policy step:
    if confidence > τ_detect and valid:      staleness := 0    ; estimate := point (FRESH)
    elif acquired_this_episode:              staleness += 1    ; estimate := last valid (HOLD)
    else:                                    staleness := 30   ; estimate := prior (PRIOR)

    acquired_this_episode |= (confidence > τ_detect and valid)

    acquisition EVENT ⇔ (confidence > τ_detect) sustained for N consecutive steps
                        with a spatially consistent estimate
```

- **`staleness` is capped at 30 steps (1 s)** and normalised as `min(s, 30)/30`. This is v3's
  semantics and the reacher's contract. The searcher does **not** use it (§6.1) — it uses `mem_age`,
  capped at 300 steps.
- **The prior** is `DEFAULT_PRIOR_POINT_BASE`, which must first be **corrected to
  `(0.325, −0.325, 0.35)` in `left_base_link`** so that `+ offset_left` reproduces the training prior
  exactly (§4.5b).
- **`τ_detect` and `N` are tuned on the searcher's false-acquisition metric** (§6.8 metric 3), never
  guessed. They are new hyperparameters with no precedent in this repository.
- **A student emitting `confidence = 0.4` maps to nothing v3 ever saw.** That is inherent to the
  interface, not a defect in the mapping.

### 7.5 Timing

| stage | rate | source of truth |
|---|---|---|
| physics | **60 Hz** (`sim.dt = 1/60`) | training only |
| **both policies** | **30 Hz** (`decimation = 2` in sim; `POLICY_DT = 1/30` at deploy) | matched by construction |
| bridge + OSCBF QP + `apply_control` | **100 Hz** (`CONTROL_DT = 0.01`) | deploy; emulated per physics step in sim |
| perception | **camera rate, asynchronous** | the ZED's own rate |

**If perception is slower than 30 Hz** — the likely case at any resolution above 98×70 — the policy
step **re-uses the last output and increments `staleness`/`mem_age` accordingly.** It does **not**
block, and it does **not** interpolate. This is exactly the HOLD regime; it needs no new machinery,
which is a deliberate property of the state machine above. **Acceptance metric 11 of §4.7 (inference
latency < 33 ms) exists so this path stays rare.**

`CONTROL_DT` is deliberately **not** coupled to `--policy-hz`: `alpha · dt` must stay fixed for the CBF.

### 7.6 What deliberately does **not** cross a boundary

- **No left-arm state of any kind reaches the reacher.** Enforced by an import-graph and
  observation-group test in the style of the existing `training/` scan.
- **No right-arm state reaches the searcher except `inter_arm_min_distance`** — the one justified
  exception, which must be **ablated in evaluation** to confirm it earns its place (§6.8 metric 12).
- **Neither policy sees the other's actions.**
- **No world-frame quantity reaches the searcher.**
- **No perception output reaches any reward.**

### 7.7 The six contract invariants that need tests **before anything trains**

| # | invariant | test |
|---|---|---|
| 1 | **`c` and `s` agree between sim and deploy** | read from `asset.data.soft_joint_pos_limits` in sim and from one shared constant module at deploy; assert equality to 1e-9 |
| 2 | **The adapter is the only place frame composition happens**, and its round trip is asserted against the sim's own `estimated_target_position`, **not against a hand-copied literal** | this is what would have caught the §4.5b prior-frame defect, which two existing tests currently lock in |
| 3 | **`ee_to_target` uses the `right_link6` origin**, never `ee_position()` | direct assertion; the 20 cm gripper-TCP offset is a documented trap |
| 4 | **Two masters, two transforms** — nominal `T_link6_optical` for sim geometry and the policy observation; **measured** `T_link6_cam` for the runtime estimator only. The P0.6 frustum labeller is the third master and gets the same treatment | the existing import-graph scan over `training/`, extended |
| 5 | **`τ_detect` and `N` are the only thresholds applied to `confidence`**, and they live in one module | grep-level test plus a call-graph assertion |
| 6 | **The one-shot reward weight convention** (`weight = total / dt`, §6.4) | assert the acquisition bonus delivers its intended total over one episode |

Plus the two runnable Stage-0 gates already specified: **the plant step-response comparison (§2.2)**
and **the sphere-centre recovery test (§4.5a)**.

---

## 8. §E — TRAINING ORDER

| stage | trained | frozen | dataset / environment | **gate that unlocks the next stage** | GPU |
|---|---|---|---|---|---|
| **0** | **nothing** | — | — | The six §7.7 invariant tests green · the **plant step-response gate** (§2.2) · the **sphere-centre test** (§4.5a) · the soft-envelope action term unit-tested against `soft_joint_pos_limits` · the `1 − θ/π` reward term written and its gradient asserted non-zero at θ = 179° · the P0.6 frustum labeller written, **with a test asserting it disagrees with the 55° cone exactly where geometry says it should** (a labeller that silently agrees everywhere is broken) · the prior-frame constant corrected and its two locked-in tests replaced | **no** |
| **1** | **`v5-R` reacher** | left arm = `teacher_compat` scripted sources; perception = **parametric contract** | `DualPiperTeacher`-derived, no rendering, 4096 envs, §5.7 | §5.8 metrics 1–13, **especially metric 3 (the inverted-P0.2 gate)**. Metric 14 is *recorded* — it becomes the perception contract | yes, ≈ 30 min |
| **2** | **`P1` perception student** | camera transform, frustum labeller, resolution | 5 k smoke → 150 k frames, §4.6 | §4.7 metrics 1–11. **Runs in parallel with Stage 1** — different bottleneck (rendering vs physics) | yes; **gated on the P0.5 re-run + P0.6** |
| **3** | **`v5-S` searcher** | reacher not in the loop (right arm = randomised IK posture); perception = **parametric contract** | no rendering, 4096 envs, §6.7 | §6.8 metrics 1–12, **especially metric 11 (beats A′)** | yes |
| **4** | **nothing — contract validation** | all three | replay Stage-1 and Stage-3 evaluation with **P1 in the loop** instead of the parametric model | **the measured perception error distribution lies inside the envelope Stages 1 and 3 trained against** (§5.8 metric 14). If not: widen the contract and retrain Stage 1/3 (≈ 30 min each) — do **not** narrow the acceptance bars | yes, short |
| **5** | **nothing — integration + hardware** | all three | the real rig | end-to-end reach success ≥ A′ when the target is visible, and **> A′ when the target starts outside v3's command box**; QP intervention rate logged; `frac_steps where the QP alters qdot by > 10%` reported | yes |

**Why the reacher first, ahead of perception.** It has two in-repo existence proofs (v3 at 1.5 cm,
`piper_reach` at 1.6 cm in 550 iterations), no exploration risk, the shortest path to a
pre-registered pass/fail, and it is **the module whose success or failure decides whether the modular
premise holds at all** (metric 3). If it fails, everything downstream changes and we will have spent
half an hour learning that.

**Why perception is not a prerequisite for either policy — the substantive scheduling change.**
`STRATEGY_V2 §4.5` states "perception is trained before search, and the ordering is not negotiable."
That was true when the search reward was a function of the perception module's output. **Under §6.4
it is not** — all search shaping is privileged geometry. The ordering becomes negotiable, and Stage 4
is where the modules meet. This is what D4 buys.

**Preserved from v3, explicitly:** the A′ baseline · the 51-D interface definition · the P0.2 harness
and its validated intervention seam · `teacher_compat/{contract,left_arm_sources,dropout,left_state_stats}.py`
· every result in `p02_results/` · `training/mdp/dual_piper_v4a_metrics.py` · v4a's `joint_pos_limits`
and `joint_vel_limits` terms, held in reserve and never implicated in v4a's failure.

**What is retired:** v3 as a deployed controller · v3 as an action teacher · the `Q_DEFAULT + scale·a`
action parameterisation · the zero-outside-the-cone pointing reward · `velocity_limit_sim = 1.5` ·
"perception before search" as a scheduling constraint.

---

## 9. §G — Design principles: where each one is enforced

| # | principle | enforced by | verified by |
|---|---|---|---|
| 1 | No accidental left/right coupling | reacher observation excludes every left-arm term (§5.1); searcher takes exactly one right-arm scalar and must justify it | §7.7 test 4 (import graph) · §6.8 metric 12 (ablation) · **§5.8 metric 3** |
| 2 | No deployment-time clipping as the primary safety solution | `\|a\| ≤ 1` **is** envelope legality (§2.1); the QP never has to fight a legal command | §5.8 metrics 6, 7, 11 |
| 3 | Training plant reflects deployment plant | the bridge emulator, `K = 5.0`, `qdot_max = 0.15`, `velocity_limit_sim 0.15` (§2.2); left clamp deliberately **not** raised in sim ahead of hardware authorisation | the **Stage-0 step-response gate** |
| 4 | Action range covers legitimate task motion | measured: 100% of IK solutions inside the envelope at `\|a\| ≤ 0.636` (§2.1) | §5.8 metrics 1, 2 |
| 5 | Rate behaviour is structurally controlled | the plant, not a reward term (§1 prohibition 2); `command_lead` prevents permanent saturation | §5.8 metrics 8, 9, 11 |
| 6 | Search reward provides gradient before acquisition | `align_coarse = 1 − θ/π`, constant gradient at every θ (§6.4) | Stage-0 gradient assertion at θ = 179° · §6.8 early-abort |
| 7 | Perception outputs camera-centric geometry | `point_cam` in the optical frame; the searcher never leaves that frame (§7.2) | §7.7 test 2 |
| 8 | Explicit module contracts | §7 in full | the six §7.7 tests |
| 9 | Privileged critic info separated from deployment actor info | `obs_groups`, actor group is a strict subset (§5.5, §6.5) | §7.7 test 4 |
| 10 | Every module gets an independent acceptance test | §4.7, §5.8, §6.8 — each with numbers, pre-registration, and a named consequence for failing | Stage gates in §8 |

---

## 10. OPEN QUESTIONS

### MUST DECIDE BEFORE IMPLEMENTATION

| # | question | what it blocks | recommendation | decision procedure |
|---|---|---|---|---|
| **Q1** | **What is the physical target object?** The sim renders a **5 cm red sphere** (`TARGET_MARKER_RADIUS = 0.025`, diffuse, no specular). The deployed estimator detects an **ArUco `DICT_4X4_50` marker** via `detector.py` → PnP + depth. **These are two different perception problems**, and they have different depth-label geometry: a sphere's centroid pixel returns the near surface (−2.5 cm bias, §4.5a) while a planar marker returns the label plane (no offset) | **Stage 2 only.** Stages 0, 1 and 3 are unaffected (they use the parametric contract) | Decide the *deployment* target first and make the sim asset match it, not the reverse. If it is the 150 mm ArUco from the C2 decision, the sim asset becomes a textured plane and `r_offset = 0` | Name the object; render it; re-run the §4.5a centre-recovery test against it before collecting a single frame |
| **Q2** | **Left-arm velocity clamp: keep 0.15 rad/s, or raise it to 0.4 for the camera arm only?** 0.15 costs 7–15 s per 90° bearing correction (§6.3) and is a **CLI default, not a hardware limit** (actuators allow 1.5, URDF 5.0) | **Stage 3 only.** It roughly triples the searcher's time budget and shortens acquisition proportionally | **Keep 0.15 for v1.** Design principle 3 says the training plant reflects the *deployment* plant; raising it in sim before authorising it on hardware would train a policy for a robot we have not agreed to run | Re-run P0.4's random-policy safety check through the real `DualPiperFullConfig` at 0.4 rad/s. **If §6.8 metric 2 fails at 0.15, the fix is to authorise 0.4 on hardware and retrain — never to relax the sim plant alone** |
| **Q3** | **The P0.5 camera resolution.** Run 1 is invalid (optical frame frozen after 12 physics steps; ~13 mm / 2.4° drift; **every** §6 cell flagged). The fix is identified and not applied | **Stage 2 only** | Apply the four fixes in `p05_results/BLOCKER_arm_settling_2026-08-20.md`, re-run the sweep and both controls, and require `analyse_p05.py` to return **no §6 flags** before any conclusion is written | Carry the §4.6 storage table (5 GB → 114 GB across the candidate resolutions) into the decision |
| **Q4** | **Reacher target frame: `right_base_link` (recommended) or the articulation root (status quo)?** | the adapter and the deploy-side observation builder | **`right_base_link`.** It costs one adapter function and one round-trip test, and it is what makes the §7.7 invariants checkable | one-line decision; implement in Stage 0 |
| **Q5** | **Does this replace the frozen-teacher programme, or sit beside it?** This document assumes **replace**. `TEACHER_STUDENT_STRATEGY_V2.md §6` still reads "there is currently no recommended architecture" and has not been edited | documentation coherence for every future session | Replace. Write the amendment as part of Stage 0 | someone has to actually write it |
| **Q6** | **Does the reacher get the "hold while unconfident" term in v1?** §5.4 defers it behind acceptance metric 12 | nothing — it is additive | Defer to v1.1 | **If deployment safety requires an explicit wait behaviour from day one, say so now and it moves into v1** as `−w·‖Δa‖²·1[confidence < τ]` — a hold term, **never** a gate on the tracking reward |

**Resolved this session (was Q5 of the 2026-08-22 document):** *is asymmetric actor-critic supported by
the installed `rsl_rl`?* **Yes.** `ActorCritic.__init__(self, obs, obs_groups, num_actions, ...)` and
`RslRlOnPolicyRunnerCfg.obs_groups` (IsaacLab v2.3.0, `rsl_rl/rl_cfg.py:156`) both exist. **No
symmetric-critic fallback is needed.**

### CAN BE TUNED AFTER THE FIRST RUN

Each of these has a pre-registered metric that tells you which way to move it. **Tune one at a time.**

| parameter | starting value | gated by |
|---|---|---|
| `action_l2` | −0.01 | §5.8 metrics 4, 5, 13 |
| `action_rate_l2` | −0.01 | §5.8 metrics 8, 9 |
| `command_lead` weight / hinge | −1.0 / 0.10 rad | §5.8 metric 11; **pre-registered ablation on seed 1** |
| `τ_detect`, `N` | to be set | §6.8 metric 3 (false acquisition) — **tuned, never guessed** |
| `τ_lo`, `τ_hi` (occlusion) | 0.10 / 0.90 | §4.7 metric 7 (no cliff); properly set from the P0.5 re-run |
| search γ | 0.995 | §6.8 metric 2; raise to 0.998 if the value loss is flat and acquisition is slow |
| entropy coef | 0.005 reach / 0.01 search | §6.8 early-abort signal |
| search collision threshold | 0.12 m | §6.8 metric 5 |
| `target_standoff` distance | 0.15 m | §6.8 metric 6 |
| target resample / episode length | 12 s / 36 s reach; 45 s search | §5.8 metric 2 — **check this before touching any reward weight** |
| network capacity (all three modules) | `[256,128]` MLP; 0.6 M-param CNN | plateau in the respective metric 1 |
| curriculum stage boundaries | 20° / 60° / 120° / full | §6.8 metric 1, per stage |
| Huber δ | 0.02 m | §4.7 metrics 1–3 |

### OPTIONAL FUTURE RESEARCH

| item | trigger that would promote it |
|---|---|
| **Joint-velocity action space** (v6, both policies) | maps directly onto the OSCBF QP's own decision variable — genuinely attractive, but it discards positional anchoring and replaces the validated position-bridge seam. Not a v1 risk |
| **Cartesian camera-pose action for search** | **designated fallback with a named trigger**: §6.7's exploration health check fails. Machinery already exists in `oscbf/dual_arm/visual_track_task.py` |
| **Recurrence / belief map for search** | **named trigger only**: §6.8 metric 1 fails *at curriculum stage 4 specifically, by re-scanning already-covered regions*. No other failure mode is evidence for it |
| **DINOv2 ViT-S/14 patch tokens for perception** | **named trigger**: §4.7 metric 9 (OOD ÷ in-distribution) > 2.0×. Patch tokens, never the CLS token |
| **Capsule collision geometry matching OSCBF's own model** | the link-**origin** proxy is crude and forced the searcher's threshold up to 0.12 m (§6.4). This is the correct long-term fix for both policies |
| **Observation history for the reacher** | §5.8 metric 1 plateaus above 2 cm with everything else green |
| **OU (temporally correlated) exploration noise** | last resort for search exploration, after the curriculum and the clamp decision |
| **The 25-D BC probe** (2026-08-20 handoff §9) | **not required for the build.** Its third bar is the direct demonstration that the P0.2 collapse is removable by observation design — worth running for the write-up. §5.8 metric 3 measures the same claim on the policy we will actually ship, which is strictly better evidence |
| **Widening v3's command box for the reacher** | would break A′ comparability; do it only after Stage 5 |
| **Action chunking** (ViA's `pred_horizon 16 / action_horizon 8`) | if either policy's action-rate metrics resist tuning |

---

## 11. Where this specification disagrees with existing documents

Stated explicitly so the disagreements are **decided** rather than absorbed.

| # | existing position | this document | basis |
|---|---|---|---|
| 1 | 2026-08-20 §10.4: keep v3's absolute action semantics + `action_l2` at −0.01 | keep the *semantics*, **replace the scale and the anchor** — v3's scale covers 0.0% of its own target box and the anchor is off-centre | §2.1 |
| 2 | 2026-08-20 §10.4: "*measure* clamp-legality, do not *train inside* a clamp" | correct about the **action space**, wrong about the **plant.** Train inside the clamp on the plant side, or the sim arm is 10× faster than the deployed one | §2.2 |
| 3 | v4a's failure is attributed to its delta action space | the wall is the **0.15 rad/s clamp**, which the delta space merely expressed. Any rate limiter gives ~0.15 rad of undirected exploration per episode | §6.6 |
| 4 | `STRATEGY_V2 §9.3`: reward "confidence improvement" | **do not reward the perception network's own output.** All search shaping is privileged geometry | §6.4 |
| 5 | `STRATEGY_V2 §4.5`: "perception is trained before search, and the ordering is not negotiable" | negotiable under D4 — search's reward is geometry, not a function of perception. They train in parallel and meet at Stage 4 | §2.4, §8 |
| 6 | `STRATEGY_V2 §9.2`: search action = 6-D joint delta at v4a's scale | **5-D absolute** in the soft envelope; j6 has 0.02 °/rad of bearing authority and does not belong in the action space at all | §6.3 |
| 7 | `STRATEGY_V2 §8.1`: DINOv2 ViT-S/14 as the perception backbone | **a 0.6 M-param CNN.** At any affordable resolution the target is a sub-pixel fraction of **one** patch; the semantic prior has nothing to transfer. DINOv2 becomes the fallback with a named trigger | §4.3 |
| 8 | 2026-08-22 §6.3: search shaping term `½(1 + cos θ)` | **`1 − θ/π`.** The cosine's gradient vanishes at **both** θ = 0 and θ = π — a near-flat region exactly where the hardest episodes start | §6.4 |
| 9 | 2026-08-22 §5.2 item 5: set `velocity_limit_sim = 0.15` and stop there | **also emulate the bridge explicitly.** The one-liner reproduces the speed but not the deceleration shape, and the shape is the final-approach dynamics — where a 2 cm bar lives | §2.2 |
| 10 | 2026-08-22 §5.3: three regularisation terms | **four.** `command_lead` is added, with a hinge that costs exactly zero on legitimate motion and a pre-registered ablation | §5.4 |
| 11 | "teacher / student" throughout | correct for **perception only.** Reaching and search have no teacher and v3's actions are not even representable in their action space | §0 |

---

## 12. Evidence index

**Verified this session (read-only, CPU, seconds) — marked [VERIFIED 08-24] in the text:**

| claim | how |
|---|---|
| `c` and `s` for both arms; URDF hard limits and velocity limits | parsed `robots/dual_piper/dual_piper.urdf` directly; matches the 2026-08-22 values exactly |
| asymmetric actor-critic is supported | `inspect.signature(rsl_rl.modules.ActorCritic.__init__)` → `(obs, obs_groups, num_actions, …)`; `obs_groups` field present at `isaaclab_rl/rsl_rl/rl_cfg.py:156` |
| IsaacLab reward weights are per-second | `isaaclab/managers/reward_manager.py:149` — `func(...) * weight * dt` |

**Read and relied upon, not re-measured:**

`STUDENT_ARCHITECTURE_DESIGN_2026-08-22.md` (§2.1–2.6: IK coverage, action-box sizing, bearing
authority, action-rate magnitude, deployment plant) · `TEACHER_STUDENT_STRATEGY_V2.md` (§2, §7 P0.5–P0.7,
§8, §9, §16) · `p05_results/BLOCKER_arm_settling_2026-08-20.md` · `p02_results/SUMMARY.txt` and the
mechanism/discriminator/decomposition analyses · `noise_envelope_results.csv` (the bias-vs-σ table in
§4.5 is computed from it) · `V4A_TRAINING_RESULT_SUMMARY_2026-08-06.md` · `ACTION_CLIP_findings.md` ·
`C2_CALIBRATION_TARGET_DECISION_2026-08-18.md` · `dual_piper_teacher_env_cfg.py`,
`dual_piper_teacher_joint_pos_env_cfg.py`, `dual_piper_vision_env_cfg.py`, `agents/rsl_rl_ppo_cfg.py`,
`mdp/dual_piper_teacher_obs.py`, `mdp/dual_piper_v4a_metrics.py`, `tasks/reach/mdp/dual_piper_rewards.py`,
`robots/dual_piper/dual_piper.py` · `perception/{estimator,detector,geometry}.py` ·
`teacher_compat/{contract,left_arm_sources,dropout}.py` · `oscbf/dual_arm/dual_policy_deploy.py`.

**Repository state:** unchanged. Nothing created, modified or deleted in either repository; nothing
trained; no GPU used.

---

## 13. The one-paragraph summary

Three modules, three contracts, no coupling that is not written down. Both policies emit an
**absolute joint target normalised inside the 0.9 deployment envelope**, so `|a| ≤ 1` *is* legality and
the safety filter never has to fight a legal command. Both train against a **plant that emulates the
deployment bridge** — `K = 5.0`, `qdot_max = 0.15 rad/s` — closing the 10× sim-to-real gap that has sat
under every policy in this repository. The reacher keeps v3's validated three-tanh funnel and drops
every left-arm observation; its headline gate is the **inverted P0.2 experiment**: reach performance
under a swept left arm must stay within 5% of its static-left value. The searcher gets a shaping
reward with **constant gradient at every bearing angle**, a deterministic FK memory instead of
recurrence, and a five-joint action space that excludes the joint with 0.02 °/rad of authority; its
headline gate is **beating v3 outside v3's own command box**. Perception is the only real student —
a small CNN with a geometric head that emits `point_cam` and a calibrated confidence in the camera
frame, whose deliverable is not a network but a **measured error distribution** that Stage 4 checks
against the envelope the policies trained inside. Every layer — action, plant, reward, loss — is fixed
in its own layer, and no mistake in one is permitted to be compensated in another.
