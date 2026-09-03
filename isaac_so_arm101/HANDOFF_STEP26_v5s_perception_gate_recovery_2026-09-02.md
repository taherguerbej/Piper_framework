# STEP 26 — recovery of the searcher's FRESH/HOLD/PRIOR gate: **there is no gate.** v5-S's bearing is privileged, noiseless, same-step, and never unavailable

Read-only. Nothing modified, no adapter proposed.

---

## 0. FIRST, A CORRECTION TO THE TASK'S PREMISE

The task asks for "the perception portion of the 23-D observation (**bearing[3], staleness[1]**)".
The 23-D actor observation contains **no staleness dimension**. Its composition is fixed at
`dual_piper_v5s_obs.py:3-9` and matches the terms declared in
`dual_piper_v5s_env_cfg.py:134-160`:

```
  1  left_q_norm            (6)
  2  left_qdot_norm         (6)
  3  left_last_action       (6)
  4  target_bearing_cam     (3)
  5  target_range_norm      (1)     <- this is the 1-D term, not staleness
  6  inter_arm_min_distance (1)
```

`6+6+6+3+1+1 = 23`. The fourth and fifth terms are **bearing and RANGE**. Staleness and
confidence are absent, and the module says so at `dual_piper_v5s_obs.py:34-35`:

> `WHY `staleness` / `confidence` ARE ABSENT: with no dropout there is nothing for them to`
> `report. They would be constants.`

**Everything below follows from that.** There is no FRESH/HOLD/PRIOR gate in the v5-S searcher
to recover, because there is nothing for it to gate: the bearing is never unavailable.

Task identity confirmed: `Isaac-Dual-Piper-Search-v5S-standard` →
`dual_piper_v5s_env_cfg:DualPiperV5SEnvCfg` (`training/__init__.py:233-239`), the exact config
read below. `teacher_mdp.target_bearing_cam` resolves to `dual_piper_v5s_obs.target_bearing_cam`
via `training/mdp/__init__.py:18` (`from .dual_piper_v5s_obs import *`, last import wins).

---

## 1. Q0 — THE FRESH BEARING. **Privileged sim state, noiseless. FACT.**

`dual_piper_v5s_obs.py:147-159`:

```python
def target_bearing_cam(
    env: "ManagerBasedRLEnv",
    body_name: str = "left_link6",
    ...
) -> torch.Tensor:
    """Term 4 (3). Unit vector from the optical frame to the target, in the optical frame."""
    p_cam, _, _ = camera_target_geometry(
        env, body_name, offset_pos, offset_quat, command_name, asset_cfg
    )
    return p_cam / p_cam.norm(dim=-1, keepdim=True).clamp(min=1e-6)
```

`dual_piper_v5s_obs.py:111-123`:

```python
    asset: Articulation = env.scene[asset_cfg.name]
    optical_pos_w, optical_quat_w = _optical_frame_world_pose(
        env, body_name, offset_pos, offset_quat, asset_name=asset_cfg.name
    )
    target_pos_w, _ = combine_frame_transforms(
        asset.data.root_pos_w,
        asset.data.root_quat_w,
        env.command_manager.get_command(command_name)[:, :3],
    )
    p_cam = subtract_frame_transforms(optical_pos_w, optical_quat_w, target_pos_w)[0]
    norm = p_cam.norm(dim=-1).clamp(min=1e-6)
    cos_angle = (p_cam[:, 2] / norm).clamp(-1.0, 1.0)
    return p_cam, cos_angle, torch.acos(cos_angle)
```

The target is `env.command_manager.get_command("right_ee_pose")[:, :3]` — **the true commanded
target**, composed into world through the robot root, subtracted into the optical frame, and
normalised. No estimator, no noise, no bias, no delay, no dropout, no visibility test.
`camera_target_geometry`'s own docstring (`:109`) says `theta` is "the angle between the optical
`+Z` axis and the ray to the **TRUE target**".

The observation group excludes these terms from corruption on purpose,
`dual_piper_v5s_env_cfg.py:162-167`:

```python
            # Unoise(±0.01) on terms 1 and 2 ONLY (sensor noise), exactly as §5.1 does for
            # the reacher. Terms 4-6 are privileged geometry with no error model yet;
            # noise on them would be inventing one.
            self.enable_corruption = True
```

The `Unoise(n_min=-0.01, n_max=0.01)` at `:136` and `:141` is on `left_q_norm` and
`left_qdot_norm` only. Terms 4-6 carry no `noise=` argument at all (`:147`, `:148`, `:154`).

**FACT — replicate exactly is IMPOSSIBLE, and that is the finding.** The training bearing is
the noiseless truth. The distribution shift the task asks about is not a risk to be checked; it
is the whole gap. A real student bearing carries, from STEP23/STEP25, ~2.9° error on occluded
frames, a confidence that is right but not perfect, and (once OC-1 is wired) intervals where it
declines to answer — none of which the searcher has ever seen. This is documented as deliberate
(`dual_piper_v5s_obs.py:25-32`: "Term 4 is **privileged today** ... it is the seam the real
adapter replaces"), so the *absence* is a FACT. **What that seam should look like is a DECISION
NOT YET MADE.**

Note also `dual_piper_v5r_env_cfg.py:93`: `resampling_time_range=(12.0, 12.0)`. The privileged
target jumps discontinuously every 12 s (3 per 36 s episode). The searcher has therefore been
trained on a target that teleports but never degrades.

---

## 2. Q1 — HOLD. **Does not exist in v5-S. FACT (deliberate).** And the machinery that does
exist elsewhere resolves the rotation question in a way v5-S is forbidden to copy.

There is **no branch** in v5-S. `target_bearing_cam` is a pure function of the current step's
`command_manager` state and the current FK pose. It cannot be unavailable, so it is never held.
The exclusion is explicit, `dual_piper_v5s_obs.py:29-32`:

> `What is NOT modelled here, deliberately, is detection dropout and the`
> `track-after-loss memory feature (§6.2): both need the detection contract to mean something,`
> `and adding a partially-observed target without the memory feature would make the problem`
> `harder than the spec says it should be, for no gain against this stage's one gate.`

repeated at `dual_piper_v5s_env_cfg.py:31-34`.

**The nearest existing implementation is in the teacher / v5-R path**, class
`estimated_target_position` in `dual_piper_teacher_obs.py`, registered as
`env.dp_target_estimator` (`:216`). v5-S never instantiates it. Its three regimes are stated at
`:322-325` and implemented at `:328-342`:

```python
        out = self._delayed_estimate.clone()
        out_staleness = self._delayed_staleness.clone()

        self._acquired = self._acquired | visible
        noise = torch.randn(self.num_envs, 3, device=self.device) * noise_std
        fresh = true_pos_w + self._bias + noise
        vis3 = visible.unsqueeze(-1)
        acq3 = self._acquired.unsqueeze(-1)
        estimate = torch.where(
            vis3, fresh, torch.where(acq3, self._last_estimate, self.box_center_w)
        )
```

**The held quantity is a WORLD-frame position (`fresh = true_pos_w + bias + noise`,
`:328`), not a camera-frame bearing.** So the answer to "rotated by camera motion, or frozen in
the frame it was last valid in?" is **neither**: it is frozen in the world frame, and the
consumer re-derives the relative vector from the *current* body pose every step —
`dual_piper_teacher_obs.py:366-375`:

```python
def estimated_ee_to_target(...):
    asset: Articulation = env.scene[asset_cfg.name]
    body_id = asset.body_names.index(ee_body_name)
    ee_pos_w = asset.data.body_pos_w[:, body_id, :]
    return env.dp_target_estimator.output_estimate - ee_pos_w
```

Compensation for the arm's own motion is therefore **exact and automatic**, at zero cost,
because a world point does not move when the camera does.

**THE CONFLICT THIS SURFACES, and it is the most important thing in this report.** That trick is
available only to a consumer that works in the world frame. v5-S's actor deliberately does not:
its target input is a **camera-frame bearing**, and composing `T_base_cam` to lift it into world
is called out as a prohibition, `dual_piper_v5s_env_cfg.py:22-29`:

> `Either of those terms would compose `T_base_cam`, import the unmeasured hand-eye error and`
> `the open 5.8% `fx` defect into the policy input, and destroy that immunity **for zero`
> `information** ... This is a prohibition, not a preference.`

So at deployment a held bearing has exactly two options, and **both violate something**:
(a) freeze in the camera frame — invalidated by the searcher's own corrective motion, which is
the failure the task anticipated; (b) lift to world via FK + hand-eye and freeze there, as the
teacher does — which imports precisely the `T_base_cam` composition §6.1 prohibits.

**DECISION NOT YET MADE.** Nothing in the code has chosen between these, because v5-S never
needed to. This is not a mechanism to replicate; it is an unresolved design conflict, and it
should be settled before an adapter is written, not inside one.

---

## 3. Q2 — PRIOR. **No distinct state in v5-S. FACT.** A distinct one exists in the teacher, and
it is privileged in a way that cannot transfer.

In v5-S: no state, no branch, nothing. There is no "prior" even by default — the bearing is
recomputed from truth every step, including step 0.

In the teacher estimator there **is** a genuinely separate third branch, distinct from HOLD's
`_last_estimate`: `self.box_center_w`, reached when `_acquired` is False
(`dual_piper_teacher_obs.py:331-332`). It is the **constant centre of the command sampling
box**, per env, world frame, built at construction (`:196-204`):

```python
        ranges = getattr(env.cfg.commands, command_name).ranges
        center_b = torch.tensor(
            [
                0.5 * (ranges.pos_x[0] + ranges.pos_x[1]),
                0.5 * (ranges.pos_y[0] + ranges.pos_y[1]),
                0.5 * (ranges.pos_z[0] + ranges.pos_z[1]),
            ],
            device=dev,
        )
        self.box_center_w = env.scene.env_origins + center_b  # (N, 3)
```

with staleness pinned at the cap, and it is re-armed on every reset (`:248-252`). The reasoning
is recorded at `:163-168` ("real perception has no estimate before first detection"), so **as a
mechanism it is a FACT, not a default**.

**But it is privileged.** `env.cfg.commands.right_ee_pose.ranges` is the distribution the target
is *drawn from* — `pos_x (0.25, 0.40)`, `pos_y (-0.30, -0.05)`, `pos_z (0.25, 0.45)`
(`dual_piper_v5r_env_cfg.py:96-98`). At deployment there is no sampling box, so the value cannot
be carried over; only the *shape* of the idea can. **DECISION NOT YET MADE** for v5-S: what a
searcher should believe before its first detection is unspecified, and the one worked example in
the repo answers it with a number that does not exist outside sim.

---

## 4. Q3 — STALENESS. **Absent in v5-S. FACT.** Exact mechanics in the teacher path, below.

v5-S: no staleness anywhere — not in the observation, not in the rewards, not in the diagnostics
(`v5s_diagnostics`, `dual_piper_v5s_obs.py:180-244`, logs in-view fraction, bearing, distances,
action magnitudes and envelope margin; no staleness term).

Teacher / v5-R, for the record:

- **Units: STEPS**, env (policy) steps. `dual_piper_v5s_env_cfg.py:304-305` sets
  `decimation = 2` and `sim.dt = 1/60`, so one step is **1/30 s** and the 30-step cap is
  **exactly 1.0 s**.
- **Update rule**, `dual_piper_teacher_obs.py:334-342`, verbatim:

```python
        self._staleness = torch.where(
            visible,
            torch.zeros_like(self._staleness),
            torch.where(
                self._acquired,
                self._staleness + 1.0,
                torch.full_like(self._staleness, self.STALENESS_CAP),
            ),
        )
```

- **Cap: `STALENESS_CAP = 30.0`** (`:188`), used as the pre-acquisition pinned value and as the
  normaliser.
- **The raw counter is NOT capped.** `self._staleness + 1.0` at `:339` grows without bound; the
  clamp exists only in the observation term, `:378-381`:

```python
def estimate_staleness(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Normalized staleness of the target estimate: min(staleness, 30) / 30, (N, 1)."""
    s = env.dp_target_estimator.output_staleness
    return (s.clamp(max=30.0) / 30.0).unsqueeze(-1)
```

  Harmless for the policy (it sees the saturated value) but it means any *diagnostic* reading
  `output_staleness` raw — e.g. `eval_v5r.py:265`, `eval_noise_envelope.py:199` — is reading an
  uncapped counter. Flagging as a **DEFAULT, not a decision**: nothing indicates the asymmetry
  was chosen, and it is a place a "value silently not matching its source" could hide.
- **One-step delay**: outputs are the *previous* step's estimate and staleness (`:322-323`,
  `:344-348`), so both stay mutually consistent.

---

## 5. Q4 — LATENCY / DROPOUT INJECTION. **None in v5-S, and I checked for the toggle shape
specifically. FACT.**

The task asked not to report absence without checking for a config that toggles it on for
training and off for eval. **That failure shape is real in this codebase** — v5-R does exactly
that, `dual_piper_v5r_env_cfg.py:142-149`:

```python
                "noise_std": 0.01,
                "bias_mag": 0.01,
                # D4/D5: availability must NOT be a function of where the left arm
                # points. force_visible bypasses the geometric cone entirely; the burst
                # chain then supplies dropout from an INDEPENDENT process.
                "force_visible": True,
                "burst_mean_visible_steps": BURST_MEAN_VISIBLE_STEPS,
                "burst_mean_occluded_steps": BURST_MEAN_OCCLUDED_STEPS,
```

Five independent checks, all negative for v5-S:

1. **Grep for every knob** (`extra_dropout_prob`, `force_visible`, `burst_mean_*`, `noise_std`,
   `bias_mag`) across `src/isaac_so_arm101/training/` and `scripts/rsl_rl/`: **zero hits in any
   v5-S file**. Every hit is in the teacher cfg, the v5-R cfg, or the three v5-R/teacher eval
   scripts (`eval_noise_envelope.py:170-172`, `eval_frozen_teacher_compat.py:388-394`).
2. **v5-S never instantiates the estimator.** `env.dp_target_estimator` is created only in
   `estimated_target_position.__init__` (`dual_piper_teacher_obs.py:216`), which no v5-S obs
   term references.
3. **`EventCfg` has exactly one term**, `dual_piper_v5s_env_cfg.py:212-227`: `reset_left_joints`
   (joint-position scale reset). No perception event, no domain randomisation of any kind.
   `__post_init__` (`:302-331`) adds no events; it sets timing, the robot cfg deepcopy and
   `velocity_limit_sim`.
4. **The only corruption is proprioceptive**, and PLAY removes even that —
   `DualPiperV5SEnvCfg_PLAY.__post_init__`, `:333-338`:
   `self.observations.policy.enable_corruption = False`. So the train/eval delta is ±0.01 on
   joint positions and velocities, **in the direction of eval being cleaner**, and it touches
   terms 1-2, not the bearing.
5. **`eval_v5s.py` touches no perception state.** Its only matches for bearing/noise/stale are
   metric names (`:191-193`, `:260-262`). It reads `theta` out of the same
   `camera_target_geometry`.

**There is no latency either.** v5-S's bearing is same-step; the teacher's 1-step delay is a
property of the estimator v5-S does not use.

---

## 6. THE FIVE ANSWERS, FACT vs DECISION NOT YET MADE

| # | question | answer | status |
|---|---|---|---|
| 0 | fresh bearing source | true commanded target from `command_manager`, privileged, noiseless, same-step, no visibility test — `dual_piper_v5s_obs.py:111-123, 147-159` | **FACT.** Deliberate and documented. The deployment substitute is a **DECISION NOT YET MADE**. |
| 1 | HOLD | **no HOLD exists in v5-S** — no branch, bearing never unavailable | **FACT** (deliberate, `dual_piper_v5s_obs.py:29-32`). The teacher's HOLD freezes a **world-frame position** (`:328-332`) so compensation is automatic — but copying that needs the `T_base_cam` composition §6.1 **prohibits**. Which of the two illegal options to take is a **DECISION NOT YET MADE**. |
| 2 | PRIOR | **no distinct prior state in v5-S**, not even by default | **FACT.** The teacher's separate `box_center_w` branch (`:331-332`, built `:196-204`) is a reasoned **FACT there** but is derived from the target's own sampling box and cannot transfer. A deployment prior is a **DECISION NOT YET MADE**. |
| 3 | staleness | **absent from the 23-D observation.** Teacher path: **steps** (1/30 s), `0 on visible / +1 on held / pinned at cap pre-acquisition` (`:334-342`), cap **30.0** = 1.0 s (`:188`), normalised `min(s,30)/30` (`:378-381`) | **FACT** for both the absence and the mechanics. The **uncapped raw counter** (clamp only in the obs term) is a **DEFAULT, not a decision** — flag it. |
| 4 | latency / dropout | **none anywhere in v5-S**, verified five ways including explicitly against the train-on/eval-off toggle shape, which v5-R genuinely exhibits (`dual_piper_v5r_env_cfg.py:147-149`) | **FACT.** |

## 7. THE ONE-LINE SUMMARY

**There is no FRESH/HOLD/PRIOR gate to recover.** The v5-S searcher was trained against a
perfect, always-available, zero-latency privileged bearing, and the terms that would carry
degradation were left out on purpose because there was nothing to report. Three of the five
questions have no answer in code — not because the answer is hidden, but because **the decision
has never been made.** Two of them (the HOLD frame, and what to believe before first detection)
are blocked behind a real conflict with §6.1's `T_base_cam` prohibition, which an adapter cannot
resolve on its own.

Nothing modified. No adapter proposed, as instructed.
