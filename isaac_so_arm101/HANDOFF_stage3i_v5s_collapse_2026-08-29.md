# STAGE 3i — the v5-S collapse: a per-dimension action-noise runaway on the clipped joint

2026-08-29. **Diagnosis only. No training was run, nothing was re-trained, no reward,
action space or env config was changed.** Everything below is measured offline from the
existing checkpoints and TensorBoard logs of runs already on disk. This takes up Stage 3h
§3.4, filed there as "the largest unexplained effect in Stage 3".

Scripts used are throwaway (session scratchpad); every number is reproducible from
`logs/rsl_rl/**` with `EventAccumulator` and `torch.load`.

## 1. What the collapse is NOT

It is **not** a reward trade — the policy did not learn to dodge a penalty at the cost of
the task. Per-second reward terms, mean over iters 360-400 (the `in_view` peak) vs 1460-1499:

| term | @peak | @end | delta |
|---|---|---|---|
| `left_camera_pointing_cone` | 0.5903 | 0.2886 | **-0.3017** |
| `camera_align_coarse` | 0.7832 | 0.5709 | **-0.2124** |
| `camera_align_fine` | 0.2097 | 0.0982 | **-0.1115** |
| `action_l2` | -0.0280 | -0.0321 | -0.0042 |
| `action_rate_l2` | -0.0019 | -0.0014 | +0.0005 |
| `command_lead` | -0.2428 | -0.1678 | +0.0750 |
| `inter_arm_collision_penalty` | -0.4954 | -0.3654 | +0.1299 |
| **TOTAL** | **0.8152** | **0.3908** | **-0.4244** |

All three camera terms fall (-0.626 together); the penalties improve by only +0.205. Total
reward drops **52%**. PPO went downhill on its own objective. Nothing was traded for
anything.

It is also not value-function divergence (`Loss/value_function` is flat 0.30-0.49
throughout and *ends lowest* at 0.228) and not a learning-rate blow-up
(`corr(in_view, learning_rate) = +0.035`). Both were on Stage 3f's suspect list; both are
cleared.

## 2. What it is: one action dimension's sigma runs away

`Policy/mean_noise_std` bottoms out at ~0.195 exactly at the `in_view` peak and then climbs
monotonically to 0.357. That aggregate is misleading — the arithmetic and geometric means
diverge, so the re-inflation is not uniform. The per-dimension `std` is stored in every
checkpoint (`model_state_dict['std']`, shape `(6,)`), which settles it directly:

```
 iter        d0      d1      d2      d3      d4      d5     mean   max/min
    0    0.9867  0.9867  0.9955  0.9899  0.9955  0.9872   0.9902     1.01
  400    0.0801  0.5025  0.1295  0.1788  0.2002  0.0979   0.1981     6.27
  800    0.0652  0.7042  0.1069  0.1378  0.1885  0.1062   0.2181    10.80
 1200    0.0655  1.1215  0.1292  0.1422  0.1969  0.0923   0.2913    17.12
 1499    0.0773  1.4979  0.1514  0.1195  0.2053  0.0903   0.3569    19.38
```

**`d1` alone**: 0.50 -> 1.50, finishing 50% *above* its initialisation and 19x the smallest
dim. The other five are flat or still shrinking. The actor head for that dim runs away with
it — bias `actor.4.bias[1]` -0.13 -> -0.51 and `|actor.4.weight[1]|` 0.55 -> 1.41, while
every other bias is flat to three decimals.

**`d1` is `left_joint2`** — the joint Stage 3h §3.1 already flagged as saturated. Confirmed
by the per-joint RMS `|a|` vectors, index 1 in both:

```
@399  (3g)   0.612  0.998  0.634  0.786  0.799  0.276
@1499 (3e)   0.835  1.000  0.723  0.690  0.872  0.479
```

The runaway dimension and the saturated joint are the same dimension. §3.1 and §3.4 of
Stage 3h are one item, not two.

## 3. The mechanism, and why nothing stops it

Three facts in the installed stack, verified by reading it:

1. `rsl_rl/algorithms/ppo.py:133-135` — `transition.actions` is the **raw Gaussian sample**
   and `actions_log_prob` is computed on it. The stored action is unclipped.
2. `isaaclab_rl/rsl_rl/vecenv_wrapper.py:154` — `step()` does
   `torch.clamp(actions, -clip, clip)` *before* `env.step`. The action term clips a second
   time (`dual_piper_normalised_action.py:process_actions`, `clip_action=1.0`), which is the
   load-bearing one because it survives export.
3. `ppo.py:315` — `loss = surrogate + c_vf*value - c_ent*entropy`, `entropy_coef = 0.005`,
   optimiser `optim.Adam` (`ppo.py:98`).

So for a dimension whose mean sits outside the clip, the sampled noise **cannot change what
the environment does**. The advantage is then independent of `a_1`, and the policy-gradient
term for `sigma_1` is a score function times an independent quantity — **zero in
expectation, pure variance in practice**. The entropy bonus is the only one-signed force
left, and it pushes `sigma` up.

`action_l2` cannot oppose it: it is `torch.sum(torch.square(env.action_manager.action))`,
and `action_manager.action` is the **post-clamp** value. The one term that looks like it
should price saturation is blind exactly where the blindness matters.

### 3.1 Quantified — and the same invariant in an independent run

Net drift over iters 400-1499, as a fraction of the full Adam-step displacement budget
(`20 steps/iter x sum(lr)`; 1.0 would mean every step taken at full learning rate in one
direction):

| dim | v5-S (search) | | dim | v5-R j5clip (reach) |
|---|---|---|---|---|
| d0 | -0.0002 | | d0 | -0.0001 |
| **d1** | **+0.0713** | | d1 | +0.0013 |
| d2 | +0.0016 | | d2 | +0.0007 |
| d3 | -0.0042 | | d3 | +0.0020 |
| d4 | +0.0004 | | **d4** | **+0.0723** |
| d5 | -0.0005 | | d5 | -0.0008 |

Exactly one dimension per run drifts, at **+7.1% / +7.2%** of budget — two independent
runs, different task, different arm, different joint, agreeing to within 0.001 — while
every other dimension is at **<=0.2%**. A 35x separation. That is what "the task gradient
holds sigma down on five dims and is absent on the sixth" looks like as a number.

### 3.2 It is Adam that makes a 0.005 entropy coefficient sufficient, and it does not self-limit

Under plain SGD the entropy gradient is `c_ent/sigma`, so sigma would grow as `sqrt(t)` and
decelerate. Adam normalises by the gradient RMS, so a weak but *consistent* gradient buys a
step of order `lr` regardless of its magnitude — predicting **linear** growth at a rate set
by the learning rate and independent of sigma. Fitting both laws to the runaway dim:

```
                                              v5-S d1      v5-R d4
  LINEAR (Adam)                           R^2  0.9763       0.9774     slope +0.090 / +0.140 per 100 iters
  SQRT   (plain SGD, dsigma/dt ~ c_ent/sigma)  0.7816       0.8470
```

Linear wins decisively in both. Two consequences:

* `entropy_coef = 0.005` being small is **not protective**. Adam launders the coefficient's
  magnitude away; only its *sign consistency* matters.
* The runaway has **no equilibrium**. It grows at a constant rate for as long as training
  runs. There is no length at which it settles — 1500 iterations is not a special number,
  it is just where this run stopped.

### 3.3 Dose-response in the clip width — and Stage 1g made it worse

v5-R's `|a_j5| <= 0.7` (Stage 1e/1g, `J5ClippedNormalisedJointPositionActionCfg`) is a
**hard action clip, not a reward penalty**. A clip supplies no gradient; a penalty would.
Clipping *tighter* enlarges the region where noise has no effect, and the runaway is
correspondingly faster:

```
  v5-R baseline, j5 unclipped (clip 1.0)   d4:  0.205 -> 0.434   (7.4x spread)
  v5-R j5clip   (clip 0.7)                 d4:  0.246 -> 1.816   (24.9x spread, +0.140/100 iters)
  v5-S          (clip 1.0)                 d1:  0.502 -> 1.498   (19.4x spread, +0.090/100 iters)
```

**Stage 1g's fix installs this failure mode.** It was safe there for the reason in §4, but
Stage 3h §3.1 proposes reusing it on `left_joint2` ("the v5-R precedent shows the fix is
cheap"). On the searcher that is the one joint it must not be applied to blind.

Also present at only 300 iterations in `dual_piper_search_v5s_vel15` (d1 = 0.324, already
the largest dim), so it is not specific to the baseline actuator config. The 400-iteration
standard run is bit-identical to the baseline over its overlap, as Stage 3g established.

## 4. The honest boundary: this explains the runaway, NOT (yet) the collapse

**v5-R has the runaway — faster than v5-S — and does not collapse.** `success_at_3cm` is
flat 0.62-0.69 from iteration 400 to 1499 and `position_error` sits at 0.013-0.019
throughout, while its d4 reaches sigma = 1.82. So the runaway is **not sufficient** to
destroy a policy. Anyone reading §2-§3 as "the collapse is solved" is reading it wrong.

What differs is **which joint runs away**:

* v5-R's is `j5`, a wrist joint Stage 1e clipped *precisely because* the task does not need
  it. Noise that escapes the clip perturbs a joint that barely moves the EE. Harmless.
* v5-S's is `left_joint2`, a shoulder joint that dominates where the wrist camera points.
  As sigma grows the escaping excursions grow with it — at sigma = 1.5 a sample can reach
  the opposite envelope wall — so the camera gets slammed across its range on a growing
  fraction of steps, and the on-policy data the mean is fitted to degrades with it.

That is a hypothesis, consistent with everything measured, and **untested**. Two further
things it does not cover, stated so they are not lost:

* `corr(in_view, mean_noise_std) = -0.840` over iters 400-1499, but the lag profile is
  **symmetric** (-0.82 at k=-100, -0.84 at k=0, -0.78 at k=+100). That is a shared trend.
  It does not establish direction, and I am not claiming it does.
* `in_view` is **not monotonic** — it dips to 0.373 at ~1100 and recovers to 0.513 by 1200.
  A monotonically growing sigma cannot produce that. There is a second, faster-varying
  factor on top of the slow trend. The adaptive LR schedule thrashes across a 300x range
  (1e-5 to 2.9e-3) over the same window, which is a candidate and nothing more.

The degradation is real in the deterministic policy, not just in the sampled behaviour —
Stage 3g's eval uses the inference mean and still measured static `in_view` 0.4495 @1499 vs
0.7786 @399. So the mean genuinely got worse; this is not a metric artefact of training-time
sampling.

## 5. The one experiment that settles it

Training is bit-deterministic at seed 0 on this rig and `model_399.pt` is from before the
onset, which allows a control with no confound in the early phase:

> **Resume from `model_399.pt` and run to 1500 with `entropy_coef = 0.0`**, everything else
> identical. Compare against the baseline run's own 400 -> 1499 segment.

Because the starting weights *are* the baseline's iteration-399 weights, early exploration
is identical by construction — which a fresh `entropy_coef = 0` run from scratch would not
give you. ~15 min at 4096 envs. Both outcomes are informative:

* **runaway gone AND collapse gone** -> causal. Fix is a sigma ceiling or an entropy
  schedule, and §6 applies.
* **runaway gone, collapse remains** -> the collapse has a separate cause and §4's
  hypothesis is dead. The runaway is still a real defect, just not this one.

Check `model_state_dict['std']` per dim, not `Policy/mean_noise_std` — §2 shows the
aggregate hides it.

## 6. Candidate fixes, ranked — none applied

1. **Penalise the RAW pre-clip action.** Restores a gradient exactly in the dead zone,
   and attacks the saturation (§3.1 of Stage 3h) and the runaway with one term. The most
   targeted fix; `action_l2` is currently post-clip and therefore blind (§3).
2. **Ceiling on `std`.** One clamp in `ActorCritic`; protects every future module
   regardless of which joint saturates. Treats the symptom, but generally and cheaply.
3. **Fix the saturation itself** — `left_joint2` is pinned because the policy wants to
   leave the D1 envelope there. Either the envelope is wrong for this task or the anchor
   sampler places targets that require it (which also touches Stage 3h §3.2's near-contact
   regime). The root cause, and the most work.
4. **Do NOT reach for Stage 1g's action clip here** (§3.3) — on this joint it accelerates
   the runaway.

## 7. What this means for Stage 3h §3.4's brief

§3.4 asked that the collapse be understood "before this training setup is reused as the
template for a later module". Partial answer, and the actionable half is the general one:

**Any dimension this setup clips against a saturated mean will have its exploration noise
grow linearly and without bound, at ~7% of the learning rate, driven by the entropy bonus
and amplified by Adam.** That is a property of `rsl_rl` + IsaacLab + clipped actions, not
of the searcher — it reproduced identically in the reacher. It is latent in every module
built on this template, and it is invisible in `Policy/mean_noise_std` until one dimension
has already dominated the mean.

Whether it *harms* a given module appears to depend on whether the saturated joint matters
to that module's task (§4) — which is not something to leave to luck in a later module.

**The shipped `model_399.pt` is unaffected**: at iteration 399 `sigma_1` is 0.50 and the
gate measurement stands. Stage 3h's adoption is not disturbed by anything here.

## 8. Scope

* **Nothing was changed.** No config, no reward, no code, no training. Read-only analysis of
  `logs/rsl_rl/dual_piper_search_v5s/2026-08-28_14-46-16`,
  `.../2026-08-29_13-39-57`, `.../dual_piper_search_v5s_vel15/*`,
  `.../dual_piper_reach_v5r/2026-08-25_13-38-38`,
  `.../dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21`.
* Stage 3h §3.2 (anchor-sampler screening) and §3.3 (the `frac_pinned_on_envelope` split)
  are untouched and still open. §3.1 and §3.4 are now known to be **the same defect**.
* Correction to Stage 3h §2: v5-R's `|a_j5| <= 0.7` is described there as "a reward change".
  It is an **action clip** (`J5ClippedNormalisedJointPositionActionCfg`). The distinction is
  load-bearing for §3.3 — a clip supplies no gradient, a penalty would. Stage 3h's
  conclusion about where the standard lives is unaffected.
* Nothing committed.
