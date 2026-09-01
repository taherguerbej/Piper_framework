# Dual-Piper teacher policy — v4a training run: what happened and what we need help deciding

## Background

We train a PPO policy in Isaac Sim to control two Piper 6-DOF arms mounted
0.32 m apart, reaching toward targets while a wrist camera on the left arm
keeps the target in view (the "camera pointing" behavior) and an OSCBF
safety filter enforces collision/joint-limit constraints on top of whatever
the policy outputs.

**v3** (the previous policy, `model_1499.pt`) trains and evaluates well in
sim: +107 final reward, 2.69 cm mean position error to target, 82.9% success
at 3 cm. But on hardware it fails, because v3's action space is *absolute
joint offsets* with no bound, and the policy learned to exploit that: rolled
out with actions clipped to the deployment-safe range (±1, i.e. its own
nominal bounds), success collapses to 0.2% and mean error jumps to 14.75 cm
(measured this session, `eval_v3_clipped.py`, table below). Essentially all
of v3's reach depended on saturating the action space — it isn't slow when
clipped, it's stuck (settled-error ≈ all-steps error). Deploy-time clipping
of v3 is therefore not a viable fix; it has to be retrained with a
constraint-respecting action space from the start.

| | unclipped | clipped to ±1 |
|---|---|---|
| raw \|a\| max | 16.697 | 9.239 |
| mean error to true target | 2.69 cm | **14.75 cm** (5.5×) |
| success@3cm | 82.9% | **0.2%** |
| settled mean (last 25%) | 2.04 cm | 14.33 cm |

**v4a** is that retrain. It switches to a *delta-position* action space:
each action is a bounded step (`scale · a`, `|a| ≤ 1`) added to the previous
commanded joint position, clamped so the commanded rate never exceeds
0.15 rad/s — the same limit the deployment-side safety filter enforces. It
also adds a soft-envelope penalty (weight −2.0) so the policy is discouraged
from resting against joint limits rather than just being blocked from
exceeding them, plus a few new metrics to watch (`max_abs_action`,
`frac_steps_outside_soft_envelope_*`, `action_sign_reversal_rate`,
`frac_steps_over_015_rad_s`).

## Pre-training verification (passed)

Before launching the real run, we verified the new action space in
isolation:

- **Delta semantics are exact**: worst `|q_des − (q_prev + scale·a)|` =
  0.000e+00 rad over 100 steps — the latch holds across the decimation loop.
- **Rate clamp holds on both code paths** that could apply it — the
  `RslRlVecEnvWrapper` clamp used during training, and the action term's own
  clamp, which is the only thing bounding the action at deployment (no
  wrapper exists there). Worst commanded rate measured: exactly
  0.150000 rad/s, never above.
- 24/24 automated checks passed on both paths.
- We also corrected a timing bug found in passing: the episode's per-target
  time budget was based on a "worst case 6.2 s" hop figure that nothing in
  the tree actually reproduced. Re-measuring consecutive-target hops (511
  pairs, the real binding case — not first-hop-from-default) gave a worst
  case of 5.11 s, not 6.2 s. Fixed the resampling period from 8.0 s to
  9.0 s so the settle-time margin the spec requires (≥40%) is actually met.

None of this is in question — it's mechanically verified, not just assumed.

## The training run: flat failure, not a partial regression

Launched and ran to completion: 4096 envs, 1500/1500 iterations, headless,
~25 min wall time, no crash, no NaN, exit code 0.

**The policy did not learn to reach.** Final reward **−0.96** (v3: +107).
Position error to the true target **39 cm** (v3: 1.5 cm) — essentially
unchanged from the ~35–45 cm band it started in at iteration 0. This is a
flat line for the entire run, not a regression partway through.

Full curves (v4a overlaid on v3, every logged metric):
https://claude.ai/code/artifact/963757b5-0ac0-4ac1-b296-e7228b925e18

## Root cause — traced from the curves, one failure explaining every symptom

The left arm never learned to point its wrist camera at the target.
`Episode_Reward/left_camera_pointing` peaked at **0.016** across all 1500
iterations (v3 reached **0.11**, ~7× higher, by iteration ~1400). Without
pointing behavior, the downstream position estimator never got a fresh
reading: `Metrics/reach_est/stale_fraction` sat at **87–93%** for the
entire run, barely moved from its random-init value. So the policy trained
almost the whole run against a stale, uninformative position estimate
instead of a fresh one — there was nothing coherent to learn to reach
toward.

That one fact accounts for everything observed, not three separate bugs:

- **Reward** never sustained positive — a stale estimate gives no
  consistent gradient to climb, so it oscillated near zero the whole run.
- **`frac_steps_outside_soft_envelope_{left,right}`** pinned at 0.63–0.68
  from iteration ~25 onward and never moved — an arm with no signal toward
  anything just wanders into the soft limits, and the new −2.0 envelope
  penalty had nothing coherent to push back against.
- **`Loss/learning_rate`** thrashed between the 1e-5 floor and brief spikes,
  never settling near the nominal 5e-4 — training on a mostly-stale, noisy
  signal produces updates that keep overshooting the adaptive-KL trust
  region (target 0.01), so the scheduler kept halving the step size.

**What v4a itself changed is confirmed working, and is not implicated:**
`Metrics/v4a/frac_steps_over_015_rad_s` was **0.0000 for all 1500
iterations** — the delta-action clamp held perfectly and stayed
deployment-legal the entire run. The bug is not in the action space, the
envelope penalty, the velocity penalty, or anything else v4a's spec (§1–§2)
covers. It's upstream, in whatever produces the camera-pointing behavior —
a component v3 also had to learn from scratch (it starts near zero too),
and did.

## Open question — not yet investigated

Two candidate explanations, not yet distinguished:

1. **Porting bug**: the pointing reward term is inherited from
   `DualPiperTeacherEnvCfg.__post_init__` and *should* be unmodified by
   `DualPiperDeltaV4aEnvCfg`, but that assumption has not actually been
   verified against the code — it could have silently changed weight or
   shape during the port.
2. **Physically harder under the new constraint**: v4a's action is capped
   at 0.15 rad/s where v3's was unconstrained. The specific joint motion
   needed to point the camera might simply be slower to reach under that
   cap than v3 needed it to be — the same class of problem the reach targets
   already had solved for them in the timing preflight (§0a: retiming
   episodes to fit the achievable hop speed). If pointing has a similar
   reachability budget problem that nobody gave it, it may never converge
   inside an episode long enough for the reward to register.

Do not resume training from the v4a checkpoint produced this run — it
never learned to reach, there's nothing usable in the weights.

## What we're trying to decide

Given the above, how should we proceed? Specifically we're weighing:

- Whether to chase (1) first — a cheap config/code diff check — before
  touching anything else, since if it's a simple porting bug the fix is
  small and doesn't require another full 1500-iteration run to find out.
- If it's (2), what the right fix looks like: give pointing its own
  reachability/timing budget analogous to what §0a did for reach targets?
  Loosen the 0.15 rad/s cap specifically for the pointing-relevant joints
  (if that's even separable)? Restructure the reward so pointing doesn't
  gate the position estimate so completely (i.e., degrade gracefully
  instead of an 87–93% stale wall)?
- Whether there's a cheaper diagnostic than a full run to test either
  hypothesis — e.g., a short rollout logging `left_camera_pointing` and
  joint velocities directly, comparable to what the §6 verification script
  already does for the action clamp.
