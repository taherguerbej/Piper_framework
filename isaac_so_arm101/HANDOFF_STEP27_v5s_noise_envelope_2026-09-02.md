# STEP 27 — v5-S noise envelope: **model_399 survives student-quality perception. ADAPTER PATH fires.**

Read-only on the policy. No retraining, no v5-S cfg change, no weight touched. 44 evals,
**~37 min wall-clock** (not the ~14x baseline estimated — the first eval pays a 5 min cold
shader-cache cost, every later one runs in ~41 s).

---

## 1. BASELINE REPRODUCTION — exact, twice

| run | in_view moving | in_view static | ratio |
|---|---|---|---|
| Stage 3g record | 0.8081 | 0.7786 | **1.0379** |
| this session, pre-patch | 0.8081 | 0.7786 | **1.0379** |
| this session, POST-patch `--variant none` | 0.8081 | 0.7786 | **1.0379** |

The second row is the fourth reproduction. The third proves the `--variant` plumbing added to
`eval_v5s.py` is a **strict no-op** when unset: identical to 4 dp on all three numbers, so
every variant below is measured against an unmoved baseline.

3-seed baseline spread (12345/12346/12347), which is the comparator for every non-overlap
claim: **ratio [1.0376, 1.0453] · in_view_moving [0.8081, 0.8334] · tight<15 deg
[0.3750, 0.3931]**.

## 2. THE NOISE MODEL, stated exactly

**Log-normal magnitude, uniform azimuth about the true bearing.** For magnitude
`A ~ LogNormal(mu, sd)`: `median = exp(mu)`, `p95 = exp(mu + 1.6449 sd)`, so

    mu = ln(median)          sd = ln(p95 / median) / 1.6448536269514722

| regime | median | p95 | mu | sd | analytic mean | MEASURED applied mean |
|---|---|---|---|---|---|---|
| CLEAR | 0.17 | 0.39 | -1.7720 | 0.5048 | 0.193 deg | **0.1926 deg** (V1) |
| PARTIAL | 0.54 | 2.10 | -0.6162 | 0.8257 | 0.759 deg | **0.7597 deg** (V2) |
| HIDDEN in-frustum | 2.90 | 21.00 | +1.0647 | 1.2036 | 5.984 deg | **5.9524 deg** (V3) |

Two pinned quantiles, two parameters, nothing free. The measured column is the mean angle
between the emitted and true bearing over the rollout, and it matches the analytic mean to
3 dp — the injection is doing what it says.

The perturbation rotates the true unit bearing by `A` about a uniformly random axis
perpendicular to it. **STATED LIMITATION: the draw is i.i.d. per step.** Real perception
error is correlated frame to frame, and i.i.d. error at 30 Hz is heavily attenuated by the
policy's own smoothing. **These results are therefore the OPTIMISTIC end of the question**; a
temporally correlated error with the same marginals would be worse, and that is untested.

Regime synthesis: out-of-frustum from true `theta` vs the 52.640 deg CAMERA half-field (not
the 55 deg pointing cone the gate scores); occlusion from `BurstDropout(90, 45)`, the v5-R
parameters, drawing from its own generator so it is an INDEPENDENT process (D4/D5) and never
a function of where the arm points. **Measured out-of-frustum fraction: 0.26** in every
variant — a quarter of all steps have no target in the image at all.

## 3. THE VARIANT TABLE — 3 seeds each, non-overlap rule

| variant | ratio min/mean/max | in_view moving | tight<15 deg | avail | applied err | verdict |
|---|---|---|---|---|---|---|
| baseline privileged | 1.0376/1.0403/1.0453 | 0.8081/0.8180/0.8334 | 0.3750/0.3845/0.3931 | 1.00 | 0 | reference |
| V1 CLEAR noise | 1.0356/1.0400/1.0486 | 0.8057/0.8180/0.8364 | 0.3739/0.3838/0.3911 | 1.00 | 0.19 | clean |
| V2 PARTIAL noise | 1.0305/1.0380/1.0470 | 0.8058/0.8167/0.8349 | 0.3733/0.3831/0.3905 | 1.00 | 0.76 | clean |
| V3 HIDDEN noise | 1.0418/1.0426/1.0441 | 0.8048/0.8147/0.8301 | 0.3765/0.3845/0.3910 | 1.00 | 5.95 | clean |
| **V4a bursts + HOLD camera** | 1.0377/1.0403/1.0450 | 0.8008/0.8131/0.8281 | **0.3246/0.3351/0.3408** | 0.68 | 5.26 | **TIGHTNESS DEGRADED** |
| V4b bursts + HOLD world | 1.0351/1.0409/1.0478 | 0.8090/0.8186/0.8352 | 0.3707/0.3799/0.3864 | 0.68 | 0.60 | clean |
| V4c bursts + no hold (live) | 1.0334/1.0401/1.0461 | 0.8078/0.8169/0.8330 | 0.3755/0.3837/0.3930 | 1.00 | 2.05 | clean |
| V5a range true (= V4b) | 1.0398 (1 seed) | 0.8090 | 0.3707 | 0.68 | 0.60 | consistency check |
| V5b range held | 1.0356/1.0396/1.0447 | 0.8073/0.8171/0.8326 | 0.3683/0.3793/0.3881 | 0.68 | 0.60 | clean |
| V5c range prior | 1.0383/1.0414/1.0472 | 0.8072/0.8175/0.8339 | 0.3730/0.3800/0.3851 | 0.68 | 0.72 | clean |
| V6 prior start 1 s | 1.0352/1.0366/1.0385 | 0.8074/0.8191/0.8323 | 0.3777/0.3868/0.3949 | 0.97 | 0.46 | clean (see 5.3) |
| **V7 combined, bursts drop** | 1.0316/1.0390/1.0437 | 0.8101/0.8155/0.8241 | 0.3644/0.3701/**0.3745** | **0.50** | 6.91 | ratio ok; tightness low by 0.0005 |
| **V7c combined, OC-1 reading** | 1.0323/1.0371/1.0466 | 0.8077/0.8155/0.8247 | 0.3774/0.3849/0.3895 | 0.74 | 6.44 | **clean on all three** |
| V7c with HOLD camera | 1.0254/1.0316/1.0407 | 0.8005/0.8091/0.8187 | 0.3743/0.3814/0.3859 | 0.74 | 8.04 | clean on all three |

`V5a` reproduces `V4b` to **1.039802 vs 1.039802**, bit-identical — the injector is
deterministic and V5a is V4b by construction, as designed.

## 4. WHICH BRANCH FIRED

> **BRANCH 1 — ADAPTER PATH.** "V7 passes the gate (ratio within the 3-seed spread of
> baseline) -> v5-S frozen, adapter reproduces V7's injection choices exactly."

V7's ratio spread [1.0316, 1.0437] **overlaps** the baseline's [1.0376, 1.0453], so under the
pre-registered non-overlap rule no degradation may be claimed and the gate is passed. V7c
passes with more room and is clean on every metric. **v5-S model_399 does not need retraining
for perception quality.**

**Branch 2's precondition was satisfied but branch 2 does not fire.** V4b does pass where V4a
fails, exactly as the rule anticipated — but that clause is conditioned on "V7 fails", and V7
did not. The V4a/V4b result is still the sharpest mechanism in the study and is carried
forward as a design constraint, not as a branch.

## 5. WHAT THE TABLE ACTUALLY SAYS

### 5.1 Bearing noise is a non-issue; the HOLD FRAME is the whole story
V1 -> V3 raises the applied error 31x (0.19 -> 5.95 deg) and **nothing moves**. Range is
equally inert: held (V5b) or replaced by a workspace-centre prior (V5c), no degradation. That
is consistent with OC-1 — range is the fragile output and the searcher barely uses it.

The one clean failure in the whole matrix is **V4a, the camera-frame freeze**: same bursts,
same noise, same everything as V4b, only the frame differs, and the applied error inflates
**8.7x (0.60 -> 5.26 deg)** with tight<15 deg dropping to [0.3246, 0.3408] against a baseline
floor of 0.3750 — non-overlapping, with a gap of 0.034. This is STEP26's predicted failure,
measured: a bearing frozen in camera coordinates is carried off target by the searcher's own
corrective rotation.

### 5.2 The gate cannot see it, and that is a finding about the gate
V4a's **ratio is 1.0403 — dead on baseline's 1.0403** — and its in_view overlaps. The gate is
`moving / static`, so anything that hits both conditions cancels; and `tight<15 deg` tightens
INSIDE the 55 deg cone, which `in_view_frac` does not resolve at all. **The pre-registered
gate is blind to the only real degradation this study found.** Any future perception decision
scored on the gate alone would have accepted the camera-frame hold.

### 5.3 Two results that are weaker than they look
- **V6 is un-measurable as specified.** `available_frac` 0.9715 ~ 1 - 30/1051 confirms the
  1 s outage happened, but `SETTLE_STEPS = 90` (3 s) means the whole transient is discarded
  before measurement. V6's "clean" is **not evidence of no cost** — the metric window cannot
  see a start transient. Answering it needs the outage placed inside the measurement window;
  that variant was not run (it is ~2 min of compute if wanted).
- **V7's tightness non-overlap is 0.0005** (0.3745 vs 0.3750), one part in 750, against
  V4a's 0.034 — 68x larger. It satisfies the letter of the non-overlap rule; treating it as a
  real effect on the strength of three seeds would be over-reading. V7c, the better-motivated
  reading, does not show it at all.

### 5.4 A hold that fires while the target IS visible is what hurts
V4a holds during bursts (32% of steps, timing independent of where the target is) and
degrades. V7c-with-camera-hold holds a similar 26% of steps and does **not** degrade — because
its holds are out-of-frustum only, i.e. they fire when the target has already left the image
and the searcher is sweeping anyway. **So "camera-frame hold is bad" is too coarse: it is bad
when it fires on a target that is still trackable.** Note the 2-seed reading of this variant
showed a false in-view non-overlap that vanished at the third seed — the task's "a single-seed
dip is noise" rule earning its place.

## 6. THE EXACT INJECTION CODE PATH, for the adapter

Everything is eval-side. `scripts/rsl_rl/v5s_student_noise.py` (new) plus ~15 lines in
`scripts/rsl_rl/eval_v5s.py` (argument + install call + result fields). **No file under
`src/isaac_so_arm101/training/` was modified.**

`install(cfg, spec, cam)` swaps exactly two terms of the POLICY group, before `gym.make`:

```python
cfg.observations.policy.target_bearing_cam.func  = StudentPerception     # 3-D, stateful
cfg.observations.policy.target_bearing_cam.params = {"spec": spec}
cfg.observations.policy.target_range_norm.func   = student_range_norm    # 1-D, reads the above
cfg.observations.policy.target_range_norm.params = {"spec": spec}
```

Terms 1-3 and 6 are untouched. The **gate still reads TRUE geometry** — `run_condition` calls
`mdp.camera_target_geometry` directly — so the metric cannot be contaminated by the injection.

**The adapter must reproduce V7c**, whose spec is, verbatim:

```python
"V7c": StudentNoiseCfg(
    bearing_level="hidden", bearing_level_occluded="hidden",
    bursts=True, burst_causes_dropout=False,     # bearing SURVIVES occlusion (OC-1)
    hold="world",                                # world-frame freeze, re-projected each step
    dropout_out_of_frustum=True,                 # the only true unavailability
    range_mode="held", prior_steps=30)
```

In deployment terms, that is:
1. **Bearing is always emitted while the target is in the image**, at HIDDEN-level quality
   (2.9 deg median / 21 deg p95) — do not gate it on the confidence head. OC-1 already says
   bearing survives occlusion; V3 says the searcher tolerates that quality with no measurable
   cost.
2. **Only leaving the image is unavailability.** On unavailability, hold.
3. **Hold as a WORLD POINT and re-project through the current camera pose each step** — not
   as a frozen camera-frame vector. V4b/V4a is the measurement behind this.
4. **Range may be held at its last available value** (V5b) or replaced by a workspace-centre
   prior (V5c); neither costs anything measurable.
5. **A 1 s cold start is affordable** as far as this study can tell — see 5.3's caveat.

**THE ONE THING THE ADAPTER PATH DOES NOT SETTLE.** Item 3 needs a camera pose in a fixed
frame, which is FK plus hand-eye — the `T_base_cam` composition `dual_piper_v5s_env_cfg.py:22-29`
calls "a prohibition, not a preference". This study injected the IDEAL: true sim poses, zero
hand-eye error. **It therefore measures the best case for that route and says nothing about
how much hand-eye rotation error the hold tolerates.** 5.4 softens this — a camera-frame hold
was fine when holds fire only out-of-frustum, which is V7c's own regime — so the FK route may
not be needed at all. That is one cheap experiment (sweep an injected hand-eye rotation error
into the world-frame hold, and compare against the camera-frame hold at the same hold rate),
and it is the thing to run before writing the adapter, not inside it.

## 7. ARTEFACTS

- `scripts/rsl_rl/v5s_student_noise.py` — the injector and the variant table.
- `scripts/rsl_rl/run_v5s_noise_matrix.sh` — the driver, one launch dir per variant x seed.
- `scripts/rsl_rl/aggregate_v5s_noise.py` — the table, spreads and non-overlap verdicts.
- `scripts/rsl_rl/eval_v5s.py` — `--variant` / `--hold` / `--noise-seed`, default-off no-op.
- `p3_results/v5s_noise/` — 44 launch dirs, `aggregate.json`, `phase1.log`, `phase2.log`.

Nothing was retrained, no adapter was written, and no v5-S cfg was changed, as instructed.
