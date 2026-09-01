# STEP 14 — why every dataset frame looks tilted: roll is a NULL DIRECTION in v5-S's reward

**Read this line first:** the dataset has no "normal" level-horizon frames as a distinct
population because **nothing in this system defines or rewards one**. `v5-S`'s pointing reward
is a function of the angle between the optical **+Z** and the target ray, which is *exactly
invariant to rotation about +Z*. Roll is therefore unconstrained at training time, arbitrary at
deployment, and the P3 generator reproduces that. This is a design consequence, not a bug and
not a sampling artefact.

**No code was changed in this step.** Investigation and one command, prompted by the
observation that every frame in the dataset appears rotated.

---

## 1. Level frames are not missing — they are a thin slice

`p3_results/isaac_housing_hidden_step13/manifest.csv`, n = 500:

| within | frames | share |
|---|---|---|
| +-5 deg of level | 10 | **2.0 %** |
| +-10 deg | 20 | 4.0 % |
| +-30 deg | 90 | 18.0 % |

Range **-146.6 .. +165.5 deg**, median **+36.2 deg**, roughly uniform across 30-deg bins.
Nothing excludes level; it is one narrow band of a wide distribution, which is why almost every
frame opened at random looks tilted.

---

## 2. THE MECHANISM — roll is a null direction in the reward

`left_camera_pointing_cone`:

```
reward = max(0, cos_angle - cos_half_fov) / (1 - cos_half_fov)
```

`cos_angle` is between the optical **+Z** axis and the ray to the target. **Rotating the camera
about +Z does not change it.** The bearing term has the same form. So neither reward term can
distinguish a level image from one rotated a quarter turn, and the policy has no gradient
toward levelling the camera.

The evaluation harness already says so in its own output, and has all along:

```
mean |a_j6| (null DOF)      0.2137      0.2163
```

**Consequence, measured in Step 12:** `model_399` commands **88.3 %** of samples beyond
+-45 deg from the home roll. That is not a quirk of the rollout — it is what "unconstrained"
looks like. The reward drives the target to the image CENTRE and leaves the horizon free.

### The generator is faithful to it

| source | beyond +-45 deg from home |
|---|---|
| P3 generator, unconstrained (Step 13) | 62 % |
| **`v5-S` `model_399`, actual** | **88.3 %** |
| P3 generator with `--max-roll-dev-deg 30` (Step 9) | 0 % |

The generator draws uniformly in the 0.9 **joint** envelope and derives the camera pose, so
roll falls out rather than being chosen. It slightly UNDER-samples extreme roll relative to
deployment. It is the closest of the three to the truth.

### What this is NOT

A mount error was considered and **ruled out by the operator**: the 45 deg yaw in
`left_zed_mount_joint` (`rpy="0 -1.5708 0.7854"`, composing into
`ZED_OPTICAL_OFFSET_QUAT = (0.92388, 0, 0, -0.38268)`) is physically correct. Recorded here
only because the arithmetic is a standing trap for the next reader: **a 90 deg yaw there would
put the home posture exactly level**, and the URDF has 45 deg, which is half of the `1.5708`
that was genuinely missing from this same joint in the 2026-08-14 bug. It looks like that bug
and is not. Do not re-open it.

| URDF yaw | home-posture horizon roll |
|---|---|
| **45.0 deg (actual)** | **+45.00 deg** |
| 90.0 deg | 0.00 deg |

---

## 3. WHY NO GATE CATCHES ANY OF THIS

**No gate can.** For sim-only work a rolled image is harmless: labels and images share one
camera, so the round trip closes at any roll. **Every P3 gate is roll-agnostic by
construction** — the same point `HANDOFF_STEP9` §4 made and the reason the question keeps
having to be asked deliberately rather than surfacing on its own.

It bites only at the perception student: a convolutional encoder is translation-equivariant,
**not rotation-equivariant**. Training on near-uniform roll means the network must learn every
orientation of the same scene — real capacity and real sample cost, invisible to every metric
currently measured.

---

## 4. THE DECISION THIS REFRAMES

The pending roll-sampling question has been posed as "how should the dataset sample roll".
That is the wrong frame. There are three options and they are not equivalent:

| # | option | cost | risk |
|---|---|---|---|
| 1 | **Leave it.** Dataset matches deployment. | perception student pays for rotation invariance in capacity and frames | none to correctness |
| 2 | **Weight the dataset toward level.** | cheap | **dataset stops matching deployment, and the gap is invisible to every gate.** This is the trap the Step 9 `roll30` run fell into |
| 3 | **Give `v5-S` a levelling term**, then sample to match. | a reward change -> retrain -> `model_399`'s published gate is redefined | the only option that makes perception easier WITHOUT a sim2real gap |

**Option 3 has never been costed**, and it is the one the question actually points at. Option 2
should not be chosen by default just because it is cheapest.

### The measurement that should precede the choice

Step 12's 88.3 % is over **all** timesteps, including search sweeps where the target is not
acquired. **Roll conditioned on "target in view / small bearing" may be far narrower.** If the
policy converges to a consistent posture while it is actually tracking, the frames that matter
for perception could be much more level than the aggregate implies — which would change the
answer.

That number is not in hand: Step 12 summarised the roll tensor and dropped the per-sample
pairing with `in_view`. Recovering it is **one re-run of `eval_v5s.py` (~40 s)** crossing the
two arrays that are already computed side by side in the rollout loop. It turns the decision
from a judgement call into a measurement and should be done first.

---

## 5. Running the live view at the final triple

The pinned constants are now the final triple, so the defaults are the thing under test:

```bash
cd /mnt/data/isaac_so_arm101 && env -u PYTHONPATH .venv/bin/python -u \
  scripts/analysis/live_centroid_view.py
```

224x126, 52.640 deg half-FOV, `fx 85.5066`, housing hidden, `core_percentile`. White `+` is the
GT projection, black `x` the measured centroid, yellow `o` the recovered point reprojected;
`SPACE` re-places, `q`/`ESC` quits. Writes nothing.

**Read it knowing the arm is STATIC at home**, i.e. at ONE roll (+45.6 deg), while the dataset
spans the full range. That difference is what looked like a 90 deg image rotation in Step 9 and
is not one — see `HANDOFF_STEP9` §4.

Variants: `--viewport_width/--viewport_height` (screen size, NOT the sensor), `--period`,
`--spheres`, `--keep_housing` (shows the lens-inside-housing artefact), `--resolution 154x112`
(the old camera, for comparison).

---

## 6. State

* **Changed:** nothing.
* **Open, unchanged:** the roll-sampling decision (now reframed as §4), and P4 main-set
  generation, still the one real blocker.
* **Recommended next:** the ~40 s conditioned-roll measurement in §4, before the decision.
