# STEP 29 — V9, hold on ALL no-target: **BOTH columns degrade. The STATIC column is NOT clean, so the adapter as specified does not work.**

Read-only on the policy. No retraining, no head change, no adapter code, `in_frustum` NOT
added to `head_sc`. One variant x 3 seeds + one reproduction check = 4 evals, **3.1 min**
wall-clock (20:37:11 -> 20:40:15).

Standing rule applied: **gate ratio and `tight<15 deg` are co-primary**; a degradation claim
requires the 3-seed [min, max] to lie entirely below the comparator's.

---

## 0. THE COMPARATOR IS UNMOVED — verified, not asserted

`eval_v5s.py` gained a per-condition diagnostics snapshot (see §4), which touches the
inference block. Re-running `V7ccam` seed 12345 under the edited script gives

    ratio 1.040693 · in_view 0.807981 · tight 0.374335

**bit-identical to STEP28 §0, which is itself bit-identical to STEP27's `V7cCAM_seed12345`.**
The edit reads counters that already existed; it draws no RNG and mutates no state.

## 1. V9, stated exactly. ONE axis vs V7c-cam.

```python
"V9": _v("V9", bearing_level="hidden", bearing_level_occluded="hidden", bursts=True,
         burst_causes_dropout=True,          # <-- THE AXIS (V7ccam: False)
         hold="camera", dropout_out_of_frustum=True,
         range_mode="held", prior_steps=30),
```

Occlusion now makes the estimate **unavailable**, so it triggers the same camera-frame hold
as leaving the frustum. That is what an adapter keyed on `c_hat < T_none` necessarily does:
STEP28 C found **no existing signal** separating in-frustum occlusion from out-of-frustum
(best oriented AUROC 0.687 against a 0.95 bar), and `c_hat` reads 0.0012 on HIDDEN
in-frustum against 0.0001 on out-of-frustum.

**Stated limitation, unavoidable:** with `burst_causes_dropout=True` the
`bearing_level_occluded` branch never fires, so its second `_perturb` draw is not taken and
V9's noise stream is not step-paired with V7c-cam's. That IS the axis, and it is the same
situation as every other pair in the STEP27 matrix.

## 2. THE PER-CONDITION TABLE — the requested split

Co-primaries. Non-overlap is scored against the **baseline** here; §2.1 scores it against
V7c-cam. STATIC = right arm (the target) stationary; MOVING = right arm in motion.

| variant | n | gate ratio min/mean/max | tight<15 **STATIC** | tight<15 **MOVING** |
|---|---|---|---|---|
| baseline (privileged) | 3 | 1.0376/1.0403/1.0453 | 0.3702/0.3868/0.3955 | 0.3750/0.3845/0.3931 |
| V4a bursts + HOLD camera | 3 | 1.0377/1.0403/1.0450 | 0.3299/0.3445/0.3521 **DEGRADED** | 0.3246/0.3351/0.3408 **DEGRADED** |
| **V7c-cam (comparator)** | 3 | 1.0254/1.0316/1.0407 | 0.3810/0.3989/0.4142 | 0.3743/0.3814/0.3859 |
| **V9 hold on ALL no-target** | 3 | 1.0321/1.0385/1.0463 | 0.3259/0.3417/0.3564 **DEGRADED** | 0.3199/0.3252/0.3296 **DEGRADED** |

| variant | in_view **STATIC** | in_view **MOVING** |
|---|---|---|
| baseline (privileged) | 0.7786/0.7863/0.7973 | 0.8081/0.8180/0.8334 |
| V4a bursts + HOLD camera | 0.7717/0.7816/0.7925 | 0.8008/0.8131/0.8281 |
| V7c-cam (comparator) | 0.7764/0.7843/0.7960 | 0.8005/0.8091/0.8187 |
| V9 hold on ALL no-target | 0.7669/0.7736/0.7839 | 0.7955/0.8034/0.8091 |

### 2.1 NON-OVERLAP VS V7c-cam, the one-axis comparison

| metric | V7c-cam [min, max] | V9 [min, max] | verdict | gap |
|---|---|---|---|---|
| gate ratio | [1.0254, 1.0407] | [1.0321, 1.0463] | overlaps — gate PASSES | — |
| **tight<15 STATIC** | [0.3810, 0.4142] | [0.3259, 0.3564] | **NON-OVERLAP, degraded** | **0.0246** |
| **tight<15 MOVING** | [0.3743, 0.3859] | [0.3199, 0.3296] | **NON-OVERLAP, degraded** | **0.0447** |
| in_view STATIC | [0.7764, 0.7960] | [0.7669, 0.7839] | overlaps | — |
| in_view MOVING | [0.8005, 0.8187] | [0.7955, 0.8091] | overlaps | — |

**The gate is blind to it again**, exactly as STEP27 §5.2 warned: V9's ratio 1.0385 sits on
baseline's 1.0403 and inside every spread. Scored on the pre-registered gate alone, V9 passes.

## 3. AVAILABILITY PER CONDITION

| variant | seed | avail STATIC | avail MOVING | applied err STATIC | applied err MOVING |
|---|---|---|---|---|---|
| V7c-cam | 12345 | 0.7055 | 0.7348 | 7.296 deg | 7.793 deg |
| V7c-cam | 12346 | not recorded | 0.7271 | — | 8.379 deg |
| V7c-cam | 12347 | not recorded | 0.7459 | — | 7.955 deg |
| **V9** | 12345 | **0.4677** | **0.4880** | **10.489 deg** | **11.636 deg** |
| **V9** | 12346 | **0.4720** | **0.4920** | 9.951 deg | 10.695 deg |
| **V9** | 12347 | **0.4827** | **0.4969** | 10.765 deg | 11.509 deg |

Availability falls from ~0.73 to **~0.48**: over half of all steps are held. The applied
bearing error inflates from ~7.8 deg to **~11.3 deg**, because the extra holds are the ones
that fire while the target is still in the image and still trackable.

Only seed 12345's STATIC column exists for V7c-cam — the per-condition snapshot is new in
this step, and the earlier runs were not re-run. Its two columns differ by 0.029, so the
V9-vs-V7c-cam availability contrast is not sensitive to that gap.

## 4. WHAT THE PRE-REGISTERED READING GOT RIGHT AND WRONG

> "the MOVING column will likely reproduce V4a's tightness drop" — **CORRECT.** V9 moving
> [0.3199, 0.3296] against V4a's [0.3246, 0.3408]: the same effect, marginally larger.

> "The STATIC column is the deployment case; if it is clean, the adapter holds on all
> no-target and needs no in-frustum signal." — **THE STATIC COLUMN IS NOT CLEAN.**
> [0.3259, 0.3564] against a baseline static floor of 0.3702 and a V7c-cam static floor of
> 0.3810. It degrades by essentially the same amount as the moving column.

**The mechanism says it had to.** "STATIC" freezes the *right* arm — the target. The *left*
arm, which carries the camera, is the searcher and is rotating in both conditions. A
camera-frame hold is broken by **the observer's own rotation**, not the target's motion
(STEP27 §5.1: "a bearing frozen in camera coordinates is carried off target by the searcher's
own corrective rotation"). A stationary fruit therefore buys nothing.

**This was already visible in V4a and was not reported.** V4a's static column, on disk since
STEP27, is [0.3299, 0.3521] — also non-overlapping with baseline. STEP27's aggregator reads
`roll_distribution["moving"]` only, so every `tight<15 deg` number in STEP27 and STEP28 is
the moving rollout. Correcting the record: **V4a degraded in both conditions, not just the
one that was tabulated.** No STEP27/28 verdict changes — the degraded variants were called
degraded and the clean ones are clean in both columns (V7c-cam static [0.3810, 0.4142]
overlaps baseline's [0.3702, 0.3955]) — but the "moving-only" reading was narrower than it
was described as.

## 5. WHAT THIS MEANS FOR THE ADAPTER — for your decision, not applied

An adapter that holds on all no-target frames costs **0.045 of tight<15 deg moving and 0.025
static**, non-overlapping in both, against V7c-cam. The three ways out, none taken here:

1. **Emit the bearing through occlusion** (V7c-cam as adopted) — needs a signal that
   distinguishes in-frustum occlusion from out-of-frustum, which STEP28 C says does not exist
   among current outputs. Adding `in_frustum` to `head_sc` is the recorded change you decided
   against.
2. **Hold as a WORLD point** — V4b vs V4a is the measurement; this removes the mechanism
   entirely rather than avoiding the trigger. Needs `T_base_cam` (FK + hand-eye), the
   `dual_piper_v5s_env_cfg.py:22-29` prohibition, and the hand-eye-error sweep STEP27 §6
   flagged as the thing to run before writing the adapter. **Untested at non-zero hand-eye
   error.**
3. **Accept the cost.** The gate still passes, in_view still overlaps, and the loss is in
   tracking tightness inside the cone. Whether 0.045 matters is a task question this study
   cannot answer.

Nothing here says which. The measurement is that option "hold on everything and skip the
signal" is **not free**, in the deployment condition specifically.

## 6. ARTEFACTS

- `scripts/rsl_rl/v5s_student_noise.py` — `VARIANTS["V9"]` added; nothing else changed.
- `scripts/rsl_rl/eval_v5s.py` — `injection_diagnostics_by_condition` (static + moving);
  the old `injection_diagnostics_last_condition` field keeps its exact prior value.
- `scripts/rsl_rl/aggregate_v9_conditions.py` — the per-condition table (new; the STEP27
  aggregator reads the moving rollout only and was left untouched).
- `p3_results/v5s_noise/V9_seed{12345,12346,12347}`, `_verify_V7ccam_repro2`, `phase4.log`,
  `aggregate_v9_conditions.json`.

Nothing retrained, no head changed, no adapter written, no `in_frustum` output added.
