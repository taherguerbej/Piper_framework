# STEP 3 pre-registration — written BEFORE the ladder run, against no data

## What changes vs the STEP 6 screening

Exactly two things: the candidate set becomes a 16:9 **ladder** that brackets the predicted
crossing, and the depth reduction becomes `core_median`
(`r_core = max(0.20 * r_mask, 1.0 px)`) instead of the eroded full-mask median the sweep
had hard-coded. Field, settling, seed, N, detector and AA are unchanged.

| | |
|---|---|
| ladder | `112x63`, `128x72`, `144x81`, `160x90`, `176x99`, `224x126` (all exact 16:9) + `154x112` (incumbent anchor) |
| fx at 52.640 deg | 42.75, 48.86, **54.97**, 61.08, 67.18, 85.51, and 58.79 for the anchor |
| routes | 52.640 deg (derived effective FOV) and 55.000 deg (pinned), 384 poses each |
| estimator | `core_median`, the adopted `perception/depth_reduce.py` default. All four methods recorded per row. |

## The prediction, and how it can fail

STEP 6 measured, under the **full-mask median**, that 3-D error rises monotonically with fx
across 58.79 -> 85.51 because the range term rises faster than the bearing term falls. That
range term is the mask-size artefact: as the mask grows, the median samples a wider annulus
of a curved surface.

`core_median` pins the reduction neighbourhood at `max(0.20*r_mask, 1.0 px)`. Across this
ladder the 1.0 px floor binds everywhere except the largest/nearest cells (`160x90`,
`176x99`, `224x126` at 0.30 m, where `0.20*r_mask` reaches 1.02-1.43 px). **The
neighbourhood is therefore very nearly resolution-INDEPENDENT**, which is the whole point
of the fix.

**H1 (the fix works).** The range term stops rising with fx. 3-D error then becomes
bearing-dominated and **monotonically decreasing** across the ladder, the crossing moves
*out* of the tested range toward higher fx, and the optimum is the LARGEST rung
(`224x126`). STEP 6's ranking inverts.

**H2 (the fix does not cure it).** Range still rises with fx under `core_median`. Then the
crossing is real and physical, not an estimator artefact, and there is an interior optimum
the ladder will locate.

**H3 (interior optimum, moved).** Range rises but more slowly, so a crossing survives at a
higher fx than STEP 6 implied — an interior minimum somewhere in `144x81` .. `224x126`.

These are mutually exclusive and are decided by the sign of `d(range median)/d(fx)` and by
`argmin` of the 3-D median/p95 over the ladder. **I have not looked at any run output while
writing this.**

## Pre-registered read-out rules

1. The optimum is `argmin` of the **3-D median**, with the 3-D p95 reported beside it. If
   the two disagree, that is reported as a disagreement, not resolved by picking one.
2. A rung only counts as better than its neighbour if the **paired per-pose** delta's 95%
   CI excludes zero. Adjacent rungs that do not separate are reported as tied.
3. `full_mask_median` is recomputed on the same rows as the negative control. If it does
   NOT reproduce STEP 6's rising trend, the ladder run itself is suspect, not the estimator.
4. `depth_reduce.full_mask_median` must equal the sweep's own hard-coded estimator to
   0 mm. A non-zero value invalidates the comparison against every published P0.5 number.
5. Detection rate is checked first at every rung. `112x63` (fx 42.75) sits near P2's
   `98x70`, which was the one FALSIFIED resolution and had 62.6% strict detection; a
   detection collapse at the bottom of the ladder is an expected boundary, not a finding
   about the estimator.
