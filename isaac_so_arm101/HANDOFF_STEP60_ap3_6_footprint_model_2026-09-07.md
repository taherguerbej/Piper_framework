# STEP 60 — AP-3.6: the footprint model. Characterisation complete; NO correction is supported, so no cells ran.

Branch `dev/hw-mainset`, REST, A_max = 0.30, K = 3, joint hold + hysteresis, w_r = 1, a3 not emitted,
frozen spec `PERCEPTION_SPEC_V1`. No policy, no retraining. **Entirely offline — zero GPU.**

## 0. What k actually measures (established from the source before any number was read)

STEP59 called the 1.101× "the footprint model", and **that was imprecise**. Reading the source:

* `true_vf` is `ap1_osc.vf_now` = `ap1_common.vf_perenv(p_cam_TRUE, leaf discs, CAMSS)[0]` — numerator
  **and** denominator from one analytic evaluator at the TRUE point with the occluders, at **`CAMSS`**,
  the intrinsics scaled by `--supersample 4` (4× linear, 16× pixel area).
* `n_red` is the **rendered** red-pixel count at **native** resolution (`ap1_common.red_mask_t`).
* `n_fp_hat` is `vf_perenv` at the **claimed** point, no occluders, **native** resolution.

So `k = (n_red / true_vf) / n_fp_hat` is **the RENDERER against the ANALYTIC silhouette**, plus a
claimed-vs-true point term that STEP59 already sized at `(r_hat/r_true)²` = 1.006. It is not one
footprint model against another.

## 1. A.1 — k's distribution and conditioning (918,756 CLEAR+LIVE frames, 24 cells)

**Overall: median 0.9963**, mean 0.9994, p10 0.9605, p90 1.0430, IQR 0.0408, sd 0.0372.

| by true range | med k | | by border px | med k | | by true vf | med k | | by occ_n | med k | | by θ | med k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| < 0.35 | 0.9919 | | 20–30 | 0.9712 | | 0.90–0.95 | 1.0022 | | 0 | 1.0000 | | < 5° | 1.0038 |
| 0.35–0.45 | 1.0000 | | 30–45 | 0.9915 | | 0.95–0.99 | 0.9886 | | 1–9 | 0.9933 | | 5–10° | 1.0000 |
| 0.45–0.55 | 1.0000 | | 45–60 | 0.9950 | | 0.99–1.00 | 1.0000 | | 10–49 | 0.9899 | | 10–20° | 0.9925 |
| | | | ≥ 60 | 1.0000 | | | | | | | | ≥ 20° | 0.9913 |

**There is no population-level footprint error.** k is 1.00 to three decimals in essentially every bin.
It is **not** a function of range (the model's 1/r² is fine), and border clipping moves it by 3 % only in
the thinnest bin (947 of 918,756 frames). **The premise that a ~10 % model error exists population-wide
is false**; STEP59's 1.101× was a five-env statistic, not a model constant.

k *does* rise steeply once the target is genuinely occluded — across the full LIVE range:

| true vf | 0.0–0.3 | 0.3–0.5 | 0.5–0.7 | 0.7–0.8 | 0.8–0.85 | 0.85–0.90 | 0.90–0.95 | ≥ 0.95 |
|---|---|---|---|---|---|---|---|---|
| median k | **2.609** | 1.130 | 1.056 | 1.045 | 1.002 | 1.021 | 1.002 | ~1.00 |

## 2. A.2 — k where the stop over-reads vs where it under-reads

| population | frames | median k |
|---|---|---|
| CLEAR+LIVE overall | 918,756 | **0.9963** |
| the 5 truncating-early stops (over-read) | 50 | **1.1276** |
| the 68 N2 under-read frames | 68 | **0.8994** (p10 0.830, p90 0.956) |

Per env, the over-reads: 1.169 / 1.280 / 1.109 / 1.056 / 1.128 (true vf 0.744–0.887, occ_n 6–12).

**k straddles 1.0 in BOTH directions, at the same operating point.** The brief anticipated exactly this:
*"If k is ~1.10 on the early stops and ~1.00 elsewhere, the over-read is conditional and a constant will
not fix it — say so."* **Saying so: it is conditional, and worse than the brief's case — a constant that
fixed the over-read (÷1.13) would push the 68 under-read frames from 0.899 to 0.796, deepening exactly
the failure that costs the N2 latches.**

## 3. A.3 — against the generator: the difference is nameable, and it is too small

`ap1_common.vf_perenv` **is** the label's own footprint function: every run asserts it equal to
`occluders.leaf_visible_fraction` at startup to `max|dvf| < 1e-12` and **0 pixel difference**
(`ap1_osc.py:610–616`). They cannot differ by a model term — they are the same code.

The one nameable difference is the **resolution** it is evaluated at: `CAMSS` (896×504) for `true_vf`,
native (224×126) for `n_fp_hat`. Measured directly, 393 synthetic partially-occluded sphere+disc configs
through the label's own function at both resolutions:

* native vf / 4× vf: median **1.0013**, p10 0.9638, p90 1.0364 — i.e. **0.1 % at the median, ±3.6 % at
  the tails**;
* footprint counts scale 15.99× ≈ 16 = the area ratio, as they must.

**The resolution term is an order of magnitude too small to explain a 13–28 % over-read.** What is left
is the *rendered* red mask departing from the *analytic* silhouette on partially-occluded frames —
anti-aliasing and leaf rendering at the occlusion boundary — which is **not a footprint model term at
all**, and is not predicted by any logged observable (it is flat in range, border, occ_n and θ).

## 4. B.4 — the correction, chosen and pre-registered: **NONE of (a), (b), (c) is supported**

| candidate | verdict | evidence |
|---|---|---|
| **(a) scalar k on `n_fp_hat`** | **REJECTED** | the principled scalar is the population median, **0.9963 ≈ 1.00 — a no-op**. And `vf_hat → vf_hat/k` is **monotone**, so it cannot change discrimination at all: AUC of `vf_hat` as a truly-CLEAR detector is **0.9841** and is *invariant* under it. A scalar is exactly a threshold move, nothing more. |
| **(b) k(r)** | **REJECTED** | k is flat in range: 0.9919 / 1.0000 / 1.0000. There is no range dependence to model. |
| **(c) replace `vf_perenv` with the label's footprint** | **REJECTED** | they are the *same function*, asserted equal to 1e-12 / 0 px every run. The only difference, resolution, is 0.1 % median / 3.6 % p90 — too small by an order of magnitude. |

Since (a) is only a threshold move, its whole reachable space was swept offline — **the prediction the
AP-3.3 discipline requires, written before any cell.** Exact on driving frames up to the first fire (the
trajectory before a fire is unchanged by the rule):

| T | fires | @truly CLEAR | trunc-early | never | false stops | recall | N2 latches |
|---|---|---|---|---|---|---|---|
| **0.90 (current)** | 40 | 0.825 | 7 | 32 | 0.097 | 0.900 | 0 |
| 0.92 | 6 | 0.833 | **1** | 66 | 0.014 | 0.800 | 0 |
| 0.94 | 1 | 1.000 | **0** | 71 | 0.000 | 0.725 | 0 |
| 0.95 | 0 | — | 0 | 72 | 0.000 | 0.600 | 0 |
| ≥ 0.96 | 0 | — | 0 | 72 | 0.000 | ≤ 0.525 | 0 |

**No threshold satisfies the bars.** T = 0.92 meets `trunc-early ≤ 2` but fails
`stops-at-truly-CLEAR ≥ 0.85` (0.833) and stops in only **6 of 72 envs**; T = 0.94 clears the truncation
bar with **one stop in the entire pool**. Raising the threshold removes early stops only by removing
*stopping*. **No threshold recovers a single N2 latch** — raising T can only reduce firing.

> **Predictions, on the record: any scalar correction the data supports is a no-op (k = 0.9963); the 5
> truncating stops would all still fire before their true exits under it; the 68 N2 under-reads would get
> worse, not better; and no threshold reachable by a scalar meets the pre-registered bars.**

## 5. B.5 — gate necessity

Moot under "no correction", but answered: of 995,222 claim frames with a finite `vf_hat`, **94,931
(9.54 %) exceed 1.036**, median 1.056, p90 1.114, **max 7.095**. Under a scalar k = 1.00 all of them
survive; even at k = 1.28, 1.04 % survive and the max is still 5.54. **The physically-impossible class
survives every scalar the data supports, so the upper gate stays NECESSARY** and the one-axis
with/without pair is not warranted.

## 6. C — the cells were NOT run, and that is the discipline working

Item 5 of AP-3.3's pattern is *predict offline first, then run*. The offline prediction says the only
correction the data supports is a no-op, and the only thing it could otherwise do — move the threshold —
fails the bars by construction. **Running 3 cells would have spent GPU to reproduce 0.542.** The ceiling
is therefore not re-priced, and:

* **(p) stays exactly as AP-3.3 pinned it**: `vf_hat ∈ [0.90, 1.036]` on claim frames, held 10, LIVE
  denominator, joint hold + hysteresis.
* **`PERCEPTION_SPEC_V1` is untouched — no spec bump, no manifest regeneration, no contract re-pin.**
  The STEP58 coupling rule is not triggered because nothing was adopted.

## 7. What this leaves for the stop, stated plainly

The +0.061 raw of headroom STEP59 measured is **real and still there**, but it is **not reachable through
the footprint model**. The detector's discrimination is already good (AUC 0.9841); its failures are 5
envs where the *rendered* mask disagrees with the *analytic* silhouette under partial occlusion, and no
logged observable predicts which frames those are. Fixing it needs a different lever than a denominator
correction — and that is a new question, not this task's.

**Scope kept:** no Stage 1, no K = 6/K = 10, no cue, no pulsed a3, no retraining, `freeze/sim-v1`
untouched, true-exit definition untouched.

**Artefacts:** `p3_results/ap36/k.{md,json,npz}`, `scripts/rsl_rl/aggregate_ap36_footprint.py`.
**Wall-clock:** ~25 min, **zero GPU**, zero cells.

**My own correction this step:** STEP59's "the over-read is in the FOOTPRINT MODEL" is **retracted**. The
footprint model is right to 0.4 % across 918,756 frames. The 1.101× was a 5-env conditional statistic,
and the real mechanism is the rendered mask vs the analytic silhouette at occlusion boundaries.

---

# ADDENDUM — A.3 completed as specified, on real frames

On the first pass I substituted a **synthetic** sphere+disc experiment for A.3's actual instruction
("compute the label's own footprint definition on the same frames from the P3 label code, the analytic
silhouette count `n_analytic_px` in the manifest, and compare to `vf_perenv`'s"). `n_analytic_px` **does
exist** — `p3_results/ap0/{leaf_k3,leaf_k6,leaf_k10,sphere}/manifest.csv` carry `n_analytic_px`,
`n_target_px`, `footprint_ratio = n_target_px / n_analytic_px`, `visible_fraction` and
`vf_analytic_leaf`. The real-frame comparison, which should have been the evidence the first time:

| set | frames | footprint_ratio median | **unoccluded only** | occluded only |
|---|---|---|---|---|
| leaf_k3 | 300 | 0.9412 | **0.9564** (n 210) | 0.6583 (n 90) |
| leaf_k6 | 300 | 0.9091 | **0.9545** (n 159) | 0.6267 (n 141) |
| leaf_k10 | 300 | 0.7812 | **0.9516** (n 96) | 0.5979 (n 204) |
| sphere | 292 | 0.9344 | **0.9344** (n 292) | — |

`visible_fraction / vf_analytic_leaf` = **1.0000** median on every set (p10–p90 within ±0.06 at K10) —
the label's visible fraction and the analytic leaf vf are the same quantity, as designed.

**Two things this establishes that the synthetic test did not.**

1. **There IS a nameable constant, and I understated it.** On UNOCCLUDED frames the rendered red mask
   counts **~95.5 % of the analytic silhouette** — 0.9564 / 0.9545 / 0.9516 / 0.9344 across four
   independent sets, i.e. a ~4.5 % under-count that is strikingly stable across K. That is the red
   mask's silhouette-boundary threshold, and it is a constant, not noise. STEP60 §3's phrasing —
   "not a nameable model term at all" — is **too strong and is corrected here**: the rendered-vs-analytic
   term is nameable and roughly constant. (The occluded columns are not a discrepancy: `n_analytic_px` is
   the UNoccluded footprint, so `footprint_ratio` there is ≈ the visible fraction itself.)

2. **It nonetheless changes no decision, because it is a different pairing.** The manifest pairs
   `_red_mask` with `synthetic.visible_fraction_from_depth`; the AP loop pairs `red_mask_t` with
   `vf_perenv` (leaf-disc). The AP loop's own k is **0.9963 at the population** — the two analytic
   routines differ by very nearly the compensating amount, which is why k lands on 1.00 and not on 0.955.
   So option **(c)** — swapping `vf_perenv` for the label's route — would **introduce** a ~4.5 % bias
   where there is currently none. (c) remains REJECTED, now on stronger evidence.

**Every verdict of STEP60 stands unchanged**: k is ~1.000 population-wide and straddles 1.0 conditionally
(1.128 on the 5 over-read frames, 0.899 on the 68 under-read frames); a scalar is a no-op and monotone;
no threshold meets the bars; the upper gate stays necessary; **no correction is supported and no cells
were run**; `PERCEPTION_SPEC_V1` is untouched, so no v1.1, no manifest regeneration, no contract re-pin.

**Addendum cost:** ~5 min, zero GPU.
