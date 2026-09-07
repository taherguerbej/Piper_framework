# STEP 61 — AP-3.7: K = 6. **The deployable planner–D4 gap stays inside the A/A band at K = 6 as well.**

Branch `dev/hw-mainset`, REST, A_max = 0.30, joint hold + hysteresis, w_r = 1, a3 not emitted, (p) as
AP-3.3 pinned, `PERCEPTION_SPEC_V1` untouched. No policy, no retraining, no stop change, no spec bump.

## 0. The spec note (documentation only)

Added to `PERCEPTION_SPEC_V1.md`, beside the contract test. **`PERCEPTION_SPEC_V1.json` is unmodified and
still verifies (`no drift`); no manifest regeneration, no contract re-pin** — the note is prose, and the
STEP58 coupling rule is not triggered.

> `vf_hat`'s population unbiasedness (**k = 0.9963** over 918,756 frames) is a **CANCELLATION of two
> ~4.5 % terms**: `red_mask_t` vs `vf_perenv` on the AP side, and `_red_mask` vs
> `visible_fraction_from_depth` on the label-generator side (measured 0.9564 / 0.9545 / 0.9516 / 0.9344 on
> the unoccluded frames of leaf_k3 / k6 / k10 / sphere). **Touch either analytic routine and the
> cancellation breaks silently** — `vf_hat` acquires a ~4.5 % bias, the stop's 0.90 threshold moves
> relative to the truth, and nothing in the running system complains. The contract test is what catches
> it (`n_red`, `n_fp_hat`, `vf_hat` pinned per frame; `red_mask_t`/`vf_perenv` hash-pinned by source), so
> run it after ANY edit to perception or label geometry, not only after edits to the spec.

## 1. A — the map at K = 6, beside K = 3

`ap3_map.py` with `--leaf-k 6`, reading the take-over states out of this step's own K = 6 cells.
Reconstruction check **PASS**: regenerated leaves + FK camera reproduce the cells' logged vf to
**max |Δvf| = 0.00089** (bar < 0.01). 520 PARTIAL take-over states from 12 cells.

| variant (ii′), executor geometry | K = 3 | **K = 6** |
|---|---|---|
| states | 435 | **520** |
| exists within 7 cm (150 steps) | 0.607 | **0.569** |
| **exists within 14 cm (300 steps)** | **0.862** | **0.838** |
| nearest-CLEAR distance, median | 5.0 cm | 5.0 cm |
| nearest-CLEAR distance, p90 | 11.0 cm | 11.5 cm |
| **residual subtracted below** | **0.138** | **0.162** |
| CLEAR viewpoint range, median | 0.368 m | 0.372 m |

**The PARTIAL population, and what K = 6 actually changes:**

| | K = 3 | K = 6 |
|---|---|---|
| PARTIAL / HIDDEN / CLEAR per 3 seeds | 73 / 14 / 297 | **130 / 32 / 222** |
| PARTIAL share | 0.190 | **0.339** |
| PARTIAL start vf: p25 / med / p75 | 0.419 / 0.649 / 0.806 | 0.393 / **0.647** / 0.811 |

**K = 6 makes many more envs PARTIAL, but not more deeply PARTIAL** — the start-vf distribution is
essentially identical (median 0.647 vs 0.649). And the geometry barely moves: nearest-CLEAR is 5.0 cm at
the median in both, p90 11.0 → 11.5 cm. **K = 6 is a bigger population of the same problem, not a harder
one per env.** That matters for reading everything below.

## 2. B — the four rows at K = 6

128 envs × 3 seeds, 300 steps, **one student spec (`student-gate-base-rd1d-diag`) on all four rows**, so
the only axes are {driver} × {stop} — a provenance the K = 3 table did not have (its D4 privileged row
came from STEP51 under the non-diag spec).

**A/A band, stated before any gap was read:** STEP51 §2.4 measured **±2 envs on the 72-env K = 3 pool**
(A/A over five drivers, success reproduced to 0–2 envs). The K = 6 pool is **130** envs, so the band
scales as √(130/72) to **±3 envs (±0.023 raw)**.

| row | stop | PARTIAL | succ@150 | **succ@300** | **of reach** | stops@trulyCLEAR | never | trunc-early | N1/N2/N3 | exec/cmd | blocked | inter-arm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| planner privileged | privileged | 130 | 0.377 (49) | **0.562** (73) | **0.670** | 1.000 (74) | 56 | **0** | 56/0/0 | 0.772 | 0.062 | 0.401 |
| planner deployable | (p) | 130 | 0.354 (46) | **0.492** (64) | **0.587** | 0.739 (69) | 61 | 16 | 52/9/0 | 0.770 | 0.057 | 0.401 |
| D4 memory privileged | privileged | 130 | 0.300 (39) | **0.523** (68) | **0.624** | 1.000 (70) | 60 | **0** | 60/0/0 | 0.789 | 0.034 | 0.398 |
| D4 memory deployable | (p) | 130 | 0.285 (37) | **0.477** (62) | **0.569** | 0.775 (71) | 59 | 15 | 54/5/0 | 0.788 | 0.032 | 0.398 |

**Metric correction carried in.** The stop fires on `vf_prev`, the state at step **k − 1**
(`ap1_osc.py:832`), so the frame the rule READ is `vf_aligned[k−1]`. STEP59 scored truncating-early and
stops-at-truly-CLEAR at `[k]`. The privileged rows are the control that settles it: at `[k−1]` they show
**exactly 0** truncating-early and **1.000** stops-at-truly-CLEAR, as a rule that fires only at vf ≥ 0.90
must; at `[k]` they spuriously showed 10 and 7. Everything above uses `[k−1]`, and **STEP59's K = 3
"5 truncating-early" is restated as 7** on the corrected frame.

## 3. The two gaps, against the band

* **privileged: planner − D4 = +5 envs** (0.562 vs 0.523, +0.038 raw) → **OUTSIDE the ±3 band.**
* **deployable: planner − D4 = +2 envs** (0.492 vs 0.477, +0.015 raw) → **INSIDE the ±3 band.**

At K = 3 these were **+3 envs (outside)** and **−2 envs (on the edge)**. Note the deployable gap's sign
**flipped** between K = 3 (−2, D4 ahead) and K = 6 (+2, planner ahead) while staying inside the band both
times — the signature of noise, not of a small real effect.

## 4. The gate attribution, asked for separately

Restating K = 3 on the same corrected alignment, so the two difficulties are comparable:

| | K = 3 | K = 6 |
|---|---|---|
| planner deployable, stops@trulyCLEAR | 0.786 (42) | 0.739 (69) |
| D4 deployable, stops@trulyCLEAR | 0.690 (42) | 0.775 (71) |
| planner deployable, trunc-early rate | 7/72 = 0.097 | 16/130 = 0.123 |
| D4 deployable, trunc-early rate | 13/72 = 0.181 | 15/130 = 0.115 |
| N2 (reached CLEAR, stop silent) rate | 4/72 = 0.056 | 9/130 = 0.069 (planner) |
| deployable − privileged cost, planner | −5 envs (−0.061) | −9 envs (−0.069) |
| deployable − privileged cost, D4 | −4 envs (−0.048) | −6 envs (−0.046) |

**The gate does NOT degrade materially at K = 6.** Stops-at-truly-CLEAR is 0.739 / 0.775 at K = 6 against
0.786 / 0.690 at K = 3 — mixed, and within the spread. Truncation rates are comparable (0.10–0.18 at
K = 3, 0.115–0.123 at K = 6). The stop's cost is roughly constant across difficulty (−0.046 to −0.069
raw). **So the deployable gap's absence at K = 6 is not an artefact of the gate collapsing** — this is a
driving finding, not a perception one, and the attribution the brief asked for comes out clean.

The STEP45 claim counts (254 → 215 → 154 of 300) predicted gate degradation with K. **In the loop it does
not show up** at K = 6 on these columns — the claim rate falls, but the stop still fires at truly-CLEAR
about as often, because a driver that reaches CLEAR gets many claim frames and only needs ten.

**What the deployable stop actually does is erase the planner's advantage preferentially**: it costs the
planner **9 envs** and D4 only **6**. The better driver reaches CLEAR more often and therefore exposes
itself to the early-stop failure more often. That is the whole of the difference between a +5 privileged
gap and a +2 deployable one.

## 5. PRE-REGISTERED READING, APPLIED VERBATIM

> *"If it stays inside the band at K = 6 as well: scripted recovery is at the ceiling on this executor at
> both difficulties, and the honest conclusion is that the contribution is the SYSTEM (executor contract,
> calibrated stop, measured ceilings), not a learned policy. Say so plainly; do not train to produce a
> result."*

**It stayed inside the band.** Saying it plainly:

**Scripted recovery is at the ceiling on this executor at both K = 3 and K = 6. Under deployable
conditions a learned driver has no measurable room at either difficulty. The contribution of this work is
the SYSTEM — the executor contract (o)/(n), the calibrated stop (p), the frozen perception spec with its
regression guard, and the measured ceilings with their residuals — not a learned policy.** Stage 1 should
not be launched to produce a result; on this evidence there is no result there to produce.

The one thing that IS outside the band at both difficulties is the **privileged** gap (+3 envs at K = 3,
+5 at K = 6): better *information* about where to go is worth something, consistently. It is the
deployable **stop** that erases it. That points at the stop, not at the driver — and STEP59 already sized
that headroom at +0.061 raw and STEP60 showed it is not reachable through the footprint model.

## 6. Artefacts, scope, wall-clock

`p3_results/ap37/k6.{md,json}`, `p3_results/ap37/map_k6/`, `p3_results/ap37/k6/` (12 cells),
`scripts/rsl_rl/run_ap37_k6.sh`, `aggregate_ap37_k6.py`; `ap3_map.py` gained `--cells-root` /
`--cell-pattern` (defaults byte-identical to before).

**Scope kept:** no Stage 1, no K = 10, no cue, no pulsed a3, no retraining, no stop or spec change,
`freeze/sim-v1` untouched.

**Wall-clock:** 12 cells 22:35:46 → 22:48:19 = **12.5 min GPU**; the map 25 s; the rest offline.
Session ~35 min.
