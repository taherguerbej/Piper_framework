# Review — AP-3.1 brief, verified against the code

Reviewed 2026-09-07 on `dev/hw-mainset`. Covers the v2 brief, with the v1 review's points folded in.
Every claim was checked against the repo rather than recalled; file:line is given throughout.
**Four blocking issues, seven worth fixing, six minor**, plus one correction to my own earlier review.

## Overall

The shape is right: anchor first, executor pins before any training, pre-registered bars, one axis per
comparison, a STOP branch in item 4 that hands `a₃`'s trainability back rather than forcing it, two
stop rows in item 6 so planner capability and stop quality are separated, and the (c) residual
subtracted before any verdict. Item 0 reverses a default I argued against baking in, and I agree with
it. What follows is where the brief and the code disagree.

---

## BLOCKING

### B1. Item 4's "range task weight" does not exist in this solve

`ap1_osc.py:16` states the solve, `:272` and `:285-286` implement it:

```
qdot = argmin ||Jv qdot - (v_tan + v_rng)||^2 + rho^2 ||Jw qdot - w_des||^2 + lam^2 ||qdot||^2
                            ^^^^^^^^^^^^^^^
v_des = v_tan + v_rng                                    # :272  -- ONE 3-row linear task
M = cat([Jvc, rho * Jwp]); b = cat([v_des, rho * wp])    # :285-286 -- rho weights ANGULAR vs LINEAR
```

The radial and tangential commands are **summed into a single linear residual before the solve**.
There is no range task to weight. Any scalar on the linear block scales `v_tan` and `v_rng`
*together*, leaving their ratio — the broken thing — unchanged. STEP53 §1 already diagnosed it: the
ratio is −0.08 because "the radial command is buried by the tangential and pointing terms of the same
[solve]". Weighting the block it is buried in does not unbury it.

**Fix.** Split the linear residual along the optical axis and weight the parts separately:

```
w_r^2 || fh . (Jv qdot) - fh . v_rng ||^2  +  w_t^2 || P_perp (Jv qdot - v_tan) ||^2  +  rho^2 ||...||^2
```

with `fh` the unit range direction already computed at `:231-237`. This is a real executor edit, not
"one parameter" — but it carries a clean bit-identity control: **at `w_r = w_t = 1` it must reduce to
the current solve exactly**, a stronger check than the brief's, costing one cell.

### B2. The anchor confounds every "report beside STEP53" comparison — and breaks item 4's bitid cell

Item 0 keeps the off-park anchor in `run_ap3_step52.sh:31` / `run_ap2_step51.sh:18`. But **every
STEP53 number the brief compares against was measured at REST**: the §4 stop table, the (e) A=0.45
bars, the (f) ceiling 0.597/0.693, and the §1 bit-identity reference. Verified from the reference
cell's own log:

```
p3_results/ap1c/wall_j6free_A0.30_seed12345/log.txt
  [regime] ... 'fixed_anchor': [-0.7249, 2.494, -2.3962, 1.0888, 0.7642, -0.2077]
run_ap1c_wall.sh:7   REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
```

Consequences:

- **Item 4's bit-identity check cannot pass as the scripts stand.** The `bitid` block inherits
  `$ANCHOR` through `BASE` (`run_ap3_step52.sh:32`) and will not reproduce a REST cell array-for-array.
  *That trap was introduced by my own edit today; the brief does not account for it.*
- **Items 2 and 6 would change two axes at once** (anchor + the fix) against a one-anchor baseline.

There is **zero 128-env evidence on the park**. The only 128-env alternative-anchor run to date was
`HOME_POSE_OPEN`, which fails the occlusion bar at 13.5 %. The brief's own logic — the park is not
adopted until the 2×2 runs — argues for running all of AP-3.1 at REST.

**Fix.** Revert `ANCHOR` to REST in both run scripts and carry the park only as the pending 2×2. If
the park stays in play, the bitid cells must at minimum pass `--right-anchor-q -0.7249 2.4940 -2.3962
1.0888 0.7642 -0.2077` explicitly.

### B3. Item 5 is not "aggregation only, no GPU"

`v5s_student_adapter.py:243-295` computes the occluder observables. The mask is

```python
occ = hit & torch.isfinite(d) & (d > 0.0) & ((t - d) > _C.TOL)     # :283
```

— **any** depth-buffer surface nearer than the claimed sphere. Robot-link pixels are **not** excluded;
no FK mask enters this function. What is logged is `occ_sector` (8 bins) and `occ_n` (a scalar, `:295`).
Link pixels cannot be subtracted from an 8-bin histogram after the fact.

So "robot-link pixels excluded via the FK mask before counting" is a **change to the logged quantity**:
an adapter edit, a GPU re-run of the (b)+(g) cells, and — since it touches the in-loop adapter — its own
bit-identity check. Either re-scope item 5 to the mask that exists (stating that link contamination is
unquantified), or budget it as a code+GPU item.

### B4. The frozen denominator is under-specified, mis-reads across the band, and fights item 4

`n_fp_hat` is **not a function of range**. It is `vf_perenv` at the claimed 3-D point (`:268`),
including image-border clipping via `_C.PAD` — so it varies with where the point projects, not only
how far it is. "Computed once from the last trusted range" does not define it.

A genuinely frozen scalar is also wrong across the legal band. `n_fp ∝ 1/r²`, band [−5 %, +10 %] r0:

| range | true n_fp vs frozen | vf_hat error |
|---|---|---|
| 0.95 r0 | ×1.108 | **+10.8 %** (over-reads) |
| 1.10 r0 | ×0.826 | **−17.4 %** (under-reads) |

That is **larger than the bias the scalar calibration corrects**. At 0.95 r0 a frame whose true vf is
0.85 reads 0.85 × 1.108 = **0.94 → fires the stop**, precisely the direction item 2 pre-registers will
fall below 0.05. And **item 4 makes it worse the better it works**: a trained `a₃` deliberately parks
the range at band edges, so items 2 and 4 are in direct conflict.

The brief also asks for two incompatible things in item 4's coupling check. Under a truly frozen
`n_fp`, `max |Δ n_fp| = 0` holds *by construction* and tests nothing; meanwhile moving out to 1.10 r0
shrinks `n_red` by 0.826 with no occlusion change, so `vf_hat` drops 17 % through `n_red` alone —
which is the very coupling the check claims to rule out.

**Fix — freeze the range estimate, not the pixel count.** Minimal form:

```
n_fp(t) = n_fp_entry * (r_entry / r_FK(t))^2
```

with `r_FK` the FK-propagated range to the frozen base-frame point — **exactly the quantity item 3
already maintains each step**. Fuller form (also handles border clipping): recompute `vf_perenv` at the
FK-reprojected frozen point. Either removes the claim noise (the real defect) while tracking the
geometry (which is known), makes items 2 and 4 compatible, and turns the coupling check into a real
test: on a CLEAR target, `vf_hat` at r\* = 1.10 r0 must equal `vf_hat` at r\* = r0 **within one quantum**.

---

## SHOULD FIX

### S1. (p)'s re-pin criterion is finer than the A/A band
The A/A band is ±2 envs on 72-env pools = **±2.8 points**, and 72 is the right pool: (f) is scored on
72 (STEP53 §6: `| (f) planner | 72 |`), i.e. 24 PARTIAL starts × 3 seeds. Item 2 re-pins (p) on "true
success **within 2 points** of the true_vf row" — inside the noise band, so it cannot be resolved.
Widen to ≥ 3 points, or state it as an ordinal (never worse than the reference row).

### S2. The bias scalar is fitted and applied in-sample
"Fitted on the (b) re-run's CLEAR population … applied" to that same run's stop decisions violates the
3-seeds rule. Fit on seed 12345 and apply to 12346/12347, or fit on the existing STEP53 (b) logs — a
separate population.

### S3. Item 5's bar is loosened relative to (g)'s pre-registration
`ap3_occ_map.py:18` pre-registers **"within 22.5 deg — the SAME sector. Bar: >= 0.85"**. Item 5 sets
0.70. Gate-open frames in the first 30 steps *are* a different population, so a different bar can be
legitimate — but it must be declared as a **new** pre-registration with that rationale. As written it
reads as moving a bar that failed.

### S4. Item 0's fallback is the same experiment
After the revert, `./run_demo.sh 1` with no arguments **is** REST. "Run the same seed once more at REST
explicitly" repeats the identical configuration. Delete it, or make the fallback the REST control at
128 envs — which is what would actually attribute the 6.8 mm / no-freeze episode.

One episode also cannot verify "returns to the documented ~2.7 mm band": 2.7/3.6 mm is med/p90 at
N=32, and a single draw above p90 is unremarkable. Call it a sanity check, or run N=32 at that box.
Recorded fact: at seed 4343 the freeze failed with **both** wrist angles, so it is not the wrist — if
it also fails at REST, the seed is hard and the anchor is exonerated on that episode, though still
unmeasured at scale.

### S5. Item 3(a)'s stacking is ambiguous, and 3-without-2 is worth running
"env 90's exact configuration, 450 steps, one cell" — with or without item 2's denominator? Item 3
fixes a *hold* pathology and item 2 a *stop* pathology, so the env-90 cell is the natural
3-without-2 control, it is one cell, and it is the only way to learn whether the hold alone fixes
env 90. **I would run it**, and say so in the caption rather than declaring it not required.

### S6. Item 4's exec-ratio bar is measured where the barrier opposes it
A **sustained** `a₃ = +1` drives r to 1.10 r0 — the band edge, where the barrier itself resists further
outward motion. The executed/commanded ratio collapses toward 0 there for *any* weight. Measure during
the **approach** (|r − r\*| above a threshold you name), not over the sustained hold.

### S7. The PRIOR-range fallback hands the box-centre prior to HIDDEN starts
"else the PRIOR range" applies precisely to episodes that never had a trusted claim. STEP38 measured
prior-driven claims 15 mm–1.5 m off. Split the false-stop column into trusted-range vs prior-fallback
entries, or the fallback's failures hide inside the aggregate.

---

## MINOR

- **`n_occ` is called `occ_n`** in the adapter (`:258, :295`), and `n_occ` already means something else
  (`ap1c_latch_clear.py:21` — a count of occluded *envs*). Rename to avoid a silent mix-up.
- **Pin the gate's units.** `5 ≤ occ_n ≤ 20` is **pixels at 224×126** — write that in, per the
  "units that carry their scale" rule.
- **State the vf_hat quantum where the bars are.** `:250` documents it: one pixel of a 28 px footprint
  is **0.036** of `vf_hat` — not the label's 0.02 (STEP45). Bars near 0.90 sit ~3 quanta apart.
- **"Projection ON" is `--wall-aware`** (`ap1_osc.py:93-94`, `ap1_common.wall_project`). Name the flag.
- **Item 6: name the population.** The run is 128 envs × 3 seeds; the (f) row is scored on **72**
  PARTIAL starts. 0.597/0.693 are over the 72.
- **Item 1's re-read**: `ap3_map.py`'s budget is `--max-cm` (default 14.0, `:154`); 10.5/21 cm needs
  `--max-cm 21` with 10.5 read off the curve. `--band-hi` already defaults to 0.10 (`:156`).

---

## Per-item notes not covered above

- **Item 1** is otherwise sound. Two unstated things: `wmax` 0.12 → 0.15 raises the commanded angular
  rate — say whether that stays inside deployment velocity legality, since the winner becomes A_max's
  justification. And winner-on-one-seed-then-3-seeds is a mild forking-paths risk, acceptable here only
  because the bars are fixed in advance.
- **Item 3**'s base-frame hold is the right primitive — holding the FK-reprojected latched point rather
  than the live claim is the correct separation, and it is what makes B4's fix cheap.
- **Item 6**: v2 resolved what happens to `a₃` if item 4 STOPs ("emitted only if item 4 passed"), but
  **the range weight itself is still undefined on that branch**. Name it (the old value).
- **The wrist-camera question is correctly out of scope** under "no retraining". For the record,
  today's 7-cell 128-env sweep says levelling is not an improvement on the frozen executor
  (`tight<15` −0.013, `bearing p95` +4.3°), so nothing is lost by excluding it.

---

## Correction to my own earlier review

My v1 review said *"'A/A band ±2 envs on 72-env pools' — every pool here is 128; restate the band for
128 or it can't be applied."* **That was wrong.** The scored pools in items 2, 3 and 6 are the
PARTIAL-start populations — 24 per seed, 72 across three seeds — so the brief's 72 is correct as
written and the band applies directly. The real problem is the opposite of what I said: the band is
fine, and it is **(p)'s 2-point margin that is too fine for it** (S1).

---

## Minimal edit list

1. Revert `ANCHOR` to REST in `run_ap3_step52.sh:31` and `run_ap2_step51.sh:18` — or pass REST
   explicitly on item 4's bitid cells. **(B2)**
2. Rewrite item 2's change as "n_fp tracked from the FK-reprojected frozen base-frame point", and
   item 4's coupling check as "vf_hat equal within one quantum on CLEAR". **(B4)**
3. Rewrite item 4's change as a radial/tangential split of the linear residual, with `w_r = w_t = 1`
   as the bit-identity control. **(B1)**
4. Re-scope item 5 as code+GPU, or drop the FK-mask exclusion and say link contamination is
   unquantified. **(B3)**
5. Widen (p)'s margin past the ±2.8-point A/A band. **(S1)**
6. Out-of-sample the bias scalar; declare item 5's 0.70 as a new pre-registration. **(S2, S3)**

**If only two things change: run all of AP-3.1 at REST (B2), and replace the frozen `n_fp` with a
range-tracked one (B4).** Without the first, the comparisons do not mean what the brief says they mean;
without the second, item 2 likely fails its own pre-registration and item 4's coupling check is
unpassable as written.

Rough cost with those edits: items 1–4 and 6 are ~30 GPU cells sequential, 1–1.5 h, feasible in one
sitting if RAM is kept clear (one Isaac process at a time). Item 5 moves from free to ~6 cells.
Item 0 is minutes.
