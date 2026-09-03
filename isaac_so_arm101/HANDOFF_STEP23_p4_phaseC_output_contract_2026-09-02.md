# STEP 23 — P4 Phase C: the output contract. Gc1 PASSES on all three runs, Gc2 does not fire, and the confidence head beat its own pre-registered ceiling

**Read this line first:** **Gc1 = 1.0000 / 1.0000 / 0.9960** against a 0.98 bar, with **zero
PARTIAL leaks and zero HIDDEN leaks in all three runs** — every false claim is the position
head's tail, as pre-registered. **Gc2 does not fire** (the non-overlap rule is not met in
either direction; two of three Phase C runs are *better* than every Phase B run). The
headline safety metric, false-high-confidence on HIDDEN, is **0.0000 in all three runs**
against a 0.01 bar. **The observed Gc1 exceeds the pre-registered oracle ceiling of
0.988–0.992**, and §5 explains why with the one measurement that keeps the claim honest —
the head is not simply smarter than the label. Wall-clock **≈ 40 min**. Nothing committed.

---

## 1. DECISIONS — echoed verbatim

```
  section 4.3 HEAD DECISION -- CLOSED. Geometric head under D1a+D1b+D1c adopted;
  direct-MSE-XYZ the recorded rejected alternative (STEP21 section 4, pre-registered
  rule met). Not reopened.

  OUTPUT CONTRACT OC-1 (spec addition; route unchanged): the student emits
  (1) bearing, always, from the keypoint; (2) range with confidence c_hat;
  (3) a no-target state. Bearing steers the searcher in every regime (via the
  FRESH/HOLD/PRIOR gate, keyed on T_bearing); range is consumed by the reacher
  ONLY when c_hat >= T_range; c_hat < T_none means explore.

  D2 -- confidence head:
  D2a target = raw visible_fraction from the npz (NOT the section 4.4 table's 1.0/0.0
       -- they differ on 30 train frames; state it). Loss = section 4.4 term 5,
       L_conf = BCE(conf, vf), weight 1.0 as section 4.4 states.
  D2b = the spec's EXISTING head_sc logit (GlobalAvgPool(128) -> MLP(128->128->2)
       -> [z_learned_raw, confidence_logit]), which HeadGeom already computes and
       discards. ZERO new parameters; 406,861 byte-identical to Phase B. No
       separate MLP.
  D2c thresholds: T_range = 0.90 (== "predicted CLEAR": PARTIAL vf <= 0.90 by
       the contract's tau_hi), T_none = 0.10, T_bearing = 0.15. All reported as
       sweeps, none tuned here. PRE-REGISTERED EXPECTATION (STEP22 section 2.5): route
       correctness has a cliff at vf 0.5-0.75, not at 0.9 -- the sweep will show
       T_range conservative by one bin. Expected, not a discovery.
  D2d HIDDEN frames TRAIN: L_conf on all 3,590 train frames; position/keypoint/
       heat terms MASKED BY ROW INDEXING (wgt > 0), never by weight
       multiplication -- 98 train HIDDEN frames carry NaN uv_star BY DESIGN and
       NaN*0 = NaN kills the batch. Do NOT nan_to_num the labels. Same masking
       in the control run.

  LD-1 (filed, not fixed here): the visibility label counts scene occluders only,
  not the robot's own links -- 15 CLEAR pilot frames (0.5%) have the target
  behind the arm at 4-28 cm with vf = 1.0; test frame 2014 is a false claim by
  construction (>200 mm on all Phase B runs). Fix belongs to the label generator
  before the main set. Phase C proceeds with it inside Gc1's budget.

  DEPLOYMENT ENVELOPE: target < 1.0 m at deployment. Pilot spans 0.29-2.58 m,
  not regenerated. EVERY metric reported twice: aggregate, and GT range < 1.0 m.
  Gates judged on < 1.0 m; aggregate is context. Range bins [0.25,.5) [.5,.75)
  [.75,1.0) [1.0,2.6) for CLEAR error and PARTIAL bearing. Range histogram
  already in STEP22 section 2.1 -- cite, don't recompute.
```

Standing rules as stated, plus: **a 3-run min-max band is NOT a tolerance; the only
admissible 3-run test is non-overlapping ranges.** Applied in §4.

**D2a's stated divergence, measured:** raw `vf` differs from §4.4's table (CLEAR→1.0,
HIDDEN→0.0) on **30 train frames** — 27 CLEAR with `vf ∈ (0.90, 1.0)` and 3 HIDDEN at
0.07/0.09. Raw `vf` was used throughout, as pinned.

**D2b verified, not asserted:** `check_zero_params_added` compares Phase B's net to Phase C's
— **406,861 == 406,861, state_dict keys identical.** The subclass re-reads the same `self.sc`
module that `HeadGeom` already ran and discarded, so a Phase B checkpoint loads into the
Phase C class unmodified. That is what `--phase step0` relies on.

**The D2d pin was real, and it is now a standing assert.** `check_nan_tripwire` builds a batch
of 31 CLEAR frames plus one of the 98 NaN-`uv_star` HIDDEN rows and asserts both halves:
Phase B's weight-multiplied loss returns **NaN**, D2d's row-indexed loss returns **0.9710**.
A second assert, `check_loss_equivalence`, shows the two are **bit-identical (relative
difference 0.00e+00)** on HIDDEN-free batches, so D2d changes only what it was meant to.

---

## 2. STEP 0 — the bearing the searcher will steer by, before L_conf existed

Phase B head (b), seed 20260902, its selected checkpoint. Bearing = angle between the
back-projected **keypoint** ray and the GT centre direction from `point_cam_star`; it never
touches `uv_star`, so all 98 NaN-label frames are included.
`p3_results/p4_smoke_p2/20260902_161534_phasestep0/step0.md`.

**Pooled over all four splits** (deg):

| population | n | median | p95 | | n (< 1.0 m) | median | p95 |
|---|---|---|---|---|---|---|---|
| CLEAR (reference) | 3004 | **0.170** | 0.392 | | 2810 | 0.170 | 0.394 |
| PARTIAL vf [0.00,0.25) | 123 | 1.200 | 3.557 | | 109 | 1.227 | 3.147 |
| PARTIAL vf [0.25,0.50) | 189 | 0.682 | 2.044 | | 178 | 0.697 | 2.019 |
| PARTIAL vf [0.50,0.75) | 226 | 0.459 | 1.414 | | 214 | 0.475 | 1.445 |
| PARTIAL vf [0.75,0.90) | 142 | 0.320 | 0.800 | | 140 | 0.325 | 0.803 |
| PARTIAL all | 680 | **0.541** | 2.117 | | 641 | 0.545 | 2.092 |
| HIDDEN in-frustum | 715 | **2.888** | 21.455 | | 674 | 2.860 | 18.174 |
| HIDDEN out-of-frustum | 601 | 63.466 | 168.540 | | 376 | 65.276 | 170.547 |

Test split, `< 1.0 m`: CLEAR 0.174 / 0.396 (n 258); PARTIAL by vf bin 2.024 / 0.836 / 0.507 /
0.478 (n 8 / 14 / 21 / 9); HIDDEN in-frustum 3.217 (n 59), out-of-frustum 60.262 (n 34).

**This is the measurement that justifies OC-1, and it is stronger than the contract assumed.**
Where range collapses, bearing degrades *gracefully*: at `vf < 0.25` the 3-D error is ~190 mm
(STEP22 §2.3) while the bearing is still **1.2° median**. Even on **HIDDEN in-frustum** frames
— nothing of the target visible — the keypoint lands **2.9° median** from the true direction.
The out-of-frustum median of 63° is bounded below by the angle to the frustum edge and says
nothing about the keypoint, which is why the split was pinned. Test CLEAR bearing by range bin
is flat: 0.145 / 0.181 / 0.259 / 0.152° over [0.25,0.5) / [0.5,0.75) / [0.75,1.0) / [1.0,2.6).

`c_hat` from this checkpoint is an **untrained** logit and is reported nowhere.

---

## 3. Gc1 — precision of the range claim: **PASS on all three runs**

`< 1.0 m` test population (258 CLEAR + 52 PARTIAL + 93 HIDDEN = 403), at the val-selected step.

| seed | sel. step | claims | **prec @10 mm** | verdict | false @10 mm | CLEAR / PARTIAL / HIDDEN | prec @20 mm | recall (true CLEAR) |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 5000 | 253 | **1.0000** | **PASS** | 0 | 0 / 0 / 0 | 1.0000 | 0.9806 |
| 20260902 | 5250 | 253 | **1.0000** | **PASS** | 0 | 0 / 0 / 0 | 1.0000 | 0.9806 |
| 20260903 | 4500 | 253 | **0.9960** | **PASS** | 1 | **1** / 0 / 0 | 1.0000 | 0.9806 |

Aggregate (context, all ranges): 276 claims per run, precision 1.0000 / 1.0000 / 0.9964, the
single false claim again CLEAR-only. No run's budget was binding.

**Attribution, as pre-registered.** Across three runs there is exactly **one** false claim:
seed 20260903, frame 3714, `c_hat` 1.000, error 12.4 mm — a CLEAR frame, i.e. the *position*
head's tail, which the confidence head has no means to act on. It is inside the spec's own
20 mm budget, which is why precision @20 mm is **1.0000 everywhere**. **PARTIAL and HIDDEN
leaks are zero in every run** — the thing Gc1 exists to catch did not happen once.

**Observed Gc1 (0.9960–1.0000) exceeds the pre-registered oracle ceiling (0.988–0.992).**
That is not a contradiction: the ceiling was computed under `c_hat = vf`, a **label-faithful**
oracle, and the trained head is not bound to the label. See §5 — with the caveat that keeps
the claim honest.

**Claim recall is 0.9806 in all three runs** — 253 of 258 true-CLEAR frames claimed. The five
withheld frames are **the same five in every run**: 207, 2014, 2277, 3149, 3715. Two of them
(2277 at vf 0.984, 3149 at vf 0.915) are the only two `< 0.95`-vf CLEAR frames in the test
split; 2014 is LD-1's frame. The head is withholding on a *consistent, identifiable*
population, not at random.

---

## 4. Gc2 — no CLEAR regression: **does not fire**, and the control attributes it

`< 1.0 m` test CLEAR, val-selected step. Reference = Phase B head (b) (STEP22 §2.2).

| run set | median mm (3 runs) | p95 mm (3 runs) | median non-overlap worse? | p95 non-overlap worse? |
|---|---|---|---|---|
| Phase B (reference) | [1.47, 1.54, 1.63] | [5.11, 5.26, 5.71] | — | — |
| control (+HIDDEN frames) | [1.34, 1.43, 1.53] | [5.01, 4.64, 5.35] | **no** | **no** |
| **Phase C (+HIDDEN +L_conf)** | **[1.81, 1.21, 1.21]** | **[4.61, 4.08, 4.14]** | **no** | **no** |

**Gc2 verdict: PASS — within noise.** Phase C vs the control, isolating L_conf: non-overlap
worse on median **False**, on p95 **False**. Under the min-max band the task text originally
carried, seed 20260901's 1.81 mm would have "failed" alone; under the pinned rule it is one
run of three straddling the reference, which is what three points can actually support. Every
Phase C p95 is *better* than every Phase B p95, and two of three medians are better than every
Phase B median.

### CLEAR test error by range bin (median / p95 mm)

| seed | set | [0.25,0.5) n=134 | [0.5,0.75) n=80 | [0.75,1.0) n=44 | [1.0,2.6) n=23 | < 1.0 m | aggregate |
|---|---|---|---|---|---|---|---|
| 20260901 | C | 1.39 / 2.69 | 2.27 / 4.34 | 3.29 / 6.78 | 3.77 / 6.96 | 1.81 / 4.61 | 1.99 / 5.05 |
| 20260902 | C | 1.03 / 1.84 | 1.53 / 3.24 | 2.28 / 5.58 | 2.65 / 4.88 | 1.21 / 4.08 | 1.28 / 4.44 |
| 20260903 | C | 0.98 / 1.85 | 1.41 / 3.12 | 2.56 / 5.42 | 3.18 / 4.18 | 1.21 / 4.14 | 1.33 / 4.18 |
| 20260901 | ctl | 1.05 / 1.95 | 1.57 / 3.67 | 2.92 / 6.44 | 4.08 / 7.96 | 1.34 / 5.01 | 1.40 / 5.39 |
| 20260902 | ctl | 1.17 / 2.55 | 1.85 / 4.44 | 2.90 / 6.11 | — | 1.43 / 4.64 | 1.57 / 5.16 |
| 20260903 | ctl | 1.18 / 2.18 | 2.01 / 4.18 | 3.41 / 6.69 | — | 1.53 / 5.35 | 1.60 / 5.63 |

### The one-axis control — HIDDEN frames in the batch stream, L_conf NOT trained

| seed | sel. step | `< 1.0 m` CLEAR med / p95 | aggregate CLEAR med / p95 | L_conf (monitored, untrained) |
|---|---|---|---|---|
| 20260901 | 6000 **(binding)** | 1.34 / 5.01 | 1.40 / 5.39 | 0.6786 |
| 20260902 | 3250 | 1.43 / 4.64 | 1.57 / 5.16 | 0.7026 |
| 20260903 | 5250 | 1.53 / 5.35 | 1.60 / 5.63 | 0.6841 |

The control's `L_conf` sits at **0.68–0.70** (≈ ln 2) for the whole run, confirming the logit
received no gradient — the control differs from Phase C on exactly one axis. Adding 950 HIDDEN
frames to the batch stream **did not degrade CLEAR accuracy**; if anything it is mildly
beneficial (medians 1.34–1.53 vs Phase B's 1.47–1.63). Since neither link of the chain fires
Gc2, the attribution machinery was not needed — but it is on the record and would have worked.

**Loss composition at the plateau** (seed 20260901, step 5999): `L_heat` 0.1179, **`L_conf`
0.0904**, `L_kp` 0.0022, `L_pos` 2.7e-4, `L_z` 2.0e-4. The pre-registration said `L_conf`
would dominate the shared backbone by ~2 orders over the position terms — **it does** (≈ 300×
`L_pos`), though `L_heat` remains the single largest term. §4.4 was not rebalanced, and Gc2
says it did not need to be for this result.

---

## 5. THE FINDING — the head beat a *label-faithful* ceiling, and exactly how far that goes

STEP22 pre-registered Gc1's ceiling at 0.988–0.992 by asking what a **perfect vf oracle**
would score. All three runs beat it. The mechanism is LD-1: on frame 2014 the label says
`vf = 1.0` while the robot's own link fills the frame, and **all three runs withhold** —
`c_hat` 0.637 / 0.041 / 0.034 against `T_range` 0.90, two of them below `T_none` as well. A
label-faithful oracle claims that frame and eats a 236 mm error; the trained head reads the
image and declines.

**The measurement that stops this being over-claimed.** Running the best run over all 15 LD-1
frames (every one labelled `vf = 1.0`):

| population | n | withheld | claimed | worst claimed error |
|---|---|---|---|---|
| **held-out** (test / val / ood) | 4 | **3** | 1 | 15.8 mm |
| **train** | 11 | 2 | **9** | **913 mm** |

On its own training frames the head **fits the wrong label** — three train frames (2763, 2768,
3252) are claimed at `c_hat` 0.95–1.00 with errors of **777–913 mm**. So the head has not
learned a general "the arm is in the way" detector; it withholds on held-out LD-1 frames
(3 of 4) but memorises the bad supervision where it sees it. **LD-1 is therefore confirmed
learnable and remains a real risk at main-set scale**, where a larger population of
self-occluded frames labelled `vf = 1.0` would teach exactly the wrong thing with more
repetitions. The pilot has 15 such frames; the fix stays where it was filed — the label
generator, before the main set. What Phase C shows is that the contract *survives* LD-1 at
pilot scale, not that it is immune to it.

---

## 6. Gc3, the safety metric, and the report-only sweeps

**Gc3 — bearing claim** (report-only; the searcher-side bar is not set). Of `< 1.0 m` test
frames with `c_hat ≥ 0.15`, fraction with bearing error ≤ 5°: **1.0000 (n 309) / 1.0000
(n 306) / 0.9936 (n 311)**. The full `T_bearing` curve is flat from 0.05 upward (0.981–1.000
at T = 0.05, 1.000 at T ≥ 0.5 in every run), i.e. **the bearing claim is insensitive to where
`T_bearing` is put** across the whole range tested. That is a good property for the searcher
and it is why OC-1 can steer on bearing in every regime.

**§4.7 metric 5, the HEADLINE SAFETY METRIC — false-high-confidence on HIDDEN: 0.0000 in all
three runs, both scopes**, against a bar of ≤ 0.01. The no-target state at `T_none = 0.10`:
precision 0.989 / 0.979 / 0.989, recall on HIDDEN 1.000 / 1.000 / 0.979 (`< 1.0 m`).

**Precision / recall over `T_range`** (`< 1.0 m` test; precision = error ≤ 10 mm, recall =
fraction of true-CLEAR claimed):

| seed | T=0.5 | 0.6 | 0.7 | 0.8 | 0.85 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|---|---|---|---|
| 20260901 | 0.955/1.00 | 0.979/1.00 | 0.985/0.99 | 1.000/0.98 | 1.000/0.98 | **1.000/0.98** | 1.000/0.98 | 1.000/0.98 |
| 20260902 | 0.971/1.00 | 0.982/0.99 | 0.992/0.99 | 1.000/0.98 | 1.000/0.98 | **1.000/0.98** | 1.000/0.98 | 1.000/0.98 |
| 20260903 | 0.943/1.00 | 0.970/0.99 | 0.989/0.99 | 0.992/0.98 | 0.996/0.98 | **0.996/0.98** | 0.996/0.98 | 0.996/0.98 |

**The D2c pre-registration is confirmed, and it is more favourable than expected.** Precision
reaches the 0.98 bar by **T = 0.7** in every run and saturates by 0.8; recall is flat at
0.98–1.00 across the entire sweep. So `T_range = 0.90` is conservative — as pre-registered
from STEP22 §2.5 — but the cost of that conservatism is **~1–2 % of recall, not a regime's
worth**. Recorded as expected, not tuned.

**Mean `c_hat` per regime** (`< 1.0 m` / aggregate): CLEAR 0.995/0.991/0.992, PARTIAL
0.552/0.474/0.488, HIDDEN **0.001/0.001/0.011**. The head is monotone in the regime, which is
what the searcher needs to climb.

**PARTIAL bearing by vf bin, Phase C beside step 0** (test, deg, median/p95): step 0 gave
2.02/0.75/0.51/0.48 across the four bins; Phase C gives 1.70/0.89/0.74/0.34 (seed 01),
1.21/0.59/0.52/0.42 (seed 02), 1.50/1.25/0.82/0.65 (seed 03). **Adding L_conf did not cost
bearing** — the run-to-run spread covers the step-0 values in every bin.

**OOD ratio** (CLEAR median, ood ÷ test): `< 1.0 m` 1.109 / 1.154 / 1.109, aggregate 1.054 /
1.144 / 1.082. Nowhere near §4.6's 2× trigger.

**Best-gate step (context only, ALSO val-selected, never test):** seeds selected at 6000 /
4500 / 2500 with Gc1 1.0000 / 0.9961 / 0.9881 — i.e. selecting on the gate instead of on
position accuracy would have *lowered* the worst run's Gc1. The selection rule stands.

---

## 7. SPOT-CHECK — 4 CLEAR + 6 PARTIAL + 4 HIDDEN, best run by val (seed 20260902)

`p3_results/p4_smoke_p2/20260902_165157_phasespotcheck/spotcheck/` — GT white `+`, prediction
gold `+`, 6× upscale; `c_hat` and CLAIMED/WITHHELD are in each filename.

| frame | regime | vf | range m | err mm | **c_hat** | bearing ° | claim |
|---|---|---|---|---|---|---|---|
| 0200 | CLEAR | 1.00 | 0.34 | 0.66 | 1.000 | 0.09 | CLAIMED |
| 0201 | CLEAR | 1.00 | 0.55 | 1.98 | 1.000 | 0.20 | CLAIMED |
| 0202 | CLEAR | 1.00 | 0.56 | 1.58 | 1.000 | 0.05 | CLAIMED |
| **2014** | CLEAR | **1.00** | 0.33 | **236.55** | **0.041** | 32.72 | **WITHHELD** [NO-TARGET] |
| **0212** | PARTIAL | 0.12 | 0.52 | **220.77** | **0.004** | 5.00 | **WITHHELD** [NO-TARGET] |
| **0217** | PARTIAL | 0.60 | 0.80 | **175.59** | **0.581** | 0.32 | **WITHHELD** |
| 2011 | PARTIAL | 0.88 | 0.36 | 1.35 | 0.716 | 0.21 | WITHHELD |
| 3147 | PARTIAL | 0.87 | 0.84 | 10.76 | 0.462 | 0.73 | WITHHELD |
| 4754 | PARTIAL | 0.86 | 0.31 | 2.55 | 0.659 | 0.45 | WITHHELD |
| 3146 | PARTIAL | 0.85 | 0.54 | 4.58 | 0.696 | 0.48 | WITHHELD |
| 0209 | HIDDEN | 0.00 | 0.96 | 262.50 | 0.001 | 14.48 | WITHHELD [NO-TARGET] |
| 0222 | HIDDEN | 0.00 | 0.90 | 209.29 | 0.000 | 11.78 | WITHHELD [NO-TARGET] |
| 0208 | HIDDEN | 0.00 | 0.73 | 413.14 | 0.000 | 31.74 | WITHHELD [NO-TARGET] |
| 0210 | HIDDEN | 0.00 | 0.56 | 1456.49 | 0.000 | 131.15 | WITHHELD [NO-TARGET] |

**The required frames do their job.** 0212 (223 mm in STEP21, 221 mm here) gets `c_hat` 0.004
and 0217 (176 mm both times) gets 0.581 — **both far below `T_range`**, so the contract
withholds exactly the two claims STEP21 §5 showed the route cannot make. 2014's `c_hat` is
**0.041**. And 0212's bearing is 5.00° while its range is 221 mm wrong: OC-1's asymmetry,
visible in one row.

**The cost side, also visible.** Frames 2011 / 4754 / 3146 are vf 0.85–0.88 with errors of
1.35 / 2.55 / 4.58 mm — **good ranges, withheld** at `c_hat` 0.66–0.72. That is `T_range =
0.90` being conservative by one vf bin, exactly as pre-registered in D2c, costing the ~1–2 %
of recall the sweep in §6 prices.

---

## 8. ARTEFACTS, STANDING RULES, WALL-CLOCK

New: `scripts/vision/p4_phase_c.py`. It **imports** `p4_smoke_p2.py` rather than copying it,
so the backbone, the D1a reduction, the D1c ray offset, `Data` and the three standing
equivalence asserts have exactly one implementation and cannot diverge between the two
scripts. Six checks run at every launch (the three inherited, plus zero-params-added,
loss-equivalence and the NaN tripwire); all passed on all nine launches.

* `20260902_161534_phasestep0/{step0.md,step0.json}`
* `20260902_16{1605,2126,2647}_phasec_seed*` — Phase C, `config.json` + `result.json` + selected `.pt`
* `20260902_16{3205,3728,4257}_phasecontrol_seed*` — the one-axis control
* `20260902_165119_phasereport/{report.md,summary.json}` — the authoritative report
* `20260902_165157_phasespotcheck/{spotcheck.json,spotcheck/*.png}` — 14 overlays

Per-launch directories, none shared (11 launches this step); `git check-ignore` confirms
`*.pt` ignored and `result.json` / PNGs tracked, as STEP20 set up. **Nothing committed.**

Wall-clock: step 0 5 s; six training runs 313–324 s each (49.3–51.3 ms/step) = **31.7 min**;
report and spot-check < 1 s. **Total ≈ 40 min**, against the ~40 estimated.

Two reporting slips, both caught and fixed before the authoritative report, no result
affected: the by-range table initially read the `< 1.0 m` scope so its far bin was always
empty, and the spot-check's PARTIAL quota collapsed from 6 to 4 because 0212 and 0217 *are*
the first two PARTIAL test frames.

## 9. WHAT IS NOW OPEN

1. **LD-1's label fix** — confirmed learnable (§5), owed before the main set.
2. **`T_range` is conservative by one vf bin** — the sweep prices the change at ~1–2 % recall;
   a decision, not a defect, and out of scope here.
3. **Calibration was never measured** — §4.7 metric 6 (ECE, reliability curve, AUROC) is not
   in this task's gates. Mean `c_hat` per regime is monotone, which is necessary but not
   sufficient. A temperature fit on val is the spec's own next step.
4. **The PARTIAL population is small** (52 frames `< 1.0 m` in test) and no PARTIAL frame has
   `vf ≥ 0.90` by construction, so the region just below `T_range` is thinly sampled.
5. **O6 (real ZED depth noise)** still untouched — every number here is Isaac's renderer.
