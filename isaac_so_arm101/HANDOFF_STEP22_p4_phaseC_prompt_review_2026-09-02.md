# STEP 22 — review of the "P4 Phase C" prompt (output contract, confidence head, Gc1/Gc2), before launch

**Read this line first:** the prompt is **sound and launchable after the pins in §3**, and two of
them change numbers already written in the task text. (1) With the `< 1.0 m` amendment, **Gc2's
reference band `[1.55, 1.84] / [5.47, 6.24]` is the aggregate one and no longer applies** — on the
`< 1.0 m` CLEAR test population Phase B head (b) reads **median `[1.47, 1.63]`, p95 `[5.11, 5.71]`**
(§2.2). (2) A 3-run min-max band is a 50 % false trigger per number under the null, so Gc2 as
written will fire INVESTIGATE spuriously with near certainty (§3, pin 1). Two free measurements
on the existing Phase B checkpoints also put a floor under Gc1 before anything trains: **the
ceiling under a perfect confidence oracle is 0.988–0.992** (2–3 CLEAR frames per run above 10 mm
out of 258), and one of those frames is a **label defect** — the target sits behind the robot's
own link at 8.6 cm with `visible_fraction = 1.0` (§2.4). Nothing trained, nothing committed;
all measurements were CPU inference on the three Phase B head (b) checkpoints.

---

## 1. VERIFIED AGAINST THE RECORD (sources read, not memory)

| decision / claim | check | result |
|---|---|---|
| D2a: `L_conf = BCE(confidence, visible_fraction*)`, weight 1.0, always active | STAGE0 §4.4 term 5 | **exact** — §4.4 states the weight (1.0); use it and say so |
| D2b: GAP → 2-layer MLP → sigmoid, shares the backbone | STAGE0 §4.3 `head_sc GlobalAvgPool(128) → MLP(128→128→2) → [z_learned_raw, confidence_logit]` | the spec's head **already emits the logit**; `p4_smoke_p2.py::HeadGeom` computes it and discards it (`_conf_logit`). Spec-faithful D2b = **zero new parameters**, 406,861 unchanged |
| D2c: `T_range = 0.90`, `T_none = 0.10` | contract §5.2: regime is a pure function of vf with `τ_hi = 0.90`, `τ_lo = 0.10` | `c_hat ≥ 0.90` is literally "predicted CLEAR": PARTIAL's vf is ≤ 0.90 by definition (max 0.900 train, 0.877 test); CLEAR's vf is 1.000 on 99 % of frames (278/281 test) |
| D2d: train population 3,590 | npz: 2,155 CLEAR + 485 PARTIAL + 950 HIDDEN | exact |
| §4.4 confidence target column | table says CLEAR → 1.0, HIDDEN → 0.0; the formula says `vf*` | they differ on the 27 train CLEAR frames with vf ∈ (0.90, 1.0) and the 3 train HIDDEN values 0.07/0.09 — immaterial; **use raw vf (D2a as written) and state it** |
| one-axis chain | Phase B → control (+HIDDEN in batches) → Phase C (+`L_conf`) | clean; each link differs on exactly one axis |
| "batches shuffled across episodes" | `train()` samples uniformly over frames | already the case |
| wall-clock ~40 min | 6 × 5.0–5.5 min + step 0 (seconds) | agrees |

## 2. FREE MEASUREMENTS — Phase B head (b), three selected checkpoints, test split, CPU

### 2.1 Pilot range histogram (GT range from `point_cam_star`; report once, as the amendment asks)

| split | n | [0.25,0.5) | [0.5,0.75) | [0.75,1.0) | [1.0,2.3) | `< 1.0 m` | CLEAR: [0.25,0.5) / [0.5,0.75) / [0.75,1.0) / [1.0,2.3) |
|---|---|---|---|---|---|---|---|
| train | 3590 | 1367 | 1150 | 729 | 333 | 0.904 | 912 / 685 / 426 / 132 |
| val | 440 | 153 | 135 | 107 | 44 | 0.898 | 90 / 79 / 55 / 16 |
| test | 460 | 190 | 127 | 86 | 57 | 0.876 | 134 / 80 / 44 / 23 |
| ood | 510 | 209 | 147 | 101 | 53 | 0.896 | 149 / 94 / 62 / 23 |

Range min / median / max 0.288 / 0.539 / 2.58 m. **The `< 1.0 m` test population is 258 CLEAR +
52 PARTIAL + 93 HIDDEN = 403 frames.** Gc1's denominator is ≈ 258, so one frame is 0.39 % and
the 0.98 bar allows **five** false claims.

### 2.2 CLEAR test 3-D error by range, per run — and the corrected Gc2 reference

| seed | [0.25,0.5) n=134 | [0.5,0.75) n=80 | [0.75,1.0) n=44 | [1.0,2.3) n=23 | **`< 1.0 m` n=258** | aggregate n=281 |
|---|---|---|---|---|---|---|
| 20260901 | 1.18 / 2.47 | 1.67 / 3.62 | 3.10 / 6.78 | 3.95 / 7.46 | **1.47 / 5.11** | 1.59 / 5.47 |
| 20260902 | 1.14 / 2.31 | 2.06 / 4.33 | 4.15 / 7.01 | 3.47 / 6.40 | **1.54 / 5.26** | 1.61 / 5.68 |
| 20260903 | 1.15 / 2.71 | 2.52 / 5.20 | 3.70 / 8.29 | 4.12 / 7.90 | **1.63 / 5.71** | 1.84 / 6.25 |

med / p95 mm. **Gc2 reference on `< 1.0 m`: median `[1.47, 1.63]`, p95 `[5.11, 5.71]`.** Error
grows with range as pixel size predicts (1.15 → 4 mm median across the bins).

### 2.3 Gc1's ceiling — what a PERFECT confidence oracle (`c_hat = vf`) would score

| seed | CLEAR > 10 mm (of 281) | > 20 mm | CLEAR `< 1.0 m` > 10 mm (of 258) | **Gc1 ceiling `< 1.0 m`** | outliers (frame, range m, mm, vf) |
|---|---|---|---|---|---|
| 20260901 | 3 | 1 | 2 | **0.992** | (221, 1.02, 11.0, 1.0) (2014, 0.33, **214.7**, 1.0) (3714, 0.87, 11.4, 1.0) |
| 20260902 | 3 | 2 | 3 | **0.988** | (2014, 0.33, **203.1**, 1.0) (2277, 0.52, 11.1, 0.98) (3149, 0.49, **158.6**, 0.92) |
| 20260903 | 3 | 1 | 3 | **0.988** | (1980, 0.80, 10.1, 1.0) (2014, 0.33, **232.2**, 1.0) (4349, 0.79, 13.4, 1.0) |

Pooled 9/843 = 1.07 % of CLEAR test frames exceed 10 mm. So **the bar 0.98 is passable, with a
margin of 2–3 frames**, and the margin is spent by the *position* head's tail, not by anything
the confidence head controls. Under the spec's own 20 mm budget the ceiling would be 0.996.

PARTIAL test frames with 3-D error ≤ 10 mm, by vf bin (the frames a lower `T_range` would
admit): [0,.25) 0/11 · [.25,.5) 1–3/16 · [.5,.75) 12–14/23 · [.75,.90) 8–9/9. HIDDEN test:
0/120 (minimum error 84 mm). Oracle precision at `T_range` = 0.5 / 0.7 / 0.9 / 0.99: 0.95 /
0.98 / 0.989 / 0.99 with true-CLEAR recall 1.00 down to 0.5 — the curve is flat above ~0.7
**because the route error is bimodal in vf**, see §2.5.

### 2.4 Frame 2014 — the label's blind spot to self-occlusion (a P3 finding, not a Phase C one)

Frame 2014 (test, episode 201, CLEAR, vf **1.000**, range 0.33 m) is > 200 mm off on all three
runs. The depth at the GT centre pixel is **0.086 m** against a target near-surface of 0.287 m;
the RGB shows the robot's own link filling the frame with a sliver of red rim at its edge. The
keypoint lands on that rim (10 px off), the 1 px disk reads the link's depth, and the route
returns z = 0.125. **The visibility label counts scene occluders only; the robot's own links are
not in its mask.** Rate, scanning every CLEAR/PARTIAL frame for a depth > 20 mm nearer than the
target's own near surface at the GT pixel:

| split | CLEAR "front" (of n) | with depth < 0.15 m | PARTIAL "front" (of n) |
|---|---|---|---|
| train | 11 / 2155 (0.51 %) | 8 | 246 / 485 |
| val | 2 / 240 | 2 | 31 / 69 |
| test | **1 / 281** (2014) | 1 | 32 / 59 |
| ood | 1 / 328 | 1 | 39 / 67 |

All 15 CLEAR cases carry vf = 1.0; the occluder depth is 0.036–0.283 m (median 0.087). A
vf-trained confidence head is therefore **taught to claim on these frames**, and 2014 is a
false claim by construction in the test set — inside Gc1's five-frame budget, so Phase C can
proceed, but it is the floor under any future Gc1 until the label generator counts the arm's
links. Not fixable in this task (label/main-set work); file it.

### 2.5 Is vf a usable proxy for "the route is right"? Yes, with a cliff at 0.5–0.75, not 0.9

Every PARTIAL frame, all splits (680): is the GT centre pixel ON the target
(|depth − near-surface| < 20 mm)? By vf bin: **[0,.25) 0/123 · [.25,.5) 2/189 · [.5,.75)
189/226 · [.75,.90) 141/142.** So the D2a target, which I expected to be the weak point
("visibility is not accuracy"), is in fact aligned with the gate on this data: below vf 0.5 the
route is essentially never right, above 0.75 essentially always. `T_range = 0.90` is
conservative by one full bin; the pre-registered sweep is where that shows, and the task
already forbids tuning on it — pre-register the expectation so it is not read as a discovery.

## 3. THE PINS (ranked)

1. **Gc2's band, twice.** (a) Replace the aggregate band with the `< 1.0 m` one from §2.2. (b) The
   band itself is the wrong test: a fourth i.i.d. draw falls outside a 3-sample min-max with
   probability 2/(n+1) = **0.5**; three Phase C runs × (median, p95) all landing inside is ≲ 12 %
   on medians alone. INVESTIGATE would fire under the null almost every time. Pin the trigger as
   **non-overlapping ranges in the worse direction** — all three Phase C `< 1.0 m` test medians
   above all three Phase B medians (same for p95) — the rule STEP19 §4 used for the head decision.
   Anything else is "within noise, reported". The control run (task item 4) then does the
   attribution as designed.
2. **Gc1 attribution.** Decompose the false claims by origin at the selected step: CLEAR frames
   (position tail, §2.3 — the confidence head cannot act on them) vs PARTIAL/HIDDEN leaks (its
   job). Pre-register the ceiling 0.988–0.992 and frame 2014 as a certain false claim. Report
   the count at 20 mm beside 10 mm (the spec's budget is 20).
3. **The NaN trap will kill the run at the first batch that draws one of 98 train HIDDEN frames
   with NaN `uv_star`** (`labels.py` returns NaN for HIDDEN *deliberately*; 98/3590 × 32 ≈ 0.9
   per batch). `loss_geom` masks by multiplication: `NaN × 0 = NaN` in `L_kp`, `gauss_target`
   and `L_heat`. Mask the position/keypoint/heat terms **by row indexing (`wgt > 0`)**, not by
   weight. Same for the control run. Do not `nan_to_num` the labels — that is the mask the
   contract forbids softening.
4. **D2b = the spec's existing `head_sc` logit**, zero new params, architecture byte-identical to
   Phase B; state it. A separate MLP is +16,641 params and a second axis. If the shared MLP's
   coupling to `z_learned` is a worry, that is a §4.3 change and out of scope.
5. **"Best-gate step, for context" must be selected on VAL** (240 / 69 / 131), never test, and
   labelled as val-selected.
6. **Spot-check: 0212 (vf 0.12) and 0217 (vf 0.60) are far from the 0.90 threshold** — a
   calibrated head passes them trivially, so they test little. Keep them as asked and add
   **frame 2014** (the frame the contract cannot save; its c_hat is the number to print) and the
   **two highest-vf test PARTIAL frames** (vf 0.85–0.88, the boundary). 4 + 4 + 4 becomes
   4 + 6 + 4, or trade the two lowest-information PARTIAL picks.
7. **Step 0 HIDDEN: split in-frustum (test 62) from out-of-frustum (58).** Out-of-frustum
   bearing error is bounded below by the angle to the frustum edge and says nothing about the
   keypoint; 10 test HIDDEN frames have NaN `uv_star` — bearing needs `point_cam_star` only,
   finite for all. Bearing error = angle between the back-projected keypoint ray and the GT
   centre direction; the amendment's range bins apply (test PARTIAL `< 1.0 m` is 52/59).
8. **Pre-register `L_conf`'s share.** BCE starts near 0.69 against position terms of 1e-3 at the
   plateau; `L_conf` will be the largest term on the shared backbone by ~two orders, same
   caveat as `L_heat` (D1 block). Gc2 is the right monitor for it; the control run is the
   right attribution.

## 4. WHAT I WOULD NOT CHANGE

* The contract OC-1 and the D2a target. §2.5 shows visibility and route-correctness coincide on
  this data; the two known places they diverge — self-occlusion (§2.4) and real ZED noise
  (O6) — are recorded, not reasons to redesign. A route-specific "centre pixel on target"
  target is computable from the labels for free and would aim at Gc1 directly, but it is
  route-dependent and not the contract; note it as the alternative and leave it.
* The asymmetric gate. Five false claims in 258 is the right shape for "a false range hands the
  next stage 200 mm".
* The 0.98 bar itself — the data says it is reachable but not comfortable, which is what a gate
  should be.

## 5. ARTEFACTS, WALL-CLOCK

Nothing written under `p3_results/`. Overlays of 2014 / 3149 / 2277 are in the session
scratchpad only. Measurement time ≈ 2 min CPU. **Nothing committed.**
