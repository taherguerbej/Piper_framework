# STEP 20 — P4 smoke part 2: head (b) FAILS Phase A-redo under D1, and the binder was never the bilinear tap

**Read this line first:** Phase A-redo under D1 **FAILS at 3.110 mm** (best-in-budget; final
3.191 mm) against the 2 mm bar, so **Phase B was NOT run**, per the task's stop rule. The
GT-(u,v) control shows why, and it **retracts STEP17 §2's attribution**: with perfect
keypoints, `core_percentile` under §4.3's frozen `+ r_offset on z` still floors at
**2.209 mm** — above the bar — while the same reduction with the offset applied **along the
ray** floors at **0.524 mm**. §4.3's *formula* adds the radius to z; §4.3's *prose* (spec
line 368) defines `r_offset` as "the known target radius **along the ray**". STEP17
implemented the formula. On these frames (bearing median 26.9°) the two differ by
`r(1/cosθ − 1)` = **3.0 mm median, 10.6 mm p95** — most of STEP17's "3.8×". The range
offset was frozen by the task, so it was **not changed**; the decision is yours.

---

## 1. DEVIATION D1 — echoed verbatim from the task

```
DEVIATION D1, recorded here and to be echoed in the handoff verbatim:
  D1a — §4.3's depth route is changed from a single bilinear tap to the adopted
  core_percentile reduction, reconciling §4.3 with the P2/P3 depth-reduction
  contract; motivated by STEP17 §2 (route floor 4.097 mm with PERFECT GT keypoints
  vs 1.087 mm core_percentile on the same 64 frames).
  D1b — the keypoint logit map is mapped through the ACTUAL scale (H/h, W/w),
  never a hardcoded x4 (STEP17 §3A; the /16-vs-/14 lesson from STEP7).
  The head's architecture — spatial softmax, keypoint expectation, range offset —
  is UNCHANGED.
  NOT changed: §4.4's term weights. Pre-registered: at the plateau L_heat is
  ~97.5% of head (b)'s loss, so a weak head-(b) Phase B may reflect term scaling,
  not the design — report, do not fix here.
```

**How D1a was implemented** (the head has no mask at inference, so `reduce_depth(depth,
mask, uv)` cannot be called as-is): the 10th percentile over the disk of radius
`MIN_CORE_RADIUS_PX` = 1.0 px around the predicted sub-pixel (u, v), over valid depth
pixels — which is exactly `reduce_depth(mask=valid, core_radius_frac=0.0,
min_core_radius_px=1.0)`. **Asserted equal to that call to 1e-12 on 200 real-frame draws**
(float64; 18 empty-disk draws agreed on the fallback), alongside the standing backprojection
assert. The lookup is piecewise-constant in (u, v), so L_pos no longer reaches the keypoint
through z as the bilinear tap did — a gradient-path difference, recorded, not an
architecture change. Empty disk → §4.3's own `z_learned` route; it fired on **0 of 64**
frames and 0 % of the trained head's outputs (`route_depth_fraction` = 1.0).

---

## 2. THE GT-(u,v) CONTROL — reduction × offset convention, 64 Phase A frames

Perfect ground-truth (u, v) fed to each route, 3-D error against `point_cam_star`.
`p3_results/p4_smoke_p2/20260902_110419_phasecontrol/control.json`.

| route (GT keypoints) | offset **on z** (§4.3 formula, as frozen) | offset **along the ray** (§4.3 prose, `recover_point_cam`) |
|---|---|---|
| bilinear tap (STEP17) | **4.097** / 12.764 | 1.126 / 4.136 |
| `core_percentile`, 1 px disk (D1a) | **2.209** / 9.747 | **0.524** / 1.690 |
| `core_percentile`, detector mask | 2.209 / 8.976 | 0.624 / 1.705 |
| `baseline_estimate` (detector uv + mask + ray) | — | 1.087 / 2.004 |

median / p95, mm. Bearing on these frames: p05 / med / p95 = 2.5° / **26.9°** / 45.4°.
Analytic `r(1 − cosθ)/cosθ` on the same frames: med 3.022, p95 10.571 mm.

**Readings, in order of size:**

1. **The offset convention is the dominant term.** Fixing it alone takes the STEP17 route
   from 4.097 to 1.126 mm (3.6×). Fixing the reduction alone takes it to 2.209 mm (1.9×).
   Both together: 0.524 mm.
2. **STEP17 §2's "§4.3 loses to the depth-reduction contract, 3.8×" is RETRACTED as an
   attribution.** The 4.097 reproduces exactly (bilinear | z), and the 1.087 reproduces
   exactly too — but it is `baseline_estimate`, which differs from the head's route on
   **three** axes at once (detector centroid, mask, *and* ray offset). It was never a
   like-for-like control for the reduction. The direction of D1a is still right (the
   reduction is worth 2.1× on top of the offset fix); its motivation was mis-sized.
3. **The 2 mm bar is unreachable under the frozen z-offset even with perfect keypoints**
   (2.209 mm), so the Phase A-redo failure below was decided before training started.
4. Scale to keep in mind: at the median range 0.52 m and fx = 85.5, **1 px = 6.1 mm**
   lateral. The 2 mm bar needs ≲ 0.3 px keypoint accuracy *and* a sub-mm range route.

**Why the formula is wrong off-axis:** the depth at the centroid pixel is the near-surface
Z along the *centroid ray*, `z_s = (s − r) cosθ` for a sphere at ray-distance `s`; the
centre is `z_c = z_s + r cosθ`, not `z_s + r`. Backprojecting (u, v) with `z_s + r` lands
`r/cosθ − r` past the centre along the ray. §4.3 line 368 also requires "a Stage-0 unit
test asserts that the geometric route on a synthetic sphere recovers the centre to < 1 mm"
— the z-formula cannot pass that test at any bearing above ~16°.

---

## 3. PHASE A-REDO — head (b), D1, frozen z-offset: FAIL

Identical protocol to STEP17 Phase A: 64 CLEAR train frames, 2000 steps, LR 3e-4, batch
32, seed 20260901, best-in-budget scoring, both numbers reported.
`p3_results/p4_smoke_p2/20260902_110438_phasea/`.

| | value |
|---|---|
| best-in-budget train 3-D median | **3.110 mm** |
| final step (1999) | 3.191 mm (p95 11.30) |
| verdict | **FAIL** (bar 2 mm) |
| keypoint error at the end | \|du\| 0.167, \|dv\| 0.129 px median; mean du +0.13, dv −0.16 px |
| params / ms per step (train-only) | 406,861 / 50.7 |
| wall | 103 s |

Curve (train median on the 64, every 200 steps; term shares from the logged parts):

| step | loss | train med mm | L_pos | L_kp | L_heat | heat share of loss |
|---|---|---|---|---|---|---|
| 0 | 0.3187 | 320.8 | 9.8e-3 | 2.4e-1 | 0.674 | 21 % |
| 400 | 0.0762 | 14.48 | 1.3e-4 | 1.3e-2 | 0.632 | 83 % |
| 800 | 0.0643 | 5.37 | 1.5e-4 | 7.7e-3 | 0.564 | 88 % |
| 1200 | 0.0527 | 4.16 | 4.1e-5 | 4.7e-3 | 0.479 | 91 % |
| 1600 | 0.0427 | 5.00 | 4.0e-5 | 3.1e-3 | 0.395 | 93 % |
| 1999 | 0.0348 | 3.19 | 1.1e-5 | 1.4e-3 | 0.334 | **96 %** |

Still descending at the budget's end, but the GT floor (2.209 mm) sits above the bar, and
STEP17's LR retry already showed that converging further does not move a route floor.
The pre-registered L_heat dominance is reproduced (96 % at step 1999).

**Post-hoc decomposition, same checkpoint, no retraining** (the offset convention is
applied at eval, downstream of every learned parameter, so this is a control):

| trained head (b), evaluated with | median | p95 |
|---|---|---|
| offset on z (as trained, as frozen) | 3.191 | 11.30 |
| **offset along the ray** | **1.678** | 5.41 |

So the trained head would sit **under the bar** with the ray offset, ~1.1 mm above its
GT-keypoint floor of 0.524 — that residual is the 0.17 px keypoint error (≈ 1 mm at 6.1
mm/px). This is stated as a measurement on the frozen checkpoint, **not** as a Phase A
pass: no head was trained under the ray offset, because the task froze the range offset.

---

## 4. WHAT WAS NOT RUN, AND WHY

Phase B (both heads × 3 runs), the baseline table, the OOD ratios and the spot-check were
**not run** — the task says a Phase A-redo failure STOPS the run. Everything is built and
waiting in `scripts/vision/p4_smoke_p2.py`: `--phase b --head {a,b} --seed N` (own launch
dir per run, `config.json` written before step 0, val-selected checkpoints every 250 steps,
`budget_binding` flagged), `--phase report --runs DIR...` (head × split × run table,
across-run spread, the non-overlapping-range check, baselines (i)/(ii) computed and (iii)
per split from the manifest's per-frame `err_mm`), `--phase spotcheck --runs DIR...`
(4 CLEAR + 4 PARTIAL test frames, best run per head by val median, GT overlay).

**The decision in front of you** — the range-offset convention in §4.3:

* **(z)** keep the formula as frozen. Then head (b) cannot pass the 2 mm Phase A bar on
  these frames with *any* reduction, and a Phase B head-to-head measures a head with a
  3 mm geometric floor against one without.
* **(ray)** read §4.3 by its prose (line 368: "along the ray"; the < 1 mm synthetic-sphere
  test it requires) and `recover_point_cam`, and record it as **D1c**. `--offset ray` is
  already a flag; Phase A-redo would re-run in ~2 min. My prediction from §3: it passes.

I did not make this call because the task text says "range offset — UNCHANGED", and
because it is the same shape as STEP17's route question: a frozen-spec reading, yours.

---

## 5. STANDING RULES — applied, and one more retraction

| rule | state |
|---|---|
| own artefact directory per launch | yes — `p3_results/p4_smoke_p2/<launch_id>/`, refuses to reuse a dir; `config.json` (args, git HEAD, torch, cudnn flags, D1 text) written before any work |
| backprojection equivalence assert | on, float64 both sides, atol 1e-12, 200 draws — passed |
| **new:** D1a route equivalence assert | torch `core_percentile_t` == `depth_reduce.reduce_depth` on real frames, 200 draws, 1e-12 — passed |
| `__main__` guard | present (line 654); AST check: module body is imports, constants, classes, defs, one `if` — importing runs nothing |
| npz materialised once | yes (`Data.__init__`) |
| gitignore `p3_results/p4_smoke*/**/*.pt` | added; `git check-ignore -v` confirms nested `.pt` ignored, JSONs tracked |

**Retraction of STEP18 §1's "the JSONs, spot-check PNGs and every script are now tracked":
the PNGs were never tracked.** The repo-root `/mnt/data/.gitignore:59` has `*.png`, which
the narrowed `p4_*` rule never touched — `git ls-files` shows **0** PNGs under
`p3_results/`. Found by the standing rule's "verify BOTH ways" step. Fixed with
`!p3_results/**/*.png` in `isaac_so_arm101/.gitignore` (verified: overlay PNG un-ignored,
nested `.pt` still ignored). Side effect to know about: **147 previously-hidden overlay
PNGs (2.0 MB total) across nine older `p3_results/*/overlays/` directories now show as
untracked** — committing or narrowing them is your call. Tenth instance of the STEP18 §4
pattern.

---

## 6. ARTEFACTS AND WALL-CLOCK

* `scripts/vision/p4_smoke_p2.py` — new; `p4_smoke.py` untouched as the STEP17 record
* `p3_results/p4_smoke_p2/20260902_110419_phasecontrol/{config,control}.json`
* `p3_results/p4_smoke_p2/20260902_110438_phasea/{config,result}.json`, `phaseA_headb.pt`
* `.gitignore` — two rules (nested `.pt`, PNG negation)
* wall-clock: control 0.1 s (+ ~10 s data load and asserts); Phase A-redo 103 s at 50.7
  ms/step; Phase B, had it run, ~5.5 min per run × 6.
* **Nothing committed.**
