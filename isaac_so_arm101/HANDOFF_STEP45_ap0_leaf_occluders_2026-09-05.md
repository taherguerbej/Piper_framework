# STEP 45 — AP-0: pose-dependent occlusion in simulation, and the instruments that measure it before any policy exists. Leaves are learnable on every pre-registered gate; the frozen student's `c_hat` is NOT calibrated under them — STOP, the fix is the student.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the student
`phaseC_seed20260902_selected.pt`, everything on `freeze/sim-v1`. Nothing committed (nine new/modified files, §7).
Read STEP30 §3 first (the finding this step answers) and STEP43 §2 (the batched generator, which ran for the
first time today).

---

## 0. The verdict in one table

| question (task item) | answer | where |
|---|---|---|
| 1. one leaf occluder, two callers | `perception/occluders.py` (model + analytic evaluator) → `p3_isaac_batched.py --occluder leaf` and `v5s_student_adapter.add_render_scene(occluder="leaf")`; `--occluder sphere` kept; 15 tests, suite 201 pass / 3 xfail | §1 |
| 2. visibility map, 200 configs × 20 000 in-frustum poses per K | every leaf gate PASSES (path 100 %, learnable 97–98 %, K = 6 HOME PARTIAL 32.5 %); the sphere control does NOT read ~0 % — 91.6 % at the pre-registered bar, because 0.02 of vf sits inside one pixel's quantisation at these footprints. The discriminating numbers: leaf \|dvf\| is 2.7–4× the control's near-axis, and 32–34 % of leaf PARTIAL viewpoints exceed the control's p95 | §2 |
| 3. the student under leaves (300 frames per K, 300 sphere) | bearing gate PASSES (PARTIAL median 1.10–1.25° < 2°); **calibration gate FAILS at every K** — `c_hat` goes UNDER-confident, monotone in K: on true-CLEAR frames mean `c_hat` 0.963 / 0.889 / 0.774 (gap −0.03 / −0.10 / −0.21), recall of range claims 0.88 / 0.59 / 0.28 vs 0.98 on the sphere set; precision stays ≥ 0.975, HIDDEN stays at 0 | §3 |
| 4. spot-check | 12 overlays per set, `p3_results/ap0/student/spotcheck/{K3,K6,K10,sphere}/`, vf/c_hat/claim in the file names | §4 |
| STOP rule | **applied.** `c_hat` under leaves is not the switch AP-3 could train on; the fix is leaves in the student's training set (a generator flag that now exists), not the policy | §5 |

---

## 1. The leaf occluder model (item 1)

`src/isaac_so_arm101/perception/occluders.py` — pure numpy, tested without Isaac.

| element | value |
|---|---|
| discs | K thin two-sided discs, K ∈ {3, 6, 10} (`LEAF_K_LEVELS`) |
| radius | U(0.03, 0.06) m |
| centre | distance U(0.05, 0.15) m from the TARGET centre, direction uniform on S² — uniform in **distance**, not in volume (stated) |
| normal | uniform on S² |
| colour | green matte (0.10, 0.55, 0.20) = the sphere occluder's, so the P3 census's `_green_mask` counts leaves unchanged |
| physics | none: kinematic, no collider |
| nesting | every draw is `LEAF_K_MAX = 10` discs; K = the first K. **K3 ⊂ K6 ⊂ K10 on one seed**, so every cross-K comparison in this handoff is paired |
| render | cylinder of height 2 mm (`LEAF_THICKNESS_M`, a fifth of the 10 mm depth tolerance) |

**One occlusion test.** `occluders.leaf_visible_fraction(target, discs, K, HW)` = `synthetic.visible_fraction_from_depth(target, analytic_depth(discs), K)` — the label's own rule (LD-1 fix, STEP24) with the leaves' analytic depth as the buffer. Nothing re-implements the rule; a disc only contributes a depth. The pilot's sphere is carried as `RayPlantedSphere` / `plan_ray_sphere_partial` (the `_occluder_for` draw returned as a RELATIVE placement so it can be re-planted in any camera frame).

**Isaac side** `perception/occluders_isaac.py`: `install_leaf_assets(scene_cfg)` adds 10 plain prims per env (`AssetBaseCfg` + `CylinderCfg`, the way the ground and the dome light are added); `LeafPrims.place(n, discs_world)` writes each leaf's WORLD transform. Two things learned the hard way today:
- **IsaacLab refuses to rescale a RIGID body while the sim runs** (`randomize_rigid_body_scale` raises), so the drawn radius could not be a `RigidObject` scale → leaves are not rigid bodies.
- **A USD xform edit after the sim starts is not rendered under Fabric.** The first leaf smoke rendered **0 green pixels**, 100 % CLEAR, while the analytic mix said 27/9/4. `LeafPrims` now writes the matrix into the Fabric hierarchy exactly as `isaacsim.core.prims.XFormPrim.set_world_poses(usd=False)` does (translate, rotate, scale-on-the-left, `usdrt`), with a USD fallback for `use_fabric=False`. Second smoke: 27/9/4 rendered, regime agreement 1.000.

**Two callers.**
- `scripts/vision/p3_isaac_batched.py --occluder {sphere,leaf,none} --leaf-k K` (default `sphere` = STEP43 behaviour, unchanged). Leaf mode: every target `p_cam_in` (in frustum), discs sampled in the OPTICAL frame around it by `sample_leaf_discs` and lifted through the planned camera pose, own rng stream `SeedSequence([seed, 4242, env, episode, step, try])` so posture/target streams are identical across K; the regime FALLS OUT of the depth buffer (no planning to a band). New manifest columns `occluder_kind`, `leaf_k`, `vf_analytic_leaf`; a `LEAF RENDER CHECK` line (rendered vs analytic vf on the same discs at the render pose).
- `scripts/rsl_rl/v5s_student_adapter.py`: `add_render_scene(cfg, env_spacing, occluder=None, leaf_k=6)`. `None` (the default and every existing caller) is the frozen sim-v1 path byte for byte. `"leaf"`: `RenderEnv._reset_idx` places the first `leaf_k` discs around the episode's command target, fixed in the world for the episode (`ap0_discs_w` kept for diagnostics). `"sphere"`: the pilot's sphere planned on the RESET camera's ray (FK from the joint state the reset wrote — `body_pos_w` is stale before the first step) and frozen in the world, radius 0.045 = the generator's `OCC_RADIUS` (a spawned sphere cannot be rescaled either). Smoke `scripts/rsl_rl/v5s_leaf_scene_smoke.py`: 4 envs, one render each, depth-buffer vf vs analytic vf on the placed occluders — leaf \|Δ\| 0.008 / 0.000 / 0.000 / 0.000, sphere 0.016 / 0.035 / 0.014 / 0.015; green 300–1800 px per frame. The hook's physics-neutrality is by construction (no collider, no rigid body) and is NOT bit-identity-checked against the frozen path — do that before any AP-3 rollout is compared with sim-v1 numbers.

**Live demo (added after the hand-back, same day).** `v5s_phase1b.py` takes `--occluder {none,leaf,sphere} --leaf-k K` (default `none` = the frozen scene) and `run_demo.sh` passes them through: `DISPLAY=:0 /mnt/data/run_demo.sh 0 --occluder leaf --leaf-k 6`. Two single episodes, seed 4343, default box x 0.35–0.45, nested draw so K = 1 is the first leaf of the K = 6 configuration:

| | K = 1 | K = 6 | sim-v1 STEP43 §1.4 (6 episodes) |
|---|---|---|---|
| latch step | 9 | **133** | 9–46 |
| latch error | 1.8 mm | **5.4 mm** | 0.4–1.5 mm |
| error at freeze / end | 2.2 / 3.5 mm | 5.8 / 6.2 mm | 2.2 / ~2.5 mm |
| would-be aborts | 0 | 0 | 0 |

The pipeline survives leaves end to end (latch, reach, freeze, no aborts); what six leaves cost is the §3 finding seen live — ~4 s to accumulate 10 consecutive `c_hat ≥ 0.90` frames on a target the student under-claims, and a 4 mm worse latched point from the drifted keypoint/depth route. Two episodes are a data point, not a result.

---

## 2. The visibility-map instrument (item 2)

`scripts/vision/ap0_visibility_map.py` → `p3_results/ap0/vismap/{tables.md, summary.json, per_config.csv, viewpoints.npz}`. 200 (target, leaf-config) draws, targets uniform in v5-R's trained box (root frame), 1.5 M uniform draws in the left 0.9 envelope (248 171 with the lens below the base plate dropped), camera = root ⊕ (0, 0.15, 0) ⊕ FK(q) ⊕ nominal `T_link6_optical`, poses kept where `labels.in_frustum` holds (z > 0.10 m, centre inside 224×126); 20 000 per config (pool always had ≥ 22 610). **No robot body**: self-occlusion is not in the instrument (it is in §3's renders). Wall-clock **4 636 s** on the RTX 5070.

**The evaluator is the label.** A batched torch reproduction of `visible_fraction_from_depth` on a window that provably contains the silhouette (projected bbox of the bounding cube), same pixel-centre rays, same `_footprint_px` box and pad, same 10 mm tolerance: **800/800 (config, pose, K) triples bit-equal to the literal numpy function in float64** (n_visible AND n_footprint); the float32 production path disagreed on 4/800 pixel counts, worst \|Δvf\| 0.0006; the sphere path 100/100.

Target range over the evaluated viewpoints: p10 0.197, med **0.323**, p90 0.461 m. 78.8 % of in-frustum viewpoints have the whole silhouette inside the image ("unclipped"); gradient and line-search populations are PARTIAL/HIDDEN **by leaves on unclipped viewpoints** (base and perturbed), so their \|dvf\| is occlusion only — edge clipping is pose-dependent too and is the searcher's business, not a leaf effect. Regimes: vf < 0.10 HIDDEN, > 0.90 CLEAR.

### 2.1 Per K (paired)

| K | CLEAR / PARTIAL / HIDDEN % | PARTIAL: config has CLEAR | to CLEAR, line search med / p90 rad; found ≤ 0.25 / ≤ 0.5 rad | learnable % max / mean (px) | same, ×4 sub-pixel | med max\|dvf\| px / ss | HOME: CLEAR / PARTIAL / HIDDEN / OUT % of configs | HIDDEN → PARTIAL med / p90 rad (found ≤ 0.5) |
|---|---|---|---|---|---|---|---|---|
| 0 (no leaves) | 83.6 / 16.4 / 0.0 | – | – | – | – | – | 86 / 5 / 0 / 9 | – |
| 3 | 66.6 / 30.2 / 3.2 | 100 % | 0.125 / 0.350; 65.6 / 82.3 % | 97.8 / 65.9 | 90.1 / 58.8 | 0.070 / 0.063 | 66 / 21 / 4 / 9 | 0.075 / 0.225 (99 %) |
| 6 | 53.8 / 39.2 / 7.0 | 100 % | 0.125 / 0.350; 64.1 / 80.5 % | 97.3 / 64.9 | 89.1 / 57.8 | 0.068 / 0.062 | 52 / **32** / 6 / 9 | 0.075 / 0.250 (97 %) |
| 10 | 39.2 / 47.2 / 13.6 | 100 % | 0.125 / 0.350; 60.9 / 77.1 % | 97.7 / 66.5 | 89.7 / 59.0 | 0.070 / 0.064 | 36 / 43 / 12 / 9 | 0.075 / 0.275 (95 %) |

Definitions. *Learnable* = max over the 12 single-joint ±0.05 rad perturbations (clipped to the envelope) of \|vf(q′) − vf(q)\| > 0.02; the mean over the 12 beside it. *Line search* = 28 directions (±each joint + 16 random unit vectors) × 20 steps of 0.025 rad to 0.5 rad, first CLEAR hit, min over directions — an upper bound on the joint distance. The nearest **sampled** CLEAR pose (0.32 / 0.36 / 0.40 rad) is density-limited (20 k uniform points in the 6-D envelope sit ~0.4 rad apart) and measures the sampling, not the geometry; it is in `tables.md` for the record only. *HOME* = v5-S's `HOME_POSE_K1`; OUT = target outside the frustum from HOME (9 % of the box, the same at every K). The K = 0 row is the same viewpoints with no leaves — 16.4 % PARTIAL from edge clipping alone, 5 % of configs PARTIAL at HOME by clipping.

### 2.2 The controls, and why the pre-registered control gate fails

| control | CLEAR / PARTIAL / HIDDEN % | learnable % max / mean (px) | ×4 | med max\|dvf\| px / ss | p90 px / ss |
|---|---|---|---|---|---|
| sphere-ray (the pilot's: re-planted on every camera's ray at the same z-fraction and lateral offset) | 6.9 / 80.2 / 12.9 | **91.6** / 47.2 | 75.2 / 37.4 | 0.044 / 0.035 | 0.084 / 0.079 |
| sphere-world (the same sphere frozen in the world at the reference pose; context) | 59.2 / 29.1 / 11.7 | 100 / 96.2 | 99.8 / 94.8 | 0.173 / 0.170 | 0.435 / 0.433 |

The task pre-registered "the sphere occluder must show ~0 % learnable" at \|dvf\| > 0.02. It shows 91.6 %. This is not the instrument and not a bug — it was checked three ways (literal-function equality above; a numpy probe of pure camera rotations; a ×4 sub-pixel raster). Two things make the control non-zero:
1. **Quantisation.** A 25 mm target at the median 0.32 m is ~140 px; at 0.5 m it is ~58 px, where one pixel is 0.02 of vf — the bar. The max over 12 perturbations of a quantised count clears 0.02 almost always. ×4 supersampling halves the near-axis control (0.032 → 0.020) but the max-of-12 statistic stays above 0.02 on 75 %.
2. **Perspective.** The pilot's offset is along CAMERA x/y in metres, not in the ray's normal plane, so off-axis the two silhouettes are not similar: the control's median rises from 0.032 (θ < 15°) to 0.048 (θ 30–53°) on the pixel raster, 0.020 → 0.041 at ×4.

So the pre-registered "learnable ≥ 50 %" gate, which the leaves pass at 97–98 %, is passed by the control too and is **not evidential as written**. The instrument's discriminating quantities, reported beside it:
- **leaf vs control by off-axis angle** (median max\|dvf\|, px / ×4): θ < 15°: leaves 0.080–0.086 / 0.074–0.080 vs control 0.032 / **0.020** → **2.7× / 4×**; θ 15–30°: 0.072–0.075 vs 0.046; θ 30–53°: 0.061–0.063 vs 0.048;
- **above the control's p95** (0.101 px, 0.096 ×4): 34.0 / 32.1 / 33.6 % of leaf PARTIAL viewpoints (K3 / K6 / K10), 34.1 / 32.2 / 33.7 % at ×4;
- the mean-over-12 learnable: leaves 65–66 % vs control 47 % (px), 58–59 % vs 37 % (×4).
The sphere-world row is context for STEP30 §3's diagnosis: a world-fixed sphere is strongly pose-dependent (0.17 median, 100 % learnable); **the pilot's problem is the per-frame planting on the ray, not the shape**.

### 2.3 Gates

| gate | value | verdict |
|---|---|---|
| K3 / K6 / K10 path exists ≥ 80 % | 1.000 / 1.000 / 1.000 | PASS |
| K3 / K6 / K10 learnable ≥ 50 % | 0.978 / 0.974 / 0.977 | PASS — but see §2.2: the control passes it too |
| K = 6: HOME sees PARTIAL on 20–60 % of configs | 0.325 | PASS (K needs no retuning) |
| control sphere-ray ≈ 0 % learnable | 0.916 (px), 0.752 (×4) | **FAIL as pre-registered** — the bar is inside the quantisation floor; the leaf/control ratio and the above-p95 share are the reading |

What the map says for AP-3, independent of the bar: from a PARTIAL-by-leaves viewpoint a CLEAR viewpoint exists in the same configuration 100 % of the time; the nearest one found by a straight walk is 0.125 rad away (median), 0.35 rad at p90, and 61–66 % are within 0.25 rad; from a HIDDEN-by-leaves viewpoint the first PARTIAL-or-better pose is 0.075 rad away (median), found within 0.5 rad on 95–99 %. The gradient per 0.05 rad is 0.06–0.09 of vf (median), against a quantisation+perspective floor of 0.02–0.05 — a signal, with a noise floor a reward would have to be designed around (sub-pixel or smoothed vf, or a larger step).

---

## 3. The frozen student under leaves (item 3)

Renders: `scripts/vision/run_ap0_renders.sh` → `p3_results/ap0/{sphere,leaf_k3,leaf_k6,leaf_k10}/isaac_smoke.npz` — N = 30 envs × 10 frames at one settled posture each = 300 frames per set, `--range-envelope pilot --principal-point nominal` (the LD-1 pilot's K exactly: fx 85.5066, cx 112, cy 63), seed 20260905, spacing 24 m, housing hidden. **The batched generator's first-ever runs** (STEP43 wrote it, no one ran it): settle 0.008 mm/step, camera-pose residual 0.66 mm, live K = expected K. Each run ~30 s wall-clock including Isaac start (22–23 s after the app is up, 74 ms/frame). Pairing: identical postures and targets across the four sets (same seed → same streams), leaves nested across K.

| set | CLEAR / PARTIAL / HIDDEN | rendered vs analytic vf (leaf sets): median / p90 / max \|Δ\|; regime agreement | green px |
|---|---|---|---|
| sphere (60/15/25 planned) | 185 / 54 / 61 | – (wanted → got: 179 + 60 + 53 exact, 8 off by one regime) | – |
| K3 | 230 / 62 / 8 | 0.000 / 0.030 / 0.778; 0.983 | 1.6 % |
| K6 | 186 / 93 / 21 | 0.000 / 0.034 / 0.778; 0.967 | 3.0 % |
| K10 | 134 / 131 / 35 | 0.000 / 0.039 / 0.778; 0.967 | 4.5 % |

The 18–22 frames per set with \|Δ\| > 0.05 are the robot's own links in the sightline (`frac_structure_px` 0.16–0.79, the depth buffer counts them and the analytic evaluator cannot — the LD-1 mechanism working as intended) and 1.0 m-range targets (26 px footprints, one pixel = 0.04).

Scorer: `scripts/vision/ap0_student_under_leaves.py` → `p3_results/ap0/student/{report.md, summary.json, spotcheck/}`. Same `predict_c` / `bearing_deg` as the Phase C report; correct = 3-D error ≤ 10 mm (Gc1's definition); T_range 0.90, T_none 0.10. The pilot's own test split (< 1.0 m, n 403) scored the same way is the reference.

### 3.1 Side by side

| set | n | C / P / H | claims | precision 10 mm | false by regime | **recall CLEAR** | CLEAR err med / p95 mm | PARTIAL bearing med / p95 ° | HIDDEN mean c_hat | false hi-conf HIDDEN | ECE | worst \|gap\| (judged bins) | gap gate | bearing gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot test < 1 m | 403 | 257 / 52 / 94 | 253 | 0.996 | 1 / 0 / 0 | 0.984 | 1.21 / 2.93 | 0.52 / 1.86 | 0.001 | 0.000 | 0.035 | 0.038 | PASS | PASS |
| sphere | 300 | 185 / 54 / 61 | 185 | 1.000 | 0 / 0 / 0 | 0.984 | 1.49 / 4.34 | 0.70 / 2.14 | 0.002 | 0.000 | 0.029 | 0.004 | PASS | PASS |
| K3 | 300 | 230 / 62 / 8 | 217 | 0.977 | 4 / 1 / 0 | **0.883** | 2.87 / 9.19 | 1.11 / 9.08 | 0.001 | 0.000 | 0.050 | 0.135 | **FAIL** | PASS |
| K6 | 300 | 186 / 93 / 21 | 120 | 0.975 | 2 / 1 / 0 | **0.586** | 3.84 / 12.93 | 1.10 / 7.50 | 0.002 | 0.000 | 0.064 | 0.102 | **FAIL** | PASS |
| K10 | 300 | 134 / 131 / 35 | 39 | 1.000 | 0 / 0 / 0 | **0.276** | 4.69 / 16.99 | 1.25 / 8.85 | 0.001 | 0.000 | 0.098 | 0.209 | **FAIL** | PASS |

### 3.2 `c_hat` vs true vf — the miscalibration is UNDER-confidence, monotone in K

Top bin vf ∈ [0.9, 1.0] (the CLEAR frames): mean vf / mean c_hat / gap / share claimed:

| set | n | mean vf | mean c_hat | gap | frac claimed |
|---|---|---|---|---|---|
| pilot | 257 | 0.999 | 0.996 | −0.003 | 0.984 |
| sphere | 186 | 0.998 | 0.994 | −0.004 | 0.978 |
| K3 | 230 | 0.995 | 0.963 | −0.032 | 0.883 |
| K6 | 187 | 0.991 | 0.889 | **−0.102** | 0.588 |
| K10 | 135 | 0.983 | 0.774 | **−0.209** | 0.274 |

Failing bins (n ≥ 10): K3 [0.6, 0.7) +0.135 (n 10, the one over-confident bin; the top bin −0.032 passes); K6 [0.9, 1.0] −0.102; K10 five bins, [0.3, 0.4) −0.164, [0.5, 0.6) −0.144, [0.7, 0.8) −0.149, [0.8, 0.9) −0.197, [0.9, 1.0] −0.209. On the sphere set the same bins sit at ±0.004 in the top bin — the trained distribution is calibrated, leaves are out of it. The keypoint on CLEAR frames also drifts: median 0.5 / 0.8 / 1.0 px (K3/6/10) vs 0.2 px (sphere, pilot); the 3-D error 2.9 / 3.8 / 4.7 mm median vs 1.5 — green pixels beside the target reach the depth route.

What survives: bearing (PARTIAL median 1.10–1.25° at every K, the gate; CLEAR 0.28–0.55°), precision (≥ 0.975; 7 false claims in 900 leaf frames, all on CLEAR/PARTIAL frames with error 10–13 mm), and the no-target state (HIDDEN mean c_hat ≤ 0.002, false high-confidence 0.000 — HIDDEN by leaves is recognised as absence as reliably as HIDDEN by the sphere).

### 3.3 Verdict — STOP

The pre-registered rule: "if c_hat is miscalibrated under leaves, report it and STOP — the mode switch is unreliable and AP-3 would train on the wrong signal; the fix is the student, not the policy." It is miscalibrated, in the safe direction (it withholds range on CLEAR frames it should claim, it never claims on HIDDEN), and the effect scales with K exactly as the green pixel share does (1.6 / 3.0 / 4.5 %). A RECOVER policy rewarded through this `c_hat` would see a target it has already cleared as still occluded 12–72 % of the time. **AP-3 does not start on this student.** The fix is on the student's side and its ingredients exist as of today: `p3_isaac_batched.py --occluder leaf` generates the frames; retrain Phase C with leaf frames in the mix and re-run `ap0_student_under_leaves.py` — the gap gate on the leaf sets is the acceptance test.

---

## 4. Spot-check (item 4)

`p3_results/ap0/student/spotcheck/<set>/<REGIME>_frame<i>_vf<vf>_c<c_hat>_<CLAIMED|WITHHELD>.png`, 12 per set (4 CLEAR / 4 PARTIAL / 4 HIDDEN), 6× upscale, GT keypoint white +, student gold +; the per-frame table with vf, range, error, c_hat, bearing, keypoint px and claim is in `report.md`. Two to look at: `K10/CLEAR_frame0284_vf1.00_c0.62_WITHHELD.png` — the target fully visible in a gap between six leaves at 0.54 m, keypoint 1.4 px off, 8.4 mm error, `c_hat` 0.62 (the failure mode: a clear target inside foliage read as partial); `K6/PARTIAL_frame0014_vf0.61_c0.72_WITHHELD.png` — a leaf across the lower half, keypoint on the visible cap, `c_hat` 0.72 ≈ vf (the head working as trained). The generator's own overlays (12 per set, `<set>/overlays/`) show the raw frames with the leaves. `p3_results/ap0/v5s_scene_smoke_{leaf,sphere}/env*.png` are the v5-S env's wrist frames with the hook's occluders.

---

## 5. What is NOT claimed, and what to do next

- No policy, no residual, no rollout, no training — as scoped. The v5-S hook was smoke-rendered, never rolled out.
- The instrument has no robot body; §3's rendered sets do (their links are why 6 % of leaf frames disagree with the analytic vf). Self-occlusion as a pose-dependent occluder is measured nowhere yet.
- The pre-registered 0.02 bar is inside the pixel quantisation floor at 224×126 for a 25 mm target at 0.3–0.5 m. Any AP-3 reward on Δvf needs either a sub-pixel vf (the evaluator has a `--supersample` raster ready), a step larger than 0.05 rad, or a floor-referenced threshold (0.10 = the control's p95).
- STEP43's settle gate (`0.02 mm/step` on the max over N envs, 180 steps) ABORTED the first N = 30 run at 0.02206 with 0.018 at N = 4; the generator now takes `--settle-steps` / `--settle-tol-mm` and these runs used 240 / 0.03 (tail 0.008). The 5k gate run of STEP43 §3 should carry the same flags or the bar will bite at N = 64.
- Next, in order: (1) Phase C retrain with leaf frames (mix TBD — the K = 6 set's 62/31/7 is a reasonable start), acceptance = the §3.1 gap gate on all three K sets plus the sphere set unchanged; (2) only then AP-3, with the §2.3 numbers as its environment spec (K = 6, HOME PARTIAL 32 %, nearest CLEAR 0.125 rad); (3) bit-identity of `RenderEnv` with `occluder=None` against the frozen path before any AP-3 number is compared with sim-v1.

---

## 6. Wall-clock

| stage | time |
|---|---|
| visibility map, 200 × 20 000, three K + two controls, ×4 raster, line searches | 4 636 s (77 min), GPU 100 %, 4.7 GB |
| four renders (300 frames each) | ~30 s each incl. Isaac start; 74 ms/frame |
| two v5-S scene smokes | ~40 s each |
| student scoring, four sets + pilot | 5 s |
| session end to end (build, smokes, two instrument rewrites, runs, this file) | ~4 h 15 min |

## 7. Files (uncommitted, `dev/hw-mainset`)

New: `src/isaac_so_arm101/perception/occluders.py`, `occluders_isaac.py`, `perception/tests/test_occluders.py` (15 tests); `scripts/vision/ap0_visibility_map.py`, `ap0_student_under_leaves.py`, `run_ap0_renders.sh`; `scripts/rsl_rl/v5s_leaf_scene_smoke.py`; this file.
Modified: `scripts/vision/p3_isaac_batched.py` (`--occluder`, `--leaf-k`, `--settle-steps`, `--settle-tol-mm`, the leaf plan/placement/check; default path = STEP43), `scripts/rsl_rl/v5s_student_adapter.py` (`add_render_scene(occluder=, leaf_k=)`, `RenderEnv._place_occluders`; default path unchanged).
Results (on disk, not for git): `p3_results/ap0/{vismap, sphere, leaf_k3, leaf_k6, leaf_k10, student, v5s_scene_smoke_leaf, v5s_scene_smoke_sphere, gen_smoke, vismap_smoke, student_pilotonly}` and the `*.log` beside them.
Suite: `env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/perception/tests -q` → 201 passed, 3 xfailed.
