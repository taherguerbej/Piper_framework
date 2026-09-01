# P4 validation — PROGRESS LOG (persistent, survives session death)

Task: `CC_PROMPT_p4_validation_2026-08-31.md`. Tests the ANALYTIC claims in
`HANDOFF_P4_prep_and_target_sizing_2026-08-31.md` §7/§8 empirically.

**Why this file exists:** three earlier sessions did this work in session-scoped
scratchpads under `/mnt/data/tmp/claude-1000/...` and the results were stranded when
each session ended. Everything of value now lands in `p4_validation/` inside the repo.

## Rules being honoured
- No training. No main dataset generation. No permanent edit to
  `dual_piper_vision_env_cfg.py`, FOV constants, estimator default, v5-R, v5-S, checkpoints.
- All edits under test are made on a COPY, then restored; repo cleanliness verified by
  `git status` after each.
- Run with `env -u PYTHONPATH .venv/bin/python`, `-u` for anything launching Isaac.

## Status
| test | state | verdict |
|---|---|---|
| T0 throughput | **DATA RECOVERED** (csv, 2 rows: 16-env + 1-env) | needs write-up |
| T1 resolution 98x70 -> 154x112 | **MOSTLY DONE**: suite diff empty (351/351 both), cfg diff v5R/v5S EMPTY, vision cfg = exactly the 2 intended paths, node graph identical. **GAP: step 6 live max(dK) never finished** (Isaac startup took 264 s then session died) | pending step 6 |
| T2 FOV provenance + mm error | script `test2_fov.py` recovered, output NOT saved | re-run (offline) |
| T3 label/baseline decoupling | scripts `test3_callgraph.py` + `p4t3_import_graph.py` recovered, output NOT saved | re-run (offline) |
| T4 size<->resolution equivalence | **RENDER DATA RECOVERED**: 120 rows x 2 res (154x112, 92x67), paired by row order, n_core logged | re-run `analyse_p4.py` (offline) |

## Session log
- 2026-08-31 ~17:00 — session 4 start. Found prior artifacts in 3 scratchpads
  (227f1339, cbe694de, ed63d593). Repo verified CLEAN. Consolidating.
- Artifacts consolidated into `p4_validation/artifacts/{s1_227f1339,s2_cbe694de,s3_ed63d593}/`
  (510 MB of `repo_bef`/`repo_aft` tree copies deleted; 2.0 MB kept).

### Key recovered numbers (verbatim, for the write-up)
- T0 `p05_throughput.csv`: 154x112 @ 16 envs -> 2629.831 img/s render, 1036.133 img/s loop,
  3730.078 kframes/h, **0.0268 h per 100k frames**, 8.0317 GB/100k.
  154x112 @ 1 env -> 119.905 / 34.928 / 125.742 / **0.7953 h per 100k**.
  A second 16-env run (scratchpad copy) gave 0.0283 h/100k -- consistent.
- T1 `diff_v5r.txt` and `diff_v5s.txt` are BOTH 0 bytes = zero differing config paths.
  `diff_vision.txt` = exactly 2 paths: `scene.wrist_cam.{width,height}` 98->154 / 70->112.

## 2026-08-31 ~17:10 — offline analyses RE-RUN and saved (session 4)
Outputs now persisted in `p4_validation/`: `T4_analysis.txt`, `T2_fov.txt`,
`T3_callgraph.txt`, `T3_import_graph.txt`. Scripts copied beside them.

- **T3 step 2 = PASS, conclusively.** Two independent AST scans agree.
  closure(labels) = {geometry, labels} only. `make_label` reachable call graph = 8
  functions across 2 modules (labels, geometry); `{depth_reduce, baseline_estimate,
  detector, estimator}` reachable: NONE. Reverse control: baseline_estimate DOES
  reach depth_reduce, and does NOT reach labels. Name scan of all 6 label-composition
  functions (docstrings stripped): no depth/reduction names. VERDICT DECOUPLED.
- **T2 = the headline finding.** 37.3 and 36.4 did NOT drift: they are the SAME
  camera_info (fx=fy=183.23, cx=240.9, cy=139.4 @480x270) under two conventions.
  cy is +4.4 px off centre so the vertical field is ASYMMETRIC: 37.264 deg down /
  35.480 deg up; 36.382 = half the total. Sim uses the IMAGE-CENTRE convention
  (labels.vertical_half_fov_deg = atan(0.5H/fy)), so like-for-like the gap is
  **+9.68 deg, not the handoff's +8.79**. O4 cost = a LOGGED fraction only
  (74.89% vs 73.28% of the cone in-rect).
  Deployment mm error @0.5 m: STRETCH resize fy ratio 1.410 -> 13.5-121.3 mm vertical;
  ASPECT-PRESERVING -> 3.8-34.6 mm. Floor for scale = 2.04 mm.
- **T4 = DIVERGES.** n_core = 3.0 px at floor in ~100% of frames in ALL 8 cells, so
  the rho-identical assumption HOLDS and the test is falsifiable.
  4a @0.5 m: predicted 2.00->2.89 total; measured paired d = **+0.05 mm**,
  CI [-0.39,+0.56], sign p=0.86 -> NOT significant. Bearing +0.41 (p=0.043) IS
  significant; **range +0.02 (p=0.58) is NOT** -> the handoff's "counterintuitive"
  inverted-range claim is NOT confirmed.
  4b THE EQUIVALENCE FAILS: footprint matches (n_mask 9.00 vs 8.50 @0.5 m; 24.5 vs
  24.5 @0.3 m) but total error diverges +1.63 mm (p=0.0003) @0.5 m and +1.07 mm
  (p=0.0014) @0.3 m. 5cm@92x67 is much worse than 3cm@154x112 at equal footprint.

## 2026-08-31 ~17:15 — TEST 1 re-verified INDEPENDENTLY this session
- **step 6 LIVE dK: PASS.** Ran `p4t1_live_k.py` against BOTH trees (results in
  `T1_liveK_{after_154x112,before_98x70}.json`, log `T1_liveK.log`, provenance
  `T1_dK_provenance.txt`).
  - AFTER @154x112: K_live fx=fy=53.9160 cx=77 cy=56; **max|dK| = 8.51e-07**, which is
    `0.00000` under p3_isaac_replication.py:484's own `{:.5f}` format and passes its
    `dK > 0.05 -> ABORT` gate (line 485) by 58784x. Residual = **0.223 of one float32 ULP**
    (ULP@53.916 = 3.81e-06); casting both to float32 gives exact equality. It is the
    float32 GPU readback of a float64 analytic value, NOT a resolution mismatch.
    The script's own `VERDICT` line prints FAIL only because it tests `dK == 0.0`
    exactly — stricter than the repo's contract and unreachable through a float32 buffer.
  - `focal_length` = 7.336424481592235 == `_focal_length_for_half_fov(55.0, aperture)`
    -> **is_solved: True**. Still solved, not hand-set. K stable across all 5 frames.
  - **CONTROL, unchanged tree @98x70: max|dK| = 28.00000** (fx 34.3102 vs 53.9160),
    560x OVER the abort threshold. The instrument is sensitive and the §3 split is REAL:
    as it stands today the training env WOULD abort p3_isaac_replication's contract test 3.
- **steps 1-3 suite A/A diff: EMPTY.** `T1_suite_BEFORE.txt` / `T1_suite_AFTER.txt` hold
  319 per-test outcomes each, **all PASSED**, `diff` empty. Pre-existing failure recorded:
  `perception/live_detect_test.py` fails COLLECTION on `ModuleNotFoundError: rclpy` in
  BOTH trees (ROS not in the venv) — excluded by `--ignore`, unrelated to resolution.
- **step 5 the two named files: 56 passed BEFORE, 56 passed AFTER.**
- **METHOD NOTE (cost me a wrong intermediate result):** a `src`-only copy is NOT enough.
  `test_labels.py:30-34` resolves `_REPO = parents[3]` and reads
  `scripts/analysis/p05_resolution_sweep.py`; against a src-only tree 2 tests fail with
  FileNotFoundError. `test_noise_check.py:108` additionally self-skips on missing
  `logs/rsl_rl/<run>`. The correct harness is a REPO-ROOT hardlink copy
  (`cp -al src scripts p05_results p3_results p02_results logs`) with only the vision cfg
  un-linked and edited. Both earlier wrong readings (2 failed / 8 skipped) were artifacts
  of an incomplete copy, not of the resolution change.
- Live tree re-verified 98x70 and `git status` clean for the vision cfg after every step.

## 2026-08-31 ~17:30 — ALL FIVE TESTS COMPLETE. Deliverable written.
`P4_VALIDATION_RESULTS_2026-08-31.md` (repo root, 388 lines) holds the full write-up.

- T1 config diff RE-RUN independently this session and reproduced exactly:
  v5s 764 leaves / 0 diff, v5r 852 / 0 diff, vision 922 / exactly 2 intended paths.
  (`T1_cfgdiff_result.txt`, `T1_cfgdiff.log`)
- T3 step 1 CONFIRMED from artefacts (`T3_step1_artefacts.txt`): both P3.5 reports carry
  one label set + one round_trip_clear + one regime census + 4 methods at identical n
  (301/301/301/301 and 86/86/86/86), one seed 20260830. Step 3 therefore NOT needed.
- T4 mechanism established (`T4_mechanism.txt`): centroid error is ~0.109-0.174 px across
  all 8 cells while n_mask spans 41x; rho(n_mask,bearing_px) = -0.129, p=0.045 -> the
  footprint term is REAL but an order of magnitude too weak to carry 4.1. The mm spread
  (4.62x) is the Z/f_px conversion. Size moves footprint only; resolution moves footprint
  AND f_px -> the equivalence omits exactly that factor.
- T2 P4-vs-P6 asymmetry found: HALF_FOV_DEG=55.0 is duplicated at 3 sites (labels.py:74,
  v5s_obs.py:71, p05_resolution_sweep.py:210), pinned by test_stage0_contract.py, drives
  default_intrinsics() (every label) AND the pre-registered v5-S 55deg gate / in_view_frac
  that model_399 was accepted on. So unlike the resolution change (config diff EMPTY), an
  FOV change REDEFINES the v5-S acceptance metric. Recommend NOT bundling with 7.2.
- NEW LEVER surfaced, absent from the handoff: the 480x270 -> 154x112 resize breaks aspect
  (16:9 -> 11:8), fy ratio 1.410 -> 13.5-121.3 mm deployment error; crop-to-11:8-then-scale
  gives 3.8-34.6 mm. Free, and worth more than the FOV constant.

### FINAL STATE
- Repo CLEAN: vision cfg still 98x70, `git status` shows no modification from this task.
- Nothing trained, no dataset generated, no constant/checkpoint touched.
- STOPPED as instructed. No action taken on the results.
