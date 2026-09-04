# STEP 36 — A2: REST re-picked on max clearance (**tight<15 0.903–0.909, in_view 1.000, adopted; pair frozen in V3.1 (g)**). B: the render-in-the-loop cost probe — **N = 128 is the ceiling on this GPU (256 stalls at 7.6 / 8.15 GB), K matches to 0.35 float32 ulps, and the in-loop student reproduces the offline one to 0.4 mm median on replayed pilot frames.** Comparator for Phase 1a = D1r2 at N = 128.

Read-only on the policy. A2: 66 s of kinematics + 3 evals. B: 8 probe runs + 3 evals at N = 128.
Two commits: `b754981f5` (amendment (g), alone). The gate ratio is dropped from every report
from here (V3.1 (g)); it stays in the JSONs.

---

## A2.1 The search — same as STEP35 §3, constraints and tie-break as pinned

200,000 uniform right-arm draws in the 0.9 envelope (seed 0); feasible = clearance (links 3–6
vs left HOME links 3–6) ≥ 0.20 m, link6 within **0.35 m** of the box centre, ground-clear
(origins 1–6 ≥ 0.08 m, tip ≥ 0.02 m), right link6 y ≤ −0.05 (R-deploy anchor filter):
**30,220 feasible**; of 18,007 scored on all 4,096 rays, **3,100 are blocked 0.0000 in every
octant**. Tie-break ORDER as pinned: envelope margin ≥ 0.3 of the half-range as a constraint
(a wall pose is a bad rest), then **maximise clearance**, then margin; local refinement under
the same constraints.

| pose | q (rad, right_joint1..6) | link6 (root) | dist to centre | clearance 3–6 | margin | blocked |
|---|---|---|---|---|---|---|
| **top 1 → REST (refined)** | **[−0.7249, 2.4940, −2.3962, 1.0888, 0.7642, −0.2077]** | (0.460, −0.483, 0.252) | 0.350 | **0.4525** | 0.304 | 0.0000 |
| top 1 (pre-refine) | [−0.6748, 2.4116, −2.1557, 0.7486, 0.7247, −0.0459] | (0.453, −0.460, 0.207) | 0.343 | 0.4342 | 0.340 | 0.0000 |
| top 2 | [−0.6990, 2.3391, −2.3896, −0.6552, −0.5155, −0.4876] | (0.433, −0.479, 0.402) | 0.326 | 0.4269 | 0.321 | 0.0000 |
| top 3 | [−0.6611, 2.3704, −2.3925, 0.9447, 0.0496, −0.8315] | (0.450, −0.495, 0.349) | 0.344 | 0.4265 | 0.319 | 0.0000 |
| STEP35 pick (margin-first) | [0.1534, 1.4531, −1.5924, −0.0974, −0.0904, 0.1442] | (0.327, −0.099, 0.514) | 0.181 | 0.2934 | 0.796 | 0.0000 |
| STEP35 candidate (rejected) | [0, 1.3630, −1.0151, 1.1162, −0.2749, 0] | (0.315, −0.172, 0.352) | 0.011 | 0.3000 | — | **0.309** |

The max-clearance family parks the reacher low and far to its own side (x ≈ 0.45, y ≈ −0.48,
z 0.2–0.4 m), elbow folded; the 0.35 m EE bound is binding on the refined pick. "All links"
clearance is 0.300 m for every pose — the two base columns are 0.30 m apart — so links 3–6
is the only clearance that varies and the one reported.

## A2.2 D1r2 — D1 with the static anchor = REST, 3 seeds (moving for the record)

| | never-acq | in_view (static) | **tight<15 (static)** | envs in_view < 0.1 / < 0.5 | realised clearance per env q10 / q50 / q90 | min |
|---|---|---|---|---|---|---|
| **D1r2** (REST, 0.4525 cmd) | 0 / 0 / 0 | **1.000 / 1.000 / 1.000** | **0.9025 / 0.9090 / 0.9049** | **0 / 0** | 0.444 / 0.450 / 0.457 | 0.441 |
| D1r (STEP35 pick, 0.293 cmd) | 0 / 0 / 0 | 1.000 / 1.000 / 1.000 | 0.4599 / 0.4651 / 0.4648 | 0 / 0 | 0.273 / 0.275 / 0.280 | 0.270 |
| D1 (STEP34, pool anchors) | 0 / 0 / 0 | 0.948 / 0.950 / 0.956 | 0.5451 / 0.5493 / 0.5682 | 18 / 59 | 0.183 / 0.298 / 0.473 | 0.105 |

Moving, for the record: D1r2 in_view 0.952 / 0.950 / 0.957, tight 0.540 / 0.548 / 0.562
(D1r 0.946 / 0.943 / 0.951 and 0.542 / 0.547 / 0.567). Static θ at D1r2: q10 / 50 / 90 =
3.2 / 8.6 / 14.9°; per-env tight q10 / 50 / 90 = 0.71 / 0.96 / 1.00.

**Pre-registered readings, all three met.** Realised clearance ≥ 0.40 m on **100 % of envs**
(commanded 0.4525; the arm sags 0.100 rad on j2 and 0.074 on j3 under the implicit PD, link6
moves 80.5 mm, clearance loses 8 mm), and tight<15 ≥ 0.85 (0.903–0.909; STEP35 §4's curve
predicted ~0.90 at ≥ 0.40 m — confirmed). in_view 1.000; drift residual 0.

**Decision rule → tight ≥ 0.85 → the max-clearance pick is REST.** Frozen with HOME in
**V3.1 amendment (g), commit `b754981f5`** (both joint vectors, positions, clearance, occlusion,
the measured static spans, the STEP35 pick as the hardware fallback, and the ratio's removal).

## B.1 The harness (`scripts/rsl_rl/v5s_render_probe.py`)

The v5-S eval env at the frozen pair (regime R-deploy, HOME start, REST anchor) plus, taken
verbatim from the vision env cfg and the P3 generator: a `TiledCamera` on `left_link6` at the
ZED optical offset, 224 × 126, focal solved from the 52.640° half-field (7.999069), AA **Off**
(verified through the carb setting, as P3 does), the P3 target sphere (r 0.025, red, dielectric)
synced to the command at both ends of `step` and on reset, the orange debug marker off, the ZED
housing hidden in every env (asserted = num_envs). The Phase C student (`make_net_c`, seed
20260902 val-selected checkpoint) runs on every frame through EXACTLY `Data.batch` +
`Net.forward` + `backproject_t` on the live tensors. Its output is computed, timed and scored,
**not fed to the policy** (that wiring is Phase 1a); the cost is identical either way.

## B.2 Cost table (200 timed steps after 20 warm-up, static condition, seed 12345)

| N | env.step incl. render (median / p90) | student fwd | total per step | env-steps / s | one 2 × 1050-step eval | GPU used (nvidia-smi) | torch peak | RSS |
|---|---|---|---|---|---|---|---|---|
| 16 | 21.4 / 25.2 ms | 1.5 ms | 24.6 ms | 651 | **0.9 min** | 5,510 MB | 158 MB | 7.3 GB |
| 64 | 39.2 / 43.4 ms | 5.6 ms | 46.2 ms | 1,385 | **1.6 min** | 6,212 MB | 514 MB | 7.4 GB |
| **128** | 62.1 / 66.5 ms | 13.1 ms | 77.0 ms | 1,662 | **2.7 min** | **7,225 MB** | 984 MB | 7.4 GB |
| 256 | **STALLED** at the first render: GPU 7,639 / 8,151 MB, 12 % utilisation, 0 % CPU, nothing after "Completed setting up the environment" for 9 min; killed | | | | | | | |
| 512 | not attempted — cannot fit if 256 does not | | | | | | | |

The render dominates (env.step 21 → 62 ms); the student is 6 % → 17 % of the step. The
non-rendered eval at 512 runs the same rollout in 45 s, so at N = 128 the render-in-the-loop
eval costs ~3.6× the state-only one. Isaac with cameras holds ~5 GB of VRAM before the first
env; the tiled frame buffer grows ~13 MB per env and the RTX working set with it.

**Chosen N = 128** — the largest that fits, with 0.9 GB of VRAM headroom and a 2.7-minute
eval. A 3-seed × 2-variant Phase 1a sweep is ~16 min.

## B.3 Cross-check (a) — live K vs `labels.default_intrinsics(224, 126)`

| | sim (every env identical) | expected | diff |
|---|---|---|---|
| fx = fy | 85.5066376 | 85.5066349 | **2.67e-6 abs = 0.35 float32 ulps (7.6e-6 at 85.5); 3.1e-8 relative** |
| cx, cy | 112.0000, 63.0000 | 112, 63 | 0 |

The literal 1e-6 absolute is not met and cannot be: the camera reports a float32 matrix whose
ulp at fx is 7.6e-6; it agrees to a third of that. Same K as the pilot's stored float32 K.

## B.4 Cross-check (b) — 50 CLEAR, occluder-free pilot frames replayed in the loop

Replay: left joints := the pilot's settled `left_q`, right arm := the cfg default (P3's), the
sphere at the pilot's `target_w` from each env's origin, the PD holding target recovered by
four 90-step settle rounds (the pilot stores only the settled q; a raw replay sags 0.4–10 mm),
one physics step, three settle renders (P3's `_grab`). Same student, same K on both sides.

| | spacing 2.5 m (the eval's) | **spacing 12.0 m** |
|---|---|---|
| pose replay, optical origin (median / max) | 0.01 / 9.37 mm | 0.01 / 9.37 mm |
| frames whose depth median differs > 1 mm (replay not converged) | 7 / 50 | 7 / 50 |
| rgb pixels differing at all / by > 8 (of 255) | 31.8 % / 10.95 % | 30.6 % / **5.57 %** |
| rgb mean \|Δ\| / p99 | 4.77 / 85 | 1.98 / 31 |
| depth valid-mask agreement / \|Δd\| median | 99.39 % / 0.10 mm | 99.63 % / 0.10 mm |
| student in-loop vs offline \|Δpoint\| med / p95 / max, all 50 | 0.5 / 14.0 / 27.2 mm | 0.4 / 7.4 / 22.4 mm |
| same, the 43 converged frames | 0.4 / 6.6 / 27.2 mm | **0.4 / 2.8 / 22.4 mm** |
| \|Δc_hat\| median / max; claims agree | 0.0000 / 0.0001; 100 % | 0.0000 / 0.0007; 100 % |
| error vs GT `point_cam_star`, 43 converged: in-loop vs offline (med / p95) | 1.1 / 6.9 vs 1.1 / 2.6 mm | **1.1 / 2.9 vs 1.1 / 2.6 mm** |

Reading, in three parts:
1. **Neighbouring robots are in frame at 2.5 m spacing** — the > 8 diff fraction halves at 12 m
   and the in-loop p95 error drops 6.9 → 2.9 mm. Phase 1a should run at a large spacing (it
   is free); the state-only comparators are spacing-independent.
2. **The tiled renderer differs from the P3 single camera at the pixel level everywhere**
   (30 % of pixels by a mean of ~2/255, STEP32's same-renderer RTX floor is 3.9 % / 1.1/255),
   concentrated on link silhouettes (`replay_pairs.png`). It does not move the student:
   c_hat is unchanged to 7e-4, claims agree 100 %, the point moves 0.4 mm median.
3. **The 22-mm outlier (frame 3436) is the student, not the renderer**: images identical
   except the target's 4–5 px blob (0.6 % of pixels differ), yet the core-percentile depth
   window flips by 22 mm. A small-target sensitivity of the head; worth its own line in the
   Phase 1a risk list, not a harness defect. The 7 non-converged frames are postures the
   PD cannot hold at the pilot's settled q (limits/contact); they are excluded above and
   would not exist in a live rollout, which has no replay.

**Diagnostic, not a result (privileged policy, student unfed):** on the live rollout at the
pair, the real student's bearing error is **0.13° median / 0.26–0.34° p95** in the frustum,
range error 1.0 / 1.4 mm on claimed frames, claimed 100 % in frustum. That is the injector's
CLEAR row (0.17 / 0.39); the first real-student number, to be re-read in Phase 1a with the
student in the loop.

## B.5 Comparator for Phase 1a — D1r2 at N = 128, 3 seeds (state-only eval, no render)

| cond | never-acq | in_view | tight<15 | realised clearance q10 / q50 / q90 | min |
|---|---|---|---|---|---|
| **STATIC** | 0 / 0 / 0 | **1.000 / 1.000 / 1.000** | **0.9012 / 0.9094 / 0.8921** | 0.444 / 0.451 / 0.458 | 0.442 |
| MOVING | 0 / 0 / 0 | 0.952 / 0.957 / 0.958 | 0.547 / 0.553 / 0.567 | 0.154 / 0.214 / 0.278 | 0.068–0.124 |

Against the 512-env D1r2 (static tight 0.903–0.909, moving in_view 0.950–0.957) the 128-env
spans overlap; as V3.1 (d) requires, **these 128-env spans, not the 512-env ones, are the
Phase 1a comparators**: static in_view = 1.000 and tight<15 ∈ [0.892, 0.909]; moving in_view
∈ [0.952, 0.958], tight ∈ [0.547, 0.567]; never-acquired 0.

## Wall-clock

| step | time |
|---|---|
| A2 search | 66 s |
| D1r2 × 3 | 2 min 16 s |
| amendment (g) + commit | 1 min |
| probe: build + smoke + N16/64/128 + two replays | ~6 min of sim; the stalled N = 256 cost 9 min before it was killed |
| D1r2 at N = 128 × 3 | 2 min 6 s |
| session | ~42 min |

## Artefacts (uncommitted except the amendment)

- `scripts/analysis/rest_pose_a.py` (`--tiebreak clearance --min-margin --max-ee-dist`), `rest_step36/{rest_search.json, rest_xcheck.json, agg/}`.
- `scripts/rsl_rl/v5s_render_probe.py` (the harness + cross-checks), `run_probe_step36.sh`, `run_probe_step36b.sh`,
  `probe_step36/{N16,N64,N128,N256 (stalled log),N64_replay_sp2p5,N64_replay_sp12}/probe.json`, `xcheck_pilot.npz`, `replay_pairs.png`, `agg_n128/`.
- `scripts/rsl_rl/aggregate_v5s_regime.py` — ratio row removed (V3.1 (g)).
- `p3_results/v5s_noise/{D1r2,D1r2n128}_seed*`, `phase9_rest2.log`, `phase10*_probe.log`, `phase11_n128.log`.

Not done: the student is not wired into the observation (Phase 1a); no retrain; the 7
non-converged replay frames were excluded, not fixed.
