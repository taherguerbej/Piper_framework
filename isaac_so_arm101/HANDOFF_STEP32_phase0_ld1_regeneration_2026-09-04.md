# STEP 32 — Phase 0: pilot regenerated on LD-1-fixed labels, release gate re-validated. **Gc1 PASS 0.996 ×3; the head stops claiming the memorised LD-1 frames (53/66 → 20/66; the three named train frames 9/9 → 0/9); Gc2 within noise.**

ONE axis: labels. Postures, placements and splits bit-identical to the pilot; renders identical
up to RTX nondeterminism (§2). Protocol for Phase C unchanged from STEP23. Wall-clock **2 h 36 min**
(budget ~1 h 45; the overrun is the render, §7).

---

## 0. COMMITS (before anything ran)

| | hash | content |
|---|---|---|
| A | `b09399bf5` | eval-side tooling (STEP29/30) + HANDOFF_STEP18–23, 26, 29, 30, 31 + v5s_noise aggregates/phase logs. 19 files. **0 `.pt`, 0 `.npz`, 0 `datasets/`** (verified on the staged list). |
| B | `3a38708d9` | `PERCEPTION_CONTROL_STRATEGY_V3` alone. |

V3.1 amendments (a)–(d) appended to the strategy after commit B, verbatim as specified,
**uncommitted** so B stays revertable as V3-as-proposed.

## 1. REGENERATION — same configuration

`p3_isaac_replication.py --housing hidden --frames 5000 --seed 20260901 --out /mnt/data/datasets/p4/pilot_5k_ld1`,
generator at HEAD (`f360aed14`, the STEP24 fix is unconditional), resolution the pinned
224×126 (old npz K fx 85.5066 = `default_intrinsics(224,126)`, no override), roll screen off,
all other defaults. Old pilot untouched at `pilot_5k/`. Output: npz 71,948,720 B, manifest
5,000 rows carrying both `visible_fraction` (depth-buffer) and `vf_two_render` (old ratio).

## 2. POSTURE-IDENTITY ASSERT — **PASS**; renders identical up to renderer noise

`scripts/vision/p4_pilot_ld1_identity.py` (new), old vs new npz + manifest:

| quantity | identical? |
|---|---|
| `left_q` (5000×6), `T_world_optical`, `point_cam_star`, `uv_star` (NaN-aware), `episode_id`, `split`, `K` | **bit-identical** |
| manifest `target_*_w`, `point_cam_*`, `u*/v*/z*`, `horizon_roll_deg`, `has_occluder`, `n_analytic_px`, `split`, `wanted` | **string-identical on 5000/5000** |
| `n_target_px` / `n_unoccluded_px` | 2 / 1 frames differ by ONE pixel (2545: 28→29, vf 0.200→0.216; 3954: 57→56, vf 1.0→1.0); no regime effect |
| new `vf_two_render` vs old `visible_fraction` | equal on 4999/5000 (frame 2545) |
| `rgb` | 3.87 % of pixels differ, mean |Δ| 1.08/255, p99 = 3; 0.006 % of pixels differ by > 8 (silhouette-edge flips) |
| `depth` | valid-mask agreement 99.9999 % (87 px); finite pairs differing 0.37 %, median 0.06 mm; max outliers = edge pixels flipping surface |

**Judgment call, stated:** my chain's identity step was stricter than the task's assert — it
required bit-identical renders and stopped (rc=2). The task's assert is on POSTURES, which
pass exactly; the pixel deltas are RTX nondeterminism at silhouette edges, quantified above,
and the census below matches the offline prediction exactly. I continued. If a strictly
one-axis training comparison is wanted, the offline re-label of the OLD npz (STEP24, 7.6 s)
gives bit-identical inputs with only labels moved; not run.

**Regime census: CLEAR 2977 / PARTIAL 705 / HIDDEN 1318 — matches STEP24's prediction
EXACTLY.** 30 regime changes, the same 30 frames as STEP24 §3 (15 STEP22 LD-1, 7 periphery
LD-1, 8 τ-adjacent crossings incl. 3818 up and 4816 up).

## 3. GENERATOR GATES on the new CLEAR population (n = 2977) — STEP15 hard bars, bands retired

| gate | new | STEP16 (old) | hard bar | verdict |
|---|---|---|---|---|
| G1 3-D p95 mm | 2.1314 | 2.1616 | ≤ 6.690 | PASS |
| G2 3-D med mm | 1.0916 | 1.1003 | ≤ 4.739 | PASS |
| G3 bearing p95 deg | 0.2067 | 0.2109 | ≤ 0.3721 | PASS |
| G4 range p95 mm | 1.5966 | 1.6437 | ≤ 6.444 | PASS |
| G5 mean du px | −0.0092 | −0.0118 | |·| ≤ 0.15 | PASS |
| G5 mean dv px | +0.0016 | +0.0018 | |·| ≤ 0.15 | PASS |
| G6 cam pose residual mm | 0.8032 | 0.8032 | ≤ 1.000 | PASS |

Every gate moved slightly toward better — the 27 frames that left CLEAR were the ones with a
link in front of the target. `overall_pass = true`.

## 4. PHASE C RETRAIN — protocol unchanged (3 seeds, 6000 steps, LR 3e-4, batch 32, val-selected, row-indexed masking, all six standing asserts passed on every launch)

Launches: `p3_results/p4_pilot_ld1/phasec_seed{20260901,02,03}`, `report/`, `spotcheck/`.
Comparator: STEP23 Phase C (`p4_smoke_p2/20260902_16{1605,2126,2647}_phasec_*`).
< 1.0 m test population **N = 403** (was 403; CLEAR 257 / PARTIAL 52 / HIDDEN 94, was 258/52/93).

### 4.1 Gc1 — precision of the range claim at c_hat ≥ 0.90, error ≤ 10 mm, bar ≥ 0.98

| seed | selected step | claims | precision @10 mm | false | @20 mm | recall (true CLEAR) | verdict |
|---|---|---|---|---|---|---|---|
| 20260901 | 6000 **(budget binding)** | 256 | **0.9961** | 1 | 1.0000 | 0.9883 | PASS |
| 20260902 | 4750 | 253 | **0.9960** | 1 | 1.0000 | 0.9844 | PASS |
| 20260903 | 5500 | 255 | **0.9961** | 1 | 1.0000 | 0.9883 | PASS |

STEP23 on old labels: 1.0000 / 1.0000 / 0.9960. **Leaks as k / N per regime (claims / frames of that regime; false in parentheses):**

| seed | CLEAR | PARTIAL | HIDDEN |
|---|---|---|---|
| 20260901 | 254 / 257 (0) | **2 / 52 (1)** | 0 / 94 (0) |
| 20260902 | 253 / 257 (1) | 0 / 52 (0) | 0 / 94 (0) |
| 20260903 | 254 / 257 (1) | **1 / 52 (0)** | 0 / 94 (0) |

Attribution of every claim that is on a non-CLEAR frame or wrong by > 10 mm:

| seed | frame | regime | vf | err mm | c_hat | note |
|---|---|---|---|---|---|---|
| 01 | 1513 | PARTIAL | 0.712 | 15.3 | 0.923 | the one genuine PARTIAL false claim |
| 01 | 4221 | PARTIAL | 0.821 | 3.0 | 0.912 | τ-adjacent PARTIAL, point is accurate |
| 02 | 3714 | CLEAR | 1.000 | 12.9 | 0.956 | same tail frame as STEP23 seed 03 (12.4 mm) |
| 03 | 3714 | CLEAR | 1.000 | 11.8 | 0.984 | " |
| 03 | 4221 | PARTIAL | 0.821 | 6.4 | 0.910 | accurate |

None of the leaks is an LD-1 frame. STEP23's "zero PARTIAL/HIDDEN leaks" becomes **PARTIAL
2/52, 0/52, 1/52 (one false), HIDDEN 0/94 ×3** on honest labels.

### 4.2 Gc2 — no CLEAR regression vs STEP23 Phase C, < 1.0 m test CLEAR, worse direction only

| run set | median mm (per seed) | p95 mm (per seed) | n |
|---|---|---|---|
| STEP23 Phase C (reference) | 1.812 / 1.211 / 1.213 | 4.605 / 4.084 / 4.143 | 258 |
| **this run set** | 1.833 / 1.206 / 1.706 | 5.296 / 2.934 / 5.560 | 257 |

Median non-overlap worse: **False**. p95 non-overlap worse: **False**. **Gc2 PASS — within
noise.** Reported honestly: two of three p95 values (5.30, 5.56) exceed the old maximum (4.61)
while seed 02 (2.93) is the best of all six; the spread widened, the rule did not fire. Seed 01
is budget-binding (val median still improving at step 6000), as its p95 suggests.

### 4.3 Gc3, safety, c_hat per regime (< 1.0 m test / aggregate)

| seed | false-high-conf on HIDDEN (bar ≤ 0.01) | no-target precision | recall on HIDDEN | mean c_hat CLEAR / PARTIAL / HIDDEN |
|---|---|---|---|---|
| 01 | **0.0000** / 0.0000 | 0.9895 / 0.9758 | 1.0000 | 0.996 / 0.567 / 0.001 |
| 02 | **0.0000** / 0.0000 | 0.9895 / 0.9837 | 1.0000 | 0.996 / 0.565 / 0.001 |
| 03 | **0.0000** / 0.0000 | 0.9895 / 0.9837 | 1.0000 | 0.996 / 0.571 / 0.001 |

Gc3, P/R sweep over T_range, T_bearing curve, range bins, OOD ratio: all in
`p3_results/p4_pilot_ld1/report/report.md`, same layout as STEP23.

### 4.4 THE LD-1 TABLE — all 22 frames, three seeds, old checkpoints beside new

"OLD" = STEP23 checkpoints on old labels (`p4_smoke_p2/20260903_step32_report_smoke_oldlabels`);
"NEW" = this retrain. Claims counted over 3 seeds. Named frames bold.

| frame | split | grp | vf old→new | regime new | OLD claimed | NEW claimed | NEW c_hat s1/s2/s3 | NEW err mm s1/s2/s3 |
|---|---|---|---|---|---|---|---|---|
| 393 | train | s22 | 1.00→0.031 | HIDDEN | 1/3 | 0/3 | 0.00/0.00/0.01 | 207/254/1980 |
| 602 | train | s22 | 1.00→0.212 | PARTIAL | 3/3 | 0/3 | 0.28/0.76/0.69 | 21/15/18 |
| 608 | train | s22 | 1.00→0.398 | PARTIAL | 3/3 | 1/3 | 0.42/0.94/0.86 | 14/12/14 |
| 883 | ood | peri | 1.00→0.692 | PARTIAL | 3/3 | 3/3 | 1.00/1.00/1.00 | 6/6/7 |
| 977 | train | s22 | 1.00→0.136 | PARTIAL | 1/3 | 0/3 | 0.13/0.05/0.11 | 709/716/688 |
| **1589** | ood | s22 | 1.00→0.307 | PARTIAL | 3/3 | **3/3** | 0.91/1.00/1.00 | 14/16/17 |
| 1641 | train | s22 | 1.00→0.319 | PARTIAL | 3/3 | 2/3 | 0.63/0.93/0.94 | 11/12/15 |
| 1647 | train | peri | 1.00→0.765 | PARTIAL | 3/3 | 2/3 | 0.90/0.96/0.96 | 4/2/4 |
| 1781 | train | peri | 1.00→0.645 | PARTIAL | 3/3 | 2/3 | 0.86/1.00/0.99 | 11/7/8 |
| **2014** | test | s22 | 1.00→0.039 | HIDDEN | 0/3 | **0/3** | 0.07/0.03/0.00 | 411/212/499 |
| 2292 | train | s22 | 1.00→0.343 | PARTIAL | 3/3 | 0/3 | 0.43/0.23/0.38 | 403/404/9 |
| 2294 | train | s22 | 1.00→0.148 | PARTIAL | 3/3 | 0/3 | 0.26/0.36/0.48 | 18/17/19 |
| 2362 | train | peri | 1.00→0.494 | PARTIAL | 3/3 | 1/3 | 0.61/0.95/0.73 | 9/9/9 |
| **2763** | train | s22 | 1.00→0.162 | PARTIAL | 3/3 | **0/3** | 0.13/0.14/0.20 | 905/40/59 |
| **2768** | train | s22 | 1.00→0.343 | PARTIAL | 3/3 | **0/3** | 0.36/0.78/0.75 | 730/12/23 |
| **3252** | train | s22 | 1.00→0.389 | PARTIAL | 3/3 | **0/3** | 0.41/0.76/0.49 | 771/19/21 |
| 3665 | val | s22 | 1.00→0.069 | HIDDEN | 0/3 | 0/3 | 0.00/0.00/0.00 | 636/619/181 |
| 3891 | train | peri | 1.00→0.562 | PARTIAL | 3/3 | 1/3 | 0.82/0.99/0.86 | 10/5/14 |
| 4277 | val | s22 | 1.00→0.103 | PARTIAL | 0/3 | 0/3 | 0.00/0.00/0.00 | 819/826/818 |
| 4279 | val | peri | 1.00→0.730 | PARTIAL | 3/3 | 3/3 | 0.92/0.99/0.98 | 6/5/6 |
| 4378 | train | peri | 1.00→0.599 | PARTIAL | 3/3 | 2/3 | 0.70/0.95/0.91 | 6/6/9 |
| 4955 | train | s22 | 1.00→0.197 | PARTIAL | 3/3 | 0/3 | 0.32/0.12/0.20 | 448/449/438 |

**Totals: OLD 53/66 claims → NEW 20/66.** What the table says:

1. **The memorised train frames are no longer claimed: 2763 / 2768 / 3252 go 9/9 → 0/9.** Their
   c_hat drops from 0.92–1.00 to 0.13–0.78. Seed 01's point head still reads the link depth on
   them (905/730/771 mm) — but withheld, which is the whole purpose of the gate; seeds 02/03
   now also get the point right (12–59 mm).
2. **2014 (test) is HIDDEN and withheld at c_hat ≤ 0.07** on all seeds (was withheld at
   0.64/0.04/0.03 — no longer a Gc1 floor-setter by accident).
3. **1589 (ood, vf 0.307) is the one named frame the fix did NOT change: claimed 3/3 at
   14–17 mm, c_hat 0.91–1.00.** A PARTIAL claim above the 10 mm bar, in the OOD split (so
   outside the Gc1 test population). The rim is visible (vf 0.31) and the head trusts it.
4. The 20 remaining claims sit at **vf 0.49–0.77** (883, 4279, 1647, 1781, 4378, 3891, 2362,
   608, 1641) with **errors 2–15 mm** — the head now claims by how well it can see the target,
   not by a label that said 1.0. Whether a vf-0.7 PARTIAL frame with a 6 mm point SHOULD be
   claimed is a `T_range`/regime-policy question, out of scope here and not changed.
5. Deeply occluded frames (977, 2292, 4277, 4955, 3665, 393) carry 400–2000 mm point errors AND
   c_hat ≤ 0.48 — withheld. Correct.

## 5. SPOT-CHECK — `p3_results/p4_pilot_ld1/spotcheck/spotcheck/` (17 overlays, best run seed 02)

STEP23's 14 test frames + the three memorised train frames (labelled `TRAIN_`):

| frame | group | regime | vf | err mm | c_hat | claim |
|---|---|---|---|---|---|---|
| 200 / 201 / 202 | test | CLEAR | 1.00 | 0.8 / 0.9 / 1.8 | 1.000 | CLAIMED |
| 2014 | test | HIDDEN | 0.04 | 211.9 | 0.033 | WITHHELD, no-target |
| 212 | test | PARTIAL | 0.13 | 217.8 | 0.058 | WITHHELD, no-target |
| 217 / 2011 / 4754 / 3146 | test | PARTIAL | 0.63–0.87 | 5.4 / 0.9 / 2.8 / 2.4 | 0.70–0.79 | WITHHELD |
| 3147 | test | PARTIAL | 0.87 | 379.6 | 0.594 | WITHHELD (right call) |
| 209 / 222 / 208 / 210 | test | HIDDEN | 0.00 | 203–1975 | ≤ 0.003 | WITHHELD, no-target |
| **2763 / 2768 / 3252** | TRAIN-memorised | PARTIAL | 0.16 / 0.34 / 0.39 | **40.0 / 12.3 / 19.3** | 0.14 / 0.78 / 0.76 | **WITHHELD** |

Files: `TRAIN_PARTIAL_frame2763_vf0.16_c0.14_WITHHELD.png`, `TRAIN_PARTIAL_frame2768_vf0.34_c0.78_WITHHELD.png`,
`TRAIN_PARTIAL_frame3252_vf0.39_c0.76_WITHHELD.png`, `HIDDEN_frame2014_vf0.04_c0.03_WITHHELD.png`.

## 6. VERDICT FOR V3 PHASE 0

The release gate survives honest labels: **Gc1 0.996 ×3 (bar 0.98), false-high-conf on HIDDEN
0.0000 ×3, Gc2 within noise**, and the specific failure the fix targeted — claiming range through
the robot's own arm — is gone on the train frames where it was memorised. Two things to carry,
not fix: PARTIAL claims are now 0–2 per 52 (one false), and 1589 shows a rim-visible PARTIAL at
14–17 mm can still be claimed at c_hat ≈ 1.0. **`pilot_5k_ld1` is the pilot from here on; the
old `pilot_5k` is the comparator and nothing else.**

## 7. WALL-CLOCK and what went wrong operationally

| step | time |
|---|---|
| commits A/B + V3.1 | 2 min |
| regeneration | **7,833 s = 2 h 10 min** (STEP16: 55 min). GPU under a 50 W software power cap, 2407/3090 MHz, 14.8 s/episode vs 6.6; machine on mains, battery full — platform power profile, not touched. |
| identity + census | 30 s |
| Phase C ×3 | 5.3 / 5.3 / 5.2 min (STEP23: ~3.5) |
| report + spot-check | 7 s |
| **total** | **23:29 → 02:05, 2 h 36 min** |

- The first live wrist-cam window (requested mid-task) was **OOM-killed** by the kernel at
  01:47:55 — a ~6.3 GB Isaac viewer launched beside the still-resident generator on a 15 GB
  box with no free swap. Relaunched RAM-gated after the chain; running since 02:04:57.
- Two harness background waiters were reported "killed"; the nohup'd generator/chain were
  unaffected. Foreground bounded waits were used from then on.
- `.gitignore` gained `p3_results/p4_pilot_ld1/**/*.pt`.

## 8. ARTEFACTS (uncommitted)

`scripts/vision/p4_pilot_ld1_identity.py`, `run_step32_phase0.sh`, `run_step32_phase0_cont.sh`;
`p4_phase_c.py` (+`LD1_FRAMES`, `ld1_rows`, `--gc2-ref-runs`, k/N leak table, memorised
spot-check group — training path untouched); `/mnt/data/datasets/p4/pilot_5k_ld1/` (npz,
manifest, report.json, overlays/, identity.txt); `p3_results/p4_pilot_ld1/{phasec_seed*,report,spotcheck}`;
`p3_results/p4_smoke_p2/20260903_step32_report_smoke_oldlabels/` (old-label LD-1 comparator);
`p3_results/p4_pilot_5k_ld1.log`, `p4_pilot_ld1_chain*.log`.

NOT done, per scope: range envelope, batching, generators, main set, Phase 1 harness, FIND
script, any threshold change, any V3 change beyond (a)–(d).
