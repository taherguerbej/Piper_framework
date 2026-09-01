# C2 — calibration target decision: single ArUco vs ChArUco

**Status: recommendation, awaiting approval. Nothing implemented.**
Date 2026-08-18. Scope: the hand-eye calibration target only. No change proposed to
`ZED_OPTICAL_OFFSET_POS/QUAT`, `geometry.py`, v3, the policy observation, A2, B, or the
hand-eye solver math.

---

## 1. Recommendation

**Keep the single `DICT_4X4_50` marker. Do not adopt ChArUco now.** Print it **larger —
150 mm rather than 100 mm** — which is the one change that measurably helps, costs one
sheet of A4, and touches no code.

This is not "ChArUco is worse". Where the pixels exist, ChArUco is better, and the
measurements below confirm the textbook claim. The finding is that **this rig does not have
the pixels**, and the axis where ChArUco wins is already ~40x inside the error budget while
the axis where it loses is capture feasibility.

Revisit if — and only if — the publish resolution goes to 960x540 (see §9).

---

## 2. Evidence

Two experiments, both run against the repo's own code:
`scratchpad/c2_target_bench.py` (per-frame) and `c2_handeye_endtoend.py` (whole chain,
through `calibration.solve_hand_eye`). The ArUco arm uses `perception.synthetic` +
`perception.detector` unmodified, so it describes the code that would actually run. The
ChArUco arm renders through the same planar-homography trick and detects with the modern
`CharucoDetector` API. Both run under **cv2 4.8.1 (the Jetson's version)** and 4.11 (the
venv); the ordering is identical in both, so nothing here is a detector-version artifact.

Intrinsics used are the only live-rig record that exists: `fx = fy = 183.23`, `cx = 240.9`,
`cy = 139.4` at 480x270 (`CLAUDE_CODE_TERMINAL_2026-07-09.md:107-115`), plus the same lens
at 2x publish. Renders carry 0.8 px blur and sigma=2 sensor noise.

### 2.1 At the resolution that actually exists, ChArUco does not detect

Per-frame, 480x270, cv2 4.8.1, distances 0.20–0.60 m x tilts 10/25/40 deg:

| target | detect % | rot median | rot p90 (worst cell) | pose flips |
|---|---|---|---|---|
| **aruco single 150 mm** | **100** | 0.528 deg | 6.13 deg | **0.0 %** |
| aruco single 100 mm | 100 | 0.793 deg | 12.73 deg | 2.1 % |
| charuco 7x5, 30 mm sq (210x150) | **42** | 0.471 deg | 8.43 deg | 2.4 % |
| charuco 5x3, 45 mm sq (225x135) | **52** | 0.602 deg | 16.69 deg | 1.6 % |
| charuco 6x4, 25 mm sq (150x100) | **23** | 0.419 deg | 24.04 deg | 25.0 % |

The detection column is not noise — it is a cliff, by distance:

```
charuco 7x5 @ 480x270      0.20 m: 100 %  (24 corners)
                           0.30 m:  92/83/29 %  (11, 10, 7 corners)
                           0.45 m:   0 %
                           0.60 m:   0 %
aruco 150 mm @ 480x270     every distance 0.20-0.60 m: 100 %, 0 flips
```

**Mechanism.** A ChArUco board must decode each embedded marker *independently*. The budget
per marker is `fx * marker_m / Z / 6` pixels per bit-cell (a 4x4 code plus its one-cell
border is 6 cells wide). At 0.45 m a 30 mm square (21.6 mm marker) gives **1.5 px/cell** —
undecodable. A single marker spends the entire target on one code, so at the same distance
a 150 mm marker still spans ~103 px. **ChArUco's advantage is corner count; its cost is
that it fragments a fixed pixel budget, and this camera's budget is already tiny** — 110 deg
FOV at 480 px wide.

### 2.2 End to end, the target choice is worth 1–3 mm on a 20 mm budget

The deliverable is the solved `T_link6_cam`, not per-frame pose. 12 poses/session, `park`,
60 sessions per cell, error vs synthetic ground truth. Budget is `|bias| <= 2 cm/axis`
(`Perception_Framework_Design.md:14`).

**480x270, close board-fixed protocol (Z 0.18–0.28 m)** — the geometry
`pose_set_quality` itself advocates (`calibration.py:105-113`: rotate the wrist about a
fixed board, do not translate across the workspace):

| target | median | p90 | **max** | over budget |
|---|---|---|---|---|
| **aruco 150 mm** | 0.89 mm | 1.90 | **3.00** | 0.0 % |
| aruco 100 mm | 1.38 mm | 2.41 | 3.67 | 0.0 % |
| charuco 7x5 | 1.22 mm | 2.17 | **44.96** | 1.7 % |
| charuco 5x3 | 0.76 mm | 1.33 | 2.31 | 0.0 % |

**480x270, mixed range (Z 0.20–0.50 m)**:

| target | median | p90 | **max** | over budget |
|---|---|---|---|---|
| **aruco 150 mm** | 2.50 mm | 4.43 | **7.64** | 0.0 % |
| aruco 100 mm | 3.07 mm | 5.53 | 6.76 | 0.0 % |
| charuco 7x5 | 2.71 mm | 7.12 | 21.92 | 1.7 % |
| charuco 5x3 | 3.57 mm | 10.72 | **63.16** | 6.7 % |

Every option's *median* is an order of magnitude inside budget. The column that separates
them is **max**: the single marker never produced a catastrophic session in any
configuration tested; both boards did.

### 2.3 ChArUco's failure mode is gateable — by a gate that does not exist

The 44.96 mm session comes from a partial board contributing few, clustered corners. Raising
the corner floor fixes it:

```
charuco 7x5 @480, close protocol:  min_corners=6  -> max 44.96 mm, 1.7 % over budget
                                   min_corners=12 -> max  4.05 mm, 0 % over
                                   min_corners=16 -> max  3.08 mm, 0 % over
```

The gate the code *does* have — `try_capture`'s `reproj_max_px <= 1.0`
(`collect_handeye.py:238-241`) — is blind to it: those bad poses reproject at ~0.2–0.3 px,
because a small cluster of corners fits a wrong pose beautifully. So ChArUco is safe **only
with new gating code**, and its natural advantage (works partially occluded) is exactly what
produces the failure.

### 2.4 Where ChArUco genuinely wins, and why it does not decide this

At 960x540, close protocol: charuco 7x5 solves to **0.25 mm median / 0.55 mm max** vs the
150 mm marker's 0.47 / 1.23. Per-frame at 0.20 m it is 2–4x better in rotation (0.12–0.22
deg vs 0.19–0.49) with a ~5x tighter tail. That is real, and it is the textbook result.

It does not decide this because both numbers are ~40x inside a 20 mm budget after 12 poses
average through AX=XB, and because it only appears at a resolution the rig does not
currently publish. **Doubling publish resolution buys more than switching target; switching
target without doubling resolution is a downgrade.**

### 2.5 Neither target touches the open intrinsics defect

A planar target's reprojection error cannot see a focal-length error — the wrong `f` is
absorbed exactly by the recovered pose. Measured, with `fx` inflated by the documented 5.8 %:

| target | reprojection (gate is 1.00 px) | range error |
|---|---|---|
| aruco 150 mm | 0.394 px | **+5.61 %** |
| charuco 7x5 | 0.245 px | **+5.33 %** |

Both sail through every gate `collect_handeye` has while being 5 % wrong in range. **The
target decision is independent of, and cannot substitute for, settling §3.1**
(`CAMERA_STATUS_REVIEW_2026-08-18.md:156`). The ordering — intrinsics first — stands
unchanged.

### 2.6 Two side-findings, neither part of this decision

- **The perception tests validate a regime the rig does not have.** `test_detector.py:9`
  and `test_estimator_quality.py:32` use `fx = 2200` at 1920x1080; the dry run uses
  `fx = 700` at 960x540 (`collect_handeye.py:720`). The rig publishes `fx = 183.23` at
  480x270 — **12x lower focal length**. A 90 mm marker spans 283 px in the tests and 23.6 px
  on the rig. Nothing in the suite would have revealed that ChArUco is undetectable here.
  Worth one test at rig intrinsics regardless of which target is chosen (§7).
- **A small distance-dependent scale bias in the synthetic loop**: measured range bias
  0.00 % at 0.4 m, +0.14 % at 0.7 m, +0.25 % at 1.0 m (n=120 each, sem <= 0.03 %).
  `synthetic.py:68-73` maps the marker's physical corner to a pixel *centre*
  (`border_px + m - 1`) where it should be a pixel *edge*, which predicts a constant
  +0.167 %; the distance dependence says that off-by-one is real in the code but not the
  dominant term. Test-harness only, no deployment impact. Backlog, not C2.

---

## 3. What would have to change (if ChArUco were adopted anyway)

| # | change | file | why it is not free |
|---|---|---|---|
| 1 | board renderer for the dry run and tests | `perception/synthetic.py` | ~60 lines; the board's object frame is **not** the plate frame — OpenCV's `CharucoBoard` origin is the opposite corner with y up (`Rx(180)` + translate by board height). Getting this wrong is silent: it produced a 100 mm / 175 deg error that still detected 15 corners and reprojected at 0.156 px. |
| 2 | calibration-only board detector | new module, e.g. `perception/board_detector.py` | must **not** reuse `DetectionResult` — see §4 |
| 3 | corner-count gate | `collect_handeye.try_capture` | §2.3; without it the board is *less* safe than the marker |
| 4 | injection point for the detector | `collect_handeye.try_capture:238` | currently calls `detector.detect_marker` directly |
| 5 | `--target` / board-spec CLI + provenance keys | `collect_handeye._capture_provenance` | rows, cols, square, marker length and dictionary must land in the `.npz`, or a capture is not re-solvable — `--solve-from` would have no way to know what was photographed |
| 6 | dry-run parity | `collect_handeye.run_dry_run` | the whole accept/reject/solve proof is marker-shaped today |
| 7 | tests | new | §7 |

**API portability is fine, and this was checked, not assumed:** `CharucoBoard`,
`CharucoDetector`, `matchImagePoints` and `generateImage` all exist identically on cv2
**4.8.1** (Jetson) and **4.11** (venv). The *legacy* helpers do not —
`interpolateCornersCharuco` and `estimatePoseCharucoBoard` are **gone in 4.11** while
present in 4.8.1, so any implementation must use the modern classes or it will work on the
rig and fail in the test suite.

For the **recommended** path the table is empty: nothing changes in code.

---

## 4. Does this affect deployment perception?

**No — and the cleanest reason is a type signature, not a policy.**

- The calibration target and the deployment target marker are physically and logically
  separate objects. `estimator.py` never sees the calibration board.
- A board detector **cannot** implement the deployment contract even if someone wanted it
  to: `DetectionResult` (`detector.py:18-25`) is single-marker shaped — one `marker_id`, a
  `(4,2)` corner array — and `estimator.py:135` consumes `center_px` for the depth
  back-projection route. A ChArUco board has no single centre marker to back-project. So a
  calibration detector must be an **additional** function, never a swap of `detect_marker`.
- The call site the calibration path actually uses touches only two fields —
  `det.T_cam_marker` and `det.reprojection_error_px` (`collect_handeye.py:238-242`). That is
  a clean seam: a board detector can satisfy it without impersonating a marker detection.

**One real risk, present today and worth recording either way:** `detect_marker` takes
`corners[0]` / `ids[0]` — **the first marker found, with no ID filter**
(`detector.py:79-80`). If a calibration target built on `DICT_4X4_50` is ever in frame while
the estimator runs (a bench-validation session, say), the estimator can lock onto it. Keep
the calibration marker's ID distinct from the deployment target's, and prefer a different
dictionary for any future board. An ID filter is a separate small hardening item, not C2.

---

## 5. Is a printed board required?

**No board.** A **single 150 mm `DICT_4X4_50` marker** on rigid flat stock (foam board or
laminate on ply — paper taped to a table is not flat, and every mm of bow is a rotation
error the solve will bank as a mount).

Two things must be true of the print:

1. **The side length must be physically measured to ~0.5 mm and passed as `--marker-size`.**
   A mis-measured side is a pure scale error on every `T_cam_marker` translation — the same
   failure class as §2.5 and equally invisible to the reprojection gate. `marker_size_m` is
   already persisted in the capture provenance (`collect_handeye._capture_provenance`), so
   record the *measured* value, not the nominal one.
2. **A quiet zone of at least one marker-cell width** of white around it — the repo's own
   renderer models this deliberately (`synthetic.py:42-48`, added because its absence made
   PnP noticeably noisier).

150 mm fits on A4 with margins. If only the existing 100 mm marker is available the session
is still viable (0 % over budget in §2.2) — it just runs with ~1.5x the spread and a 2.1 %
per-frame flip rate instead of 0 %.

---

## 6. Minimal implementation plan

**Code changes: none.** That is the point of the recommendation.

1. Print a 150 mm `DICT_4X4_50` marker, ID distinct from the deployment target's, on rigid
   flat stock, with a >= 1 cell white quiet zone.
2. Measure the printed side with calipers; record it.
3. Settle §3.1 intrinsics first (`live_detect_test.py`, `implied_fx` at 2–3 distances) —
   §2.5 shows the target cannot compensate for it.
4. Capture with `--marker-size <measured>`, following the protocol `pose_set_quality`
   already advocates: **rotate the wrist about the fixed marker at ~0.20–0.30 m**, do not
   translate across the workspace. §2.2 shows the close protocol is ~3x better than mixed
   range for the same target.
5. If the resolution trigger in §9 fires later, ChArUco becomes a bounded follow-up sprint
   with §3's table as its scope.

---

## 7. Tests required

For the recommendation, one test is worth adding and it is **target-independent**:

1. **A rig-intrinsics detection test.** Render + detect at `fx = 183.23`, 480x270, marker
   0.15 m, across 0.20–0.60 m and 10–40 deg tilt; assert 100 % detection and no pose flip
   (rot error < 10 deg). This is the regime §2.6 shows the suite never exercises, and it is
   the test that would have caught the ChArUco cliff before anyone printed a board.
2. Optional, cheap: assert `--marker-size` is carried into the `.npz` provenance and that
   `--solve-from` re-solves with it (guards the §5 scale-error path).

If ChArUco is chosen instead, the test set is materially larger: board-frame model
(the `Rx(180)`+height correction, validated to < 0.5 mm / 0.12 deg or the frame is wrong),
renderer round-trip, corner-count gate behaviour at the boundary, detection-vs-distance
floor at rig intrinsics, provenance round-trip for the board spec, and the whole set run
under **both** cv2 4.8.1 and 4.11 because of the legacy-API divergence in §3.

---

## 8. Honest limits of this evidence

- Everything is **synthetic**: no rolling shutter, no print imperfection, no board bow, no
  motion blur, no lighting gradient. Absolute numbers are optimistic for **both** targets.
- Real-world noise generally favours ChArUco (more corners average more noise), so the
  quality gap at 960x540 may be *understated*. The detection cliff at 480x270 runs the other
  way: real frames are blurrier than 0.8 px, so ChArUco's real detection rate there would be
  **worse**, not better. Neither correction changes the recommendation.
- 60 sessions per cell; the "max" column is a 60-sample extreme, not a bound.
- The ChArUco arm is my renderer, not the repo's. It is validated against the board's own
  detector to 0.21 mm / 0.05 deg at reference poses, and the pixel-edge convention error it
  surfaced (1.28 mm -> 0.20 mm) is fixed in it.

---

## 9. The trigger to revisit

Adopt ChArUco when **all three** hold:

1. publish resolution is >= 960x540 with `camera_info` validated (§3.1 closed), **and**
2. the capture protocol is confirmed close-range (<= 0.30 m), **and**
3. the acceptance budget tightens below ~5 mm, where 0.25 vs 0.47 mm median starts to matter.

Until then the single marker is the better instrument for this camera, and the pixels are
better spent on resolution than on corners.
