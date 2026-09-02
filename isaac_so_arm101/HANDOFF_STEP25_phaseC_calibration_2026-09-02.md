# STEP 25 — Phase C calibration: `c_hat` is well calibrated where it is dense, temperature scaling is not worth applying, and **the reliability diagram is structurally blind to LD-1**

Post-hoc only. Three saved Phase C checkpoints, no training, no new data, no threshold moved.
`correct` = 3-D error ≤ 10 mm, the same definition Gc1 uses. **Wall-clock 11.1 s**, GPU,
`scripts/vision/p4_calibration.py`, launch `p3_results/p4_smoke_p2/20260902_204046_phasecalib`.

---

## 1. HEADLINE

| seed | population | n | wrong | ECE | AUROC | T (val) | ECE after T | bins used | in outer 2 bins |
|---|---|---|---|---|---|---|---|---|---|
| 20260901 | POOLED | 403 | 127 | 0.0330 | 0.9985 | 1.3751 | 0.0341 | 10/10 | 86.1 % |
| 20260902 | POOLED | 403 | 129 | 0.0241 | 0.9971 | 0.8342 | 0.0224 | 10/10 | 86.4 % |
| 20260903 | POOLED | 403 | 130 | 0.0275 | 0.9941 | 0.8752 | 0.0289 | 10/10 | 85.6 % |
| 20260901 | NOMINAL-CLEAR | 257 | **1** | 0.0025 | 0.9961 | 1.7677 | 0.0057 | 4/10 | 98.4 % |
| 20260902 | NOMINAL-CLEAR | 257 | **1** | 0.0057 | 0.9961 | 0.5198 | 0.0017 | 5/10 | 98.4 % |
| 20260903 | NOMINAL-CLEAR | 257 | **3** | 0.0118 | 0.9843 | 0.5812 | 0.0114 | 5/10 | 98.4 % |

## 2. THE BIN OCCUPANCY IS THE FIRST FINDING, NOT A FOOTNOTE

**POOLED.** All ten bins are occupied, but **85.6–86.4 % of frames sit in the two outer bins**
— 92–95 in `[0.0, 0.1)` and 253 in `[0.9, 1.0)` in every seed. The middle eight bins share
55–58 frames, 1–14 each. Every per-bin number between 0.1 and 0.9 is therefore an estimate on
a handful of frames and should not be read as a curve.

Within that caveat one pattern **is** consistent across all three seeds: `[0.1, 0.6)` is
systematically **overconfident** — gaps +0.16 to +0.45, with empirical accuracy 0.00–0.45 where
`c_hat` says 0.17–0.55. `[0.6, 0.9)` is noisy in both directions on n = 1–13. And the top bin
is near-exact: |gap| ≤ 0.004 in every seed, 253 frames.

**NOMINAL-CLEAR: the population has almost no errors, so calibration inside it is not
measurable at pilot scale.** 253 of 257 frames are in `[0.9, 1.0)`, four to five bins are
occupied at all, and the whole population contains **1, 1 and 3 incorrect frames**. ECE 0.0025
and AUROC 0.9961 are computed against **one negative example**. That is one pairwise comparison,
not a discrimination measurement.

**So the question this population was designed to answer — does `c_hat` resolve anything WITHIN
clean frames — is not answered here, and cannot be at 5,000 frames.** The design reasoning
(pooled calibration would only measure trivial regime separation) is right; the pilot simply
does not contain enough clean-frame failures to test it. Answering it needs either the main set
or a harder clean population. Reporting AUROC 0.996 as if it settled the question would be the
wrong read of this table.

## 3. TEMPERATURE SCALING — measured, and NOT worth applying

Fitted on VAL only, by golden section on log T over a [0.01, 100] bracket, against the same
binary correct/incorrect label.

| population | T per seed | TEST ECE before → after |
|---|---|---|
| POOLED | 1.375 · 0.834 · 0.875 | 0.0330→0.0341 · 0.0241→0.0224 · 0.0275→0.0289 |
| NOMINAL-CLEAR | 1.768 · 0.520 · 0.581 | 0.0025→0.0057 · 0.0057→0.0017 · 0.0118→0.0114 |

**The fitted temperature straddles 1.0 and the sign of the correction is not stable across
seeds** — one seed wants the head flattened (T > 1), two want it sharpened (T < 1), on both
populations. ECE moves by ±0.002 and improves in only 3 of 6 fits. There is no consistent
miscalibration for a single scalar to remove. **Recommendation: do not apply it.** Nothing was
applied; `T_range` / `T_none` / `T_bearing` are untouched, as pinned.

**Retraction inside this task, recorded.** The first run reported `T = 20.0000` on all six fits
with post-scaling ECE blowing up to 0.35–0.38. That was a sign error in my NLL — I minimised
the log-likelihood instead of the negative log-likelihood, so the search railed at the bracket
end. The numbers in the table above are from the corrected objective. A guard is now in the
script (`_check_temperature_fit`): a perfectly calibrated synthetic set must return T ≈ 1 and a
3×-overconfident one T ≈ 3, asserted before any real fit runs. The railed values are withdrawn
in full.

## 4. THE LD-1 CROSS-REFERENCE — the finding that matters

| seed | in `[0.9,1.0)` | of those, WRONG | worst wrong | in `[0.0,0.1)` | middle |
|---|---|---|---|---|---|
| 20260901 | 12 / 15 | **11** | 913 mm | 2 | 1 (2014) |
| 20260902 | 10 / 15 | **10** | 913 mm | 4 | 1 (977) |
| 20260903 | 10 / 15 | **10** | 906 mm | 3 | 2 (393, 977) |

**Two thirds of the LD-1 frames sit in `[0.9, 1.0)` — the single best-calibrated bin in the
entire diagram, |gap| ≤ 0.004 — and essentially all of them are wrong, by up to 913 mm.**

They are invisible to the reliability diagram for a structural reason, not a statistical one:
11 of the 15 are **train** frames, and the diagram is built on **test**. A memorised label error
cannot appear in a held-out calibration curve, because the frames that carry it are by
construction not held out. **ECE on the nominal-CLEAR test population would not move if the head
memorised ten times as many LD-1 frames.** Calibration is not a detector for this failure mode
and must not be treated as one.

The one held-out LD-1 frame that *is* claimed makes the point at test scale: **1589 (ood) is
claimed at `c_hat` = 0.9999 in all three seeds with an error of 15.8–17.0 mm** — over the 10 mm
bar. It is 1 frame among the 253 in the top bin, which is exactly the +0.004 gap seed 20260903
shows there. **A single confident LD-1 leak is indistinguishable from rounding in the ECE.**

The other three held-out LD-1 frames are withheld hard and land in `[0.0, 0.1)` in every seed
(2014 at `c_hat` 0.034–0.041 in two seeds and 0.637 in one; 3665 at 0.009–0.016; 4277 at
0.000–0.031) — consistent with STEP23 §5's "3 of 4 held-out withheld", and the fourth is 1589.

### 4.1 The 7 further LD-1 frames from STEP24 are label-wrong but prediction-RIGHT

Carried through as a sensitivity, never swapped into the pinned population. All 7 sit in
`[0.9, 1.0)` at `c_hat` ≥ 0.9998 in every seed — but **6 or 7 of 7 are correct** (worst error
9.1–10.4 mm across seeds; 0 or 1 wrong, and then only marginally over the 10 mm bar).

That refines STEP24 §3.2's risk statement in a useful direction: peripheral self-occlusion
leaves the *centre* pixel on the target, so the position route still resolves and the confident
claim is not yet a false one. **The pilot's 22 LD-1 frames are not 22 units of risk — the 15
centre-occluded ones carry it, the 7 peripheral ones currently do not.** They still need the
label fixed (they teach `vf = 1.0` where the truth is 0.49–0.77), but they are not evidence of
additional false claims today.

## 5. WHAT THIS DOES AND DOES NOT LICENSE

1. **`c_hat` is well calibrated where it is dense.** Top bin |gap| ≤ 0.004 on 253 frames, three
   seeds. That is the region `T_range = 0.90` actually operates in, and it supports Gc1.
2. **The `[0.1, 0.6)` overconfidence is real but thin.** Consistent in sign across seeds on
   35–46 frames per seed. It sits below `T_none` and `T_range` both, so it costs nothing under
   OC-1 today; it would matter if a consumer ever read `c_hat` as a probability mid-range.
3. **Calibration does not, and structurally cannot, surveil LD-1.** Fix the label (STEP24), do
   not expect ECE to flag a regression.
4. **Nothing was applied.** No threshold, no checkpoint, no label changed in this task.

## 6. ARTEFACTS

- `scripts/vision/p4_calibration.py` — the analysis, self-checking on the temperature fit.
- `p3_results/p4_smoke_p2/20260902_204046_phasecalib/` — `config.json`, `report.md`,
  `summary.json` (full per-bin tables, both populations, three seeds, plus the LD-1 rows).

Uncommitted: this doc, `HANDOFF_STEP24_*`, `scripts/vision/p4_calibration.py`, the STEP24 fix
(`perception/synthetic.py`, `perception/tests/test_link_occlusion.py`,
`scripts/vision/p3_isaac_replication.py`) and this launch directory.
