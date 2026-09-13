# STEP74 — the nine Phase A cells ran: the student frame is NOT adopted (A4), the k1_mixed A/A band is ±2.91 pp on zero flips (A2), and the random driver scores below the circle (A5)

**2026-09-13 (rev 2, same day: the G1 statement corrected, §7), `dev/hw-mainset`, on `3781c0232` + the uncommitted STEP73 files + three new scoring scripts.** Executes
`PREREG_phaseA_cells_2026-09-13.md` as written; no bar was moved after a cell ran. Ten Isaac launches (no-op gate,
3 A4, 3 A2 + one dead relaunch, 3 A5), one process at a time, N = 128, 47–102 s each. **Nothing committed.**

The previous session launched the no-op gate, the three A4 cells and the A4 bars, then the first A2 repeat died
13 s in at the strata line when that session ended (no traceback; the log stops mid-warning). This session
re-ran the no-op gate read-out, relaunched A2 from scratch, ran A5, and scored everything.

---

## 0. The verdict in one table

| item | pre-registered rule | result | verdict |
|---|---|---|---|
| no-op gate | every array and scalar of the sweep reference identical after the STEP73 edits | `stage0_noop_gate.py`: **PASS** — every array and scalar identical; 7 new arrays are additive | edits are no-op on the sweep path |
| A1 acceptance | first `--log-obs-v1` cell: live-loop equivalence PASS, `stop_run_mismatch == 0`, `stop_run_checked == True` | **PASS on all 4 cells checked** (a4 circle × 3, a2 rep1): `obs_v1.npz present: live-loop equivalence PASS`, mismatches 0, checked True, 361 × 128 × 17 rows | `RL_AP_OBS_SPEC_V1` accepted |
| A4 bar 1 | LIVE driving rows, angle(true, student) p95 ≤ 6.0° | p95 **22.9 / 12.2 / 36.2°** (seeds 12345/6/7); p50 0.65–0.82° | **FAIL** |
| A4 bar 4 | paired correct-stop@300 student − true, Tango lower limit > −3 pp | −2.87 pp, Tango **[−5.78, −0.23]**, S-only 8 / T-only 19; true-CLEAR −3.65 pp [−6.63, −1.01] | **FAIL** |
| A4 | adopt iff bar 1 AND bar 4 | **DO NOT ADOPT the student frame.** A2 and A5 ran under the TRUE frame; the privileged-pointing caveat stays | — |
| A2 | three pairwise Tango intervals on correct-stop@300, never pooled; flip-prob upper bound if 0 flips | **0 discordant scenes on every pair** (both endpoints, all 3 pre-registered pairs and the 3 supplementary pairs vs the 09-09 base cell): each Tango interval **[−2.914, +2.914] pp**, per-scene flip probability ≤ **2.313 %** (exact one-sided 95 %) | band = ±2.91 pp on k1_mixed, same as k1_direct |
| A5 | random-direction vs circle and memory, same seeds, true frame; pre-declared expectation: at or below the circle | random − circle **−4.69 pp [−8.58, −0.97]**, exact p 0.020; random − memory **−12.2 pp [−16.6, −8.2]**; random − oracle −10.2 pp [−14.5, −6.1]; all outside the A/A band | expectation held; the ordering memory > oracle ≈ circle > random stands |

Nothing here changes G1 as the plan fixed it: RL must beat BOTH undirected comparators, the circle AND the random-direction driver, each on its own Tango interval; memory and oracle are privileged reference rows, never gates. (Rev 1 of this handoff wrote "BOTH memory and the circle" here — wrong, corrected; §7.)

---

## 1. No-op gate and the dead A2 launch

- `p3_results/phaseA/noop_check` (sweep reference flags, seed 12345, 80 s) vs `p3_results/ap31/radial/bitid_default_seed12345`:
  PASS, every reference array and scalar identical. New arrays in `per_env.npz` (`cbf_env`, `inter_all_min`,
  `inter_arm_min`, `q_right`, `q_right_cmd`, `root_pose`, `tau_right`) are additive.
- The gate covers the SWEEP path only. The AP2 path has no bit-reproducibility gate (ap2 cells are not bit-reproducible,
  memory note), so the STEP73 AP2-path edits rest on the diff review plus the A2 read-out below (§3.2: the base cell from
  2026-09-09, pre-edit code, sits inside the same churn envelope as the three post-edit repeats; the one 150-step
  first-stop move between them is a one-frame `vf_hat` churn at the 1.036 gate, traced in §3.2).
- `a2_aa/memory_seed12345_rep1` from the previous session: 538 KB log ending at `[strata]` 13 s in, no traceback,
  no `ap1_osc.json`; killed with the session. Directory removed and relaunched; the launcher's SKIP rule keys on
  `ap1_osc.json`, so a dead cell is never mistaken for a finished one.

## 2. A4 — the deployable tangent frame, rejected (`p3_results/phaseA/A4/REPORT.md`, `summary.json`)

Per-seed frozen-scorer totals (correct-stop@300 / true-CLEAR@300 / false stops / timeouts):

| seed | student frame | true frame |
|---|---|---|
| 12345 | 40 / 61 / 9 / 79 | 43 / 63 / 9 / 76 |
| 12346 | 49 / 70 / 7 / 72 | 56 / 75 / 10 / 62 |
| 12347 | 49 / 65 / 16 / 63 | 50 / 72 / 17 / 61 |
| sum | 138 / 196 | 149 / 210 |

Bars 2–3 (reported, not gated): displacement median 0.57–0.63 mm both frames; `cbf_env` mean +0.016 to +0.024 under
the student frame; wall ratio +0.012 to +0.026; `n_walls` −0.014 to +0.002. The student frame moves the arm the same
amount and hits the constraints marginally more.

### 2.1 Where the bar-1 tail comes from (diagnostic, not a bar)

"Driving row" is the pre-registered `amp > 0` row (the driver is commanding; post-stop hold rows excluded). Under that
filter LIVE p95 is 12–36°. **If the post-stop rows were included, LIVE p95 would read 3.4–4.7° and bar 1 would PASS** —
the verdict depends on the pre-registered row set, which is the right one (the stop rows are the well-localised ones).

On the driving LIVE rows with angle > 6° (5.6–7.8 % of LIVE driving rows per seed):

| restriction on LIVE driving rows | share of LIVE rows kept | p95 after restriction | share of the > 6° rows removed |
|---|---|---|---|
| `point_err_mm ≤ 20` | 0.80–0.81 | 2.2–2.7° | **1.00** |
| `vf_hat ≥ 0.6` | 0.59–0.66 | 1.8–2.2° | 0.93–0.99 |
| `c_hat ≥ 0.5` | 0.74–0.77 | 2.5–2.7° | 0.81–0.91 |
| `vf_hat ≥ 0.3` | 0.89–0.92 | 2.9–3.0° | 0.65–0.73 |

The > 6° rows are LIVE rows on which the student is confidently wrong: median point error 770–870 mm, `c_hat` median
0.22–0.30, `n_fp_hat` median 28–29 px (vs 133–145 on LIVE rows overall), `vf_hat` median 0.24–0.28 with 16–30 % NaN.
They concentrate in 27–35 envs per seed; the top ten envs hold 89–97 % of them. And the wrong ray feeds back: the
student-frame cells have MORE LIVE driving rows with point error > 200 mm than the true-frame cells (17.0–18.0 % vs
12.5–14.0 %) — driving along a wrong bearing keeps the view bad. That is the mechanism behind the −11 envs of bar 4.

**Reading.** The bar-1 FAIL is not a frame-composition error (p50 < 1°, and rows with point error ≤ 20 mm sit at
p95 2.2–2.7°); it is the adapter's LIVE gate admitting low-support estimates (~30 px) whose bearing is off by tens of
degrees. A deployable frame would need a support/confidence gate on the DIRECTION source, which is a new axis, not a
re-run — nothing in the pre-registration allows re-scoring A4 with a stricter LIVE test, and none was done.

## 3. A2 — the A/A on k1_mixed (`p3_results/phaseA/A2/REPORT.md`, `summary.json`; script `phasea_a2_aa.py`)

Three repeats of memory / seed 12345 under the STEP73 code, 88–89 s each, plus the pre-existing
`stage0b/k1_mixed/memory_seed12345` (2026-09-09, pre-edit code) as three supplementary pairs. Scene fingerprints
identical across all four (128 distinct scenes). The script reproduces STEP71 §4.1 on the k1_direct repeats exactly
(rep1 == rep2 in `vf`, 4 envs moved, env 94 by 154 steps, `p_cam` 38.7 mm) before it was pointed at the new cells.

### 3.1 Outcomes

Every run: 53 correct stops, 76 true-CLEAR, 69 stoppers. **Zero discordant scenes on all six pairs, both endpoints.**
Each pairwise Tango interval [−2.914, +2.914] pp on 128 scenes; flip probability per scene ≤ 2.313 %. No two runs
share `vf` bit-for-bit (STEP71's rep1 == rep2 non-exchangeability did not recur; the three repeats are distinct).

### 3.2 The churn underneath (why the zero is luck, as STEP71 §4.4 said)

| pair | ap2 arrays differ | max\|Δvf\| | max\|Δp_cam\| | `true_exit_step` same | envs first-stop moved | max move |
|---|---|---|---|---|---|---|
| rep1–rep2 | 21/32 | 0.198 | 127 mm | **no** | 3 | 5 |
| rep1–rep3 | 22/32 | 0.198 | 127 mm | no | 5 | 9 |
| rep2–rep3 | 20/32 | 0.165 | 20 mm | no | 4 | 9 |
| base–rep1/2/3 | 20–22/32 | 0.219 | 149 mm | no | 4 / 7 / 5 | 150 |

Unlike k1_direct, `true_exit_step` is NOT identical between repeats on k1_mixed — the churn reaches the exit step here.
Eight envs move their first stop across the four runs; all stay on the same side of the 0.90 bar. Of the 69 stoppers,
7 are within 0.01 of the bar and 19 within 0.02, against a maximum observed churn in vf-at-stop of 0.033 — the same
margin picture as STEP71 §4.4.

**Env 113 (base 51 → repeats 201).** Base and repeats are identical to three decimals through step 47 (vf, `vf_hat`,
`c_hat`, border, FK). At step 48 the base reads `vf_hat` 1.023 and both repeats 1.047 — one frame above the 1.036 upper
gate — so the base completes its 10-frame hold at 51 (true vf 0.938, correct) and the repeats' hold breaks and does not
complete until 201 (true vf 0.949, still correct). A 0.024 one-frame difference in the student's visibility estimate,
on a truly CLEAR frame, moved a correct stop by 150 steps. This is F1's `vf_hat_high` conjunct (STEP73 §3.1) seen from
the A/A side, and it is why the base-vs-repeat churn is larger than the repeat-vs-repeat churn: nothing here
distinguishes a code-state difference from renderer churn, and nothing needs to — the outcome did not flip.

### 3.3 What the band is for

Every later comparison on k1_mixed is read against ±2.914 pp / 3.73 envs per 128-scene pair. The A4 bar-4 loss
(−2.87 pp on 384 scenes, interval excluding 0) and the A5 losses (§4) are outside it; STEP69's oracle − D4 (−2.08 pp)
remains inside it.

## 4. A5 — the random-direction comparator (`p3_results/phaseA/A5/random_vs_{circle,memory,oracle}.md`; check `phasea_a5_check.py`)

Check PASS on all three cells: `phi_random` equals `random_heading_table(seed, 128, 360)` bit-for-bit; on every driving
row the logged unit direction equals (cos φ, sin φ) of the table entry to 1.1e-16; scene fingerprints equal the
true-frame circle and memory cells of the same seed, so the pairing is valid. Per-seed totals: 35 / 45 / 51 correct
stops (131 of 384), 56 / 60 / 63 true-CLEAR (179), false stops 16 / 11 / 9.

| comparison (384 scenes, true frame) | correct-stop@300 Δ pp | Tango 95 % | exact p | true-CLEAR@300 Δ pp | Tango 95 % |
|---|---|---|---|---|---|
| random − circle | **−4.69** | [−8.58, −0.97] | 0.020 | −8.07 | [−12.2, −4.2] |
| random − memory | **−12.2** | [−16.6, −8.2] | 1.3e-8 | −15.9 | [−20.4, −11.8] |
| random − oracle | −10.2 | [−14.5, −6.1] | 2.6e-6 | −14.1 | [−18.5, −9.9] |

Correct-stop@150: random − circle −3.1 pp [−6.4, −0.07], random − memory −4.4 pp [−7.8, −1.3]. The pre-declared
expectation (random at or below the circle) held; the ordering **memory > oracle ≈ circle > random** on this pool, with
random − circle the only gap whose interval touches the A/A band's edge. Nothing is re-chosen: the two GATES stay circle
and random (G1); memory and oracle stay reference rows. Random cells ran
47–67 s vs 88–89 s for memory (fewer wall evaluations, not a result).

## 5. Files

New, uncommitted: `scripts/rsl_rl/phasea_a2_aa.py` (A/A read-out, validated on k1_direct), `scripts/rsl_rl/phasea_a5_check.py`,
this handoff; `p3_results/phaseA/{noop_check, a4_student/circle_seed*, A4, a2_aa/memory_seed12345_rep{1,2,3}, A2,
a5_random/random_seed*, A5, scores/*}`; the two `launcher.log` files. `phasea_a4_bars.py` and `run_phasea_cells.sh`
were written by the previous session (untracked). Nothing in the frozen contract files, `rescore_ap_first_stop_v1.py`,
`stage0_obs_contract_test.py`, or any existing cell was touched. `p3_results/phaseA/scores/` holds the ad-hoc per-env
CSVs; cell directories were not written into.

## 6. Not done / open

- `a4adopt` (memory and oracle under the student frame) was not run — A4 did not adopt.
- No re-scoring of A4 under a stricter LIVE gate on the direction source (§2.1) — that is a new axis for the operator,
  not a re-run of this one.
- O1 (`FRAME_STACK` 4 vs 1), O3 (`--r-sum` for F2) and the F2 escalation remain the operator's (STEP73 §3.2).
- The 141 MB untracked `artifacts/` directory in the fork is still not gitignored (STEP73 §1); this session did not
  `git add` anything.
- Phase B pre-registration is not written; its inputs are STEP73 §3 plus §2.1, §3.2 and §4 here.

## 7. Retractions and corrections recorded

- **Mine, rev 1 of this handoff (§0 and the terminal summary): "G1: RL must beat BOTH memory and the circle"** — WRONG.
  `AP_PLAN_SHARPENED` §1/§4 fixes G1 as the two UNDIRECTED rows, circle AND random-direction; D4/memory and oracle are
  privileged reference rows and never gate. Corrected in rev 2 and in `PHASE_B_PREREG_2026-09-13.md` §0. One reading to guard against: an unfiltered recount of A4's bar 1 (all rows before
  step 300) gives LIVE p95 3.4–4.7°, i.e. PASS. That recount is wrong against the pre-registration (§2.1); the
  `amp > 0` filter in `phasea_a4_bars.py` is the declared one and the FAIL stands.

## 8. Reproduce

```
cd /mnt/data/isaac_so_arm101
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_noop_gate.py p3_results/ap31/radial/bitid_default_seed12345 p3_results/phaseA/noop_check
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_obs_v1_equivalence.py p3_results/phaseA/a4_student/circle_seed12345
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_a4_bars.py --margin 0.03
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_a2_aa.py
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_a5_check.py p3_results/phaseA/a5_random/random_seed1234{5,6,7}
for D in circle memory oracle; do env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_score_cells.py pair \
  --a p3_results/phaseA/a5_random/random_seed1234{5,6,7} --b p3_results/stage0b/k1_mixed/${D}_seed1234{5,6,7} --margin 0.03; done
# GPU (one at a time): scripts/rsl_rl/run_phasea_cells.sh {noop|a4|a2|a5}
```
