# STEP 49 — AP-1c part B ran end to end. **B3 FAILS both of its pre-registrations** (tight 0.86–0.90 at A = 0 and 0.48–0.54 at A = 0.30 against 0.90; the range barrier lets 76–128 of 128 envs below 0.95 r0 in every cell, by 0.7–2.6 mm median, 4–13 mm worst). **B4: the controller is not the axis** — the OSC hold and v5-S latch the same envs at the same 9 steps with overlapping error (1.6–2.2 mm), every non-latched env is leaf-occluded and withheld, CLEAR-only latch is 100 % within 40 steps in both rows. **(n) is NOT committed.** Student for AP work = STEP46 retrain + D1d, recorded here and in the adapter; sim-v1 byte-identical.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the sim-v1 student `phaseC_seed20260902_selected.pt`, `STUDENT_CKPT`, every sim-v1 spec, everything on `freeze/sim-v1`. Nothing committed. Read STEP48 first, then STEP47 §4–5.

---

## 0. Verdict

| item | answer | where |
|---|---|---|
| GPU | back after the UVM reload; CUDA True in every process this session. 26 Isaac rollouts, 1,872 s of rollout time, ~45 min of GPU wall | — |
| STEP48's barrier code | **had never run and could not have**: `R` (B,1) minus `R0.squeeze` (B,) broadcast to (B,B) at the first OSC step. Fixed (two lines), then smoked at 8 envs in both modes before the chain | §1 |
| B3 tight ≥ 0.90 at A ≤ 0.30 | **FAIL.** A = 0: 0.857–0.896; A = 0.20: 0.767–0.810; A = 0.30: 0.482–0.539; A = 0.45: 0.405–0.434. Steady-state, not a take-over transient: tight over the last 300 steps is lower than over the whole window in every cell, j4 sits on its 0.9-envelope bound 82–88 % of post-150 steps (free) | §2, §2.2 |
| B3 no env below 0.95 r0 | **FAIL in every cell.** Against the barrier's own r0: 76–89 / 128 envs at A = 0, 109–111 at 0.20, 126–128 at 0.30, 128 at 0.45, 112–120 locked. Shallow and sustained: median undershoot 0.7–2.6 mm, worst 4.0–13.0 mm, median 36–228 steps per env below the band. Barrier active on 29–57 % of steps | §2, §2.3 |
| B3 recovery at A = 0.30 | 0.500–0.643 (free), against the A = 0 cell's 0.292–0.444 — **non-overlapping, higher**. Against the locked control 0.417–0.607 — **overlaps**. **Not comparable to STEP46/47's K = 6 column** (0.476–0.609): the PARTIAL-start population is 22–28 envs per seed here against 42–46 at K = 6, and the leaves are different objects | §2.1 |
| B3 free vs locked at A = 0.30 | on tight, **locked is higher** (0.589–0.593 vs 0.482–0.539, non-overlap) — the reverse of STEP47 §4.2's pinned-box result; on recovery they overlap. Locked also loses the target from the cone on 1–3 % of steps and reaches 0.086 m inter-arm | §2.4 |
| barrier vs STEP47's gain, one axis | at A = 0 (same seeds, gains, box): tight **0.929–0.960 → 0.857–0.896**, drift p90 0.020–0.024 → 0.013–0.017, worst undershoot 7.4–10.1 → 8.1–8.4 mm, envs ever below 0.95: 10–12 → 76–89. At A ≥ 0.20 the barrier turns a few 26–31 mm excursions into many 4–13 mm ones and costs tight at 0.45. **It does not hold its own band, and its cost in tightness is not explained** | §2.3 |
| B4 as pre-registered | 128/128 within 40 steps: **FAIL as written** — 113/113/115 (v5-S) and 115/113/117 (OSC) of 128. Median error < 2 mm: **FAIL as written, marginally** — 1.64–2.03 / 1.75–2.19 mm. OSC overlaps v5-S on latch step and error: **PASS** | §3 |
| B4 read on the population the bar was written for | every non-latched env in both rows has vf < 0.90 during the window (leaf-occluded) and a claim fraction ≈ 0 — the student withheld, it did not mis-claim. **CLEAR-only: 96/89/100 of 96/89/100 (v5-S) and 97/93/104 of 97/93/104 (OSC), all within 40 steps, median 9.0, error median 1.60–1.98 / 1.68–2.06 mm.** False latches > 10 mm: 0/341 (v5-S), 1/345 (OSC, 12.6 mm, an occluded env); > 20 mm: 0 in both | §3.1 |
| the hold itself | the OSC keeps the converged arm tighter than v5-S does over the same 200 steps: tight 0.937–0.969 vs 0.814–0.846, drift p90 0.024–0.027 vs 0.038–0.039 — STEP47 §5's "holds better than it acquires", reproduced | §3 |
| **(n)** | **NOT committed.** Conditional on B3 and B4 passing; B3 fails two pre-registrations. The draft is in §5 unchanged so the wording is on record | §5 |
| adoption | **Student for AP work = STEP46 retrain + D1d (`student-gate-base-rd1d`), switch AND gate.** In code since STEP48 (`STUDENT_CKPT_RETRAINED`, two specs, `mask_aware`), used by every B4 row. `STUDENT_CKPT`, the sim-v1 specs and `mask_aware=False` are untouched. The strategy-doc line rides with (n); until then this handoff and the adapter docstrings are the record | §4 |
| raster | STEP48's "×4 is now affordable" prediction **held for 22 of 24 cells and failed for two** — not from a near target (min range 0.204 m) but because the **J6-locked** rollout puts the target outside the cone and behind the camera plane (z_min −0.09/−0.10 m), where the window hits its 4,992 px cap: 25 M elements for ONE pose, 1.4 GB, OOM at step ~600. Fixed by tiling a single over-budget pose — integer pixel counts, **exact** (CPU test: 41,285 footprint pixels counted identically, vf equal). Both cells re-run and are in the table | §6 |

---

## 1. Before the chain: a crash fix and a smoke

`ap1_osc.py --mode latch --controller osc` at 8 envs crashed at the first OSC step:
`RuntimeError: The size of tensor a (8) must match the size of tensor b (6)` — `h_bar = frac·R0.squeeze(-1) − (R − R0.squeeze(-1)).abs()` with `R` still (B,1). Every barrier cell of STEP48 §4 would have died there; nothing of the barrier had ever executed. Fix: `Rs, R0s = R.squeeze(-1), R0.squeeze(-1)`. After it, at 8 envs: latch-osc 6/8 in 9 steps, latch-v5s 6/8 in 9 steps, a 300-step A = 0.30 sweep cell with the range-tail fields populated. Then the chain as written (`run_ap1c_step48.sh`, unchanged).

## 2. B3 — the sweep, K = 3, ×4 on every cell, full 0.9 envelope, barrier 5 %

Comparator D1r2n128 static: in_view (1.000, 1.000), tight<15 (0.892, 0.909). 128 envs, 3 seeds, 1050 steps, control from step 90. Spans are min–max over seeds. `p3_results/ap1c/aggregate.md` is the machine copy.

| J6 | A | \|v_tan\| cmd | in_view | **tight<15** | vs cmp | drift p90 | v_tan real/cmd | radial share | CBF active | **barrier active** | **min r/r0** | max r/r0 | **envs < 0.95 r0 /seed** | worst undershoot | min / max range | inter-arm min | J6 range/env |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| free | 0 | 0 | 1.0000 | **0.857–0.896** | overlaps | 0.013–0.017 | — | 0.175–0.192 | 0.244–0.256 | 0.285–0.292 | **0.9180–0.9203** | 1.057–1.089 | 89/76/81 | 8.44 mm | 0.207 / 0.515 | 0.403–0.420 | 0.97–1.07 |
| free | 0.20 | 0.00933 | 1.0000 | **0.767–0.810** | DEGRADED | 0.018–0.020 | 0.915–0.959 | 0.093–0.102 | 0.351–0.378 | 0.437–0.458 | **0.9317–0.9345** | 1.037–1.094 | 111/111/109 | 4.70 mm | 0.205 / 0.515 | 0.391–0.404 | 1.69 |
| free | 0.30 | 0.01399 | 1.0000 | **0.482–0.539** | DEGRADED | 0.020–0.022 | 0.879–0.887 | 0.124–0.131 | 0.479–0.489 | 0.527–0.556 | **0.9251–0.9347** | 1.062–1.073 | 128/128/126 | 5.90 mm | 0.206 / 0.515 | 0.374–0.398 | 2.18–2.19 |
| free | 0.45 | 0.02098 | 0.998–1.000 | **0.405–0.434** | DEGRADED | 0.027–0.030 | 0.827–0.834 | 0.124–0.128 | 0.550–0.555 | 0.569–0.574 | **0.9216–0.9312** | 1.063–1.107 | 128/128/128 | 13.03 mm | 0.206 / 0.517 | 0.369–0.391 | 2.21–2.22 |
| locked | 0.30 | 0.01399 | 0.971–0.991 | **0.589–0.593** | DEGRADED | 0.020–0.022 | 0.926–0.938 | 0.109–0.110 | 0.456–0.459 | 0.536–0.538 | **0.9084–0.9213** | 1.052–1.075 | 112/114/120 | 9.92 mm | 0.204 / 0.516 | **0.086**–0.243 | 0.07–0.08 |

`min r/r0` and the env counts are against the barrier's OWN r0 (the range at the state the OSC saw at take-over, `range_m[ctrl_start−1]`); `ap1_osc.json`'s `min_range_over_r0` uses the range after the first control step and reads 0.005–0.01 higher — both fail. Raster window max: 151 / 196 / 221 / 399 px in the free rows, **4,992 px** (the cap) in the locked rows.

### 2.1 Recovery — the A = 0 cell and the locked control are the comparators

| J6 | A | vf mean | PARTIAL at start (n/seed) | d(vf)/dt on PARTIAL, med /s | **PARTIAL→CLEAR within one revolution** |
|---|---|---|---|---|---|
| free | 0 | 0.871–0.917 | 0.172–0.211 (24/27/22) | 0.006–0.014 | **0.292–0.444** |
| free | 0.20 | 0.880–0.905 | same | 0.041–0.045 | 0.417–0.643 |
| free | 0.30 | 0.874–0.891 | same | 0.052–0.058 | **0.500–0.643** |
| free | 0.45 | 0.865–0.878 | same | 0.061–0.073 | 0.500–0.643 |
| locked | 0.30 | 0.855–0.879 | same | 0.048–0.055 | **0.417–0.607** |

Against A = 0, the orbit at A = 0.30 raises PARTIAL→CLEAR from 0.29–0.44 to 0.50–0.64, non-overlapping. Against the locked control it overlaps. **K = 3 is not STEP46/47's K = 6**: with 22–28 PARTIAL-start envs per seed the column is quantised at 1/22–1/28 (≈ 0.04), the leaves are a different sample, and the K = 6 population had 42–46 envs — so 0.50–0.64 here says nothing about 0.476–0.609 there, in either direction. d(vf)/dt on PARTIAL rises monotonically with A (0.006 → 0.073 /s), as at K = 6.

### 2.2 Tight — steady state, with j4 on the bound

`scripts/rsl_rl/ap1c_tail.py` (CPU, from `per_env.npz`), all cells in `p3_results/ap1c/tail_analysis.txt`:

| J6, A | tight all / after 150 / last 300 | bearing med / p90 / p95 after 150 (°) | envs < 50 % tight after 150 | j2 / j4 / j5 within 0.02 rad of a bound, after 150 |
|---|---|---|---|---|
| free 0 | 0.857–0.896 / 0.845–0.891 / 0.820–0.851 | 0.02–0.05 / 15.9–19.7 / 21.4–23.3 | 10–18 / 128 | 0.42–0.48 / 0.50–0.61 / 0.19 |
| free 0.20 | 0.767–0.810 / 0.741–0.786 / 0.632–0.730 | 3.8–5.1 / 21.3–22.5 / 24.7–25.9 | 24–33 | 0.32–0.38 / 0.86–0.88 / 0.28–0.31 |
| free 0.30 | 0.482–0.539 / 0.400–0.465 / 0.355–0.433 | 16.0–18.4 / 29.6–29.9 / 32.2–32.9 | 70–84 | 0.27–0.31 / 0.82–0.85 / 0.48–0.52 |
| free 0.45 | 0.405–0.434 / 0.320–0.351 / 0.329–0.377 | 19.8–20.4 / 32.6–33.3 / 35.3–36.8 | 106–113 | 0.21–0.24 / 0.82–0.84 / 0.37–0.39 |
| locked 0.30 | 0.589–0.593 / 0.538–0.543 / 0.528–0.546 | 12.7–13.1 / 33.8–35.6 / 39.9–46.8 | 63–69 | 0.26–0.28 / 0.94–0.95 / 0.47–0.51 |

No env is "never tight"; the median env points to < 0.1° at A = 0 and 16–20° at A ≥ 0.30. The tail grows with A and is the arm parked on j4's 0.9-envelope bound (tail envs: j4 0.91–0.96, j5 0.59–0.80). **The same j4 pinning is in STEP47's gain-version cells** (j4 0.68–0.83, j2 0.70–0.84 after 150 at A = 0), so it is the OSC's operating point in this envelope, not the barrier's doing — and it does not by itself explain the barrier's tight cost at A = 0 (§2.3), which is not established.

### 2.3 The barrier against STEP47's proportional pull — one axis

STEP47's full-box cells (`p3_results/ap1_osc/fullbox_j6free_*`) have the same seeds, gains (kp 1.0, wmax 0.12, rho 0.30, lam 0.02, klim 4.0), box, N, take-over step and K-independent control loop; only the range term differs. Same tail script on both (`tail_analysis_step47_gain.txt`):

| A | range term | tight | drift p90 | envs ever < 0.95 r0 | median steps below /env | undershoot med / p90 / max (mm) | steps in [0.95, 1.05] r0 |
|---|---|---|---|---|---|---|---|
| 0 | gain (STEP47) | **0.929–0.960** | 0.020–0.024 | 10–12 | 0 | 0 / 0 / 7.4–10.1 | 0.985–0.989 |
| 0 | barrier | **0.857–0.896** | 0.013–0.017 | 76–89 | 36–46 | 0.7–1.5 / 3.7–4.1 / 8.1–8.4 | 0.835–0.855 |
| 0.20 | gain | 0.778–0.796 | — | 49 | 0 | 0 / 7.2–9.8 / 25.8–26.5 | 0.913–0.934 |
| 0.20 | barrier | 0.767–0.810 | 0.018–0.020 | 109–111 | 168–190 | 1.5–1.7 / 3.2 / 4.0–4.7 | 0.806–0.811 |
| 0.45 | gain | 0.565–0.578 | — | 95–104 | 64–101 | 3.8–5.0 / 14.9–16.3 / 28.8–30.6 | 0.862–0.880 |
| 0.45 | barrier | 0.405–0.434 | 0.027–0.030 | 128 | 220–224 | 2.4–2.6 / 4.5–4.9 / 8.3–13.0 | 0.756–0.767 |

Read plainly: the barrier **converts a few deep excursions into many shallow ones** (worst 26–31 mm → 4–13 mm at A ≥ 0.20; envs affected 49 → 110) and **spends less time inside its own band than the gain version does** (0.81 vs 0.93 at A = 0.20). It also costs tightness at A = 0 (non-overlap) and at A = 0.45, and overlaps at 0.20. Mechanism **not established** — I said mid-session that the plant's PD lag carries the range past the command-side barrier; that is retracted as an explanation: the excursions last a median 170–230 steps per env at A ≥ 0.20, which is not a lag transient. What is on the record: the barrier's correction is a minimum-norm radial push added AFTER the task solve and then clamped by the rate active set (the pull was inside the solve), and the rate clamp binds on j4 82–95 % of the time. Whether that clamp is eating the correction is a one-run diagnostic (log `gap` before and after the clamp) that was not run.

### 2.4 Free vs locked at A = 0.30 (the control)

| | free | locked | rule |
|---|---|---|---|
| tight<15 | 0.482–0.539 | **0.589–0.593** | **non-overlap, LOCKED higher** |
| PARTIAL→CLEAR in 1 rev | 0.500–0.643 | 0.417–0.607 | overlaps |
| in_view | 1.000 | 0.971–0.991 | locked loses the cone on 1–3 % of steps |
| inter-arm min | 0.374–0.398 | **0.086–0.243** | locked comes within 9 cm of the reacher |
| target z_min (camera frame) | +0.20 m | **−0.09 / −0.10 m** | locked puts the target BEHIND the camera plane in some envs |

STEP47 §4.2's "J6 matters, free higher" was in the pinned box where J6 was the only joint with travel; in the full envelope at A = 0.30 it is the other way on tight and a wash on recovery. Locked buys its tightness by wandering: the camera loses the target entirely in some envs and the arm approaches the right arm to 9 cm. Neither configuration is a recommendation.

## 3. B4 — the latch, controller as the only axis

`ap1_osc.py --mode latch`: v5-S settles (90) and converges (150 more steps), the adapter's latch state is reset at take-over in both rows, then v5-S keeps the arm OR the OSC holds it at A = 0 (full envelope, barrier 5 %), 200 steps. Student `student-gate-base-rd1d` (retrained + D1d) in both, gate (j′) 20 px border + FK mask, `T_range` 0.90, latch = 10 consecutive claims with the base-frame 10-claim diameter < 10 mm. K = 3 leaves placed at every target, as in the sweep. 128 envs × 3 seeds per row.

| row | latched /128 per seed | within 40 steps | latch step med / p90 / max | latch err med / p95 / max (mm) | claim frac | c_hat med | θ at take-over | hold tight<15 | hold in_view | hold drift p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| **v5-S** | 113 / 113 / 115 | 0.836–0.883 | 9.0 / 9.0–14.8 / 111–181 | **1.64–2.03** / 4.8–5.9 / 9.0–9.9 | 0.843–0.880 | 0.999 | 8.5–9.4° | 0.814–0.846 | 1.000 | 0.038–0.039 |
| **OSC** | 115 / 113 / 117 | 0.852–0.891 | 9.0 / 9.0–9.8 / 82–161 | **1.75–2.19** / 5.5–7.5 / 9.4–12.6 | 0.853–0.888 | 0.999 | 8.3–9.8° | **0.937–0.969** | 1.000 | **0.024–0.027** |

Pre-registered as written: 128/128 within 40 steps — **not met in either row**; median error < 2 mm — **not met in either row** (one seed of v5-S at 2.03, two of the OSC at 2.12–2.19); the OSC row overlaps the v5-S row on latch step and on error — **met**. Comparator STEP41 (frozen student, no leaves, `v5s_phase1b`): 128/128, 9.5 / 37–39 steps, 1.06–1.10 mm.

### 3.1 The population the bar was written for

STEP41's scene had no occluders; this harness has three leaves at every target. `scripts/rsl_rl/ap1c_latch_clear.py` splits envs by the analytic vf over the latch window (CLEAR = vf ≥ 0.90 at every step):

| row | seed | CLEAR envs | latched | within 40 | step max | err med / p95 / max (mm) | OCCLUDED envs | latched among them | false latch > 10 / > 20 mm |
|---|---|---|---|---|---|---|---|---|---|
| v5-S | 12345 | 96 | **96** | 96 | 12 | 1.83 / 3.33 / 4.13 | 32 | 17 | 0 / 0 |
| v5-S | 12346 | 89 | **89** | 89 | 23 | 1.98 / 3.39 / 4.51 | 39 | 24 | 0 / 0 |
| v5-S | 12347 | 100 | **100** | 100 | 16 | 1.60 / 3.03 / 4.24 | 28 | 15 | 0 / 0 |
| OSC | 12345 | 97 | **97** | 97 | 12 | 1.95 / 3.72 / 4.39 | 31 | 18 | **1** (12.6 mm) / 0 |
| OSC | 12346 | 93 | **93** | 93 | 39 | 2.06 / 3.71 / 5.80 | 35 | 20 | 0 / 0 |
| OSC | 12347 | 104 | **104** | 104 | 21 | 1.68 / 3.25 / 4.73 | 24 | 13 | 0 / 0 |

Every non-latched env in all six rollouts is occluded (its claim fraction is 0–0.2, its `c_hat` 0.0–0.8): the gate withheld. On CLEAR envs both rows latch every env inside 40 steps at a median of 9. The residual against STEP41's 1.06–1.10 mm — 1.60–2.06 mm here on CLEAR envs — is the retrained student and the leaf scene together; it is not the controller, since the two rows overlap. The one false latch at 12.6 mm is an occluded env under the OSC; STEP48 §1 measured the retrained + D1d gate at two false claims in 1,603 frames, so one in 686 latches is in the same range and is reported, not explained.

**B4's answer to the question it was built for is clean: the OSC hold does not change what the latch does.** Its answer to the absolute bars is that they were set on an unoccluded scene and on the frozen student, and neither transfers exactly.

## 4. The adoption, recorded

For AP work on `dev/hw-mainset` from STEP48 A1 onward, the student is the STEP46 retrain (`p3_results/ap0/student_retrain/phasec_seed20260901/phaseC_seed20260901_selected.pt`, `STUDENT_CKPT_RETRAINED`) with the mask-aware depth reduction D1d (`AdapterSpec.mask_aware=True`, spec `student-gate-base-rd1d`), for the SOURCE switch and the release gate alike; the gate bar is 20 mm with 10 mm as the diagnostic (STEP48 §1). Used by all six B4 rows above. `STUDENT_CKPT`, `student-gate-base` and every earlier spec are untouched; `mask_aware=False` is the sim-v1 path byte for byte; `freeze/sim-v1` is not affected. The line in the strategy document rides with amendment (n) (§5); until (n) lands this handoff and the docstrings in `v5s_student_adapter.py` are the record.

## 5. (n) — drafted, NOT committed

The task's rule: commit (n) alone if B3 and B4 pass. B3 fails two pre-registrations (§2), so (n) is not written into the strategy document. The draft, verbatim, so the wording is on record and the next step can strike or amend it:

> **(n) RECOVER is a task-space primitive that keeps the arm — no hand-off back to v5-S.** TRACK (v5-S) → RECOVER (the OSC: analytic roll-free pointing + tangential orbit on all six joints in the full 0.9 command envelope, range held as a CBF barrier |r − r0| ≤ 5 % r0) → CLEAR held by the same OSC at A = 0 → latch → freeze. v5-S is never handed the arm back (STEP47 §5: the hand-off fails in both J6 configurations; the OSC holds a converged state better than v5-S acquires one — reproduced in STEP49 §3, hold tight 0.94–0.97 vs 0.81–0.85). When no occlusion occurs the path is sim-v1's, byte for byte. Student on dev = the STEP46 retrain + D1d for the switch and the gate. Not in (n): the RECOVER trigger and the CLEAR detector are **[unmeasured]**.

What would make it committable, in the order the evidence points: (i) the barrier's tight cost at A = 0 and its failure to hold its band need a mechanism (the clamp-eats-correction diagnostic, §2.3, one run); (ii) the orbit at A ≥ 0.30 parks j4 on its bound and the pointing fails from there (§2.2) — that is a limits/operating-point problem the sweep cannot fix by amplitude; (iii) B4 is not a blocker.

## 6. Raster: the ×4 prediction, and the fix

STEP48 §3 predicted ×4 on every cell would fit because the barrier keeps the camera off a near target. It does — min range across all 15 sweep cells is 0.204 m — but two J6-locked cells still OOM'd at step ~600 ("80 MiB needed, 71 MiB free, process 6.51 GiB"), and a retry at a smaller chunk budget OOM'd identically. Cause: the locked rollout takes the target OUT of the cone and BEHIND the camera plane in a few envs (`target_z_min` −0.09 / −0.10 m); a corner depth near zero projects the window to its cap, 2·pad + max(W, H) = 4,992 px at ×4, 25 M elements for one pose, and the chunker cannot split one pose. Fix in `ap1_common.vf_perenv`: a single pose whose window exceeds `ELEM_BUDGET` is rastered in √budget-sized tiles and the integer pixel counts summed — every pixel counted once, so the result is the unchunked one exactly. CPU test on cap-window poses at ×2: n_vis, n_fp and vf bit-equal (41,285 footprint pixels counted identically). `AP1_ELEM_BUDGET` is now an env-var override. Both cells re-ran at the default budget (132 / 190 s) and are in §2. The first, non-tiled retry at budget 250k was killed by PID after it OOM'd the same way.

## 7. Retractions and corrections of earlier claims

- **Mine, this session**: "the plant's PD lag carries the range past the barrier" — retracted as an explanation (§2.3); the excursions are sustained, not transient.
- **STEP48 §3**: "×4 on every cell should now be affordable" — held for 22 of 24, failed for the locked rows for a reason STEP48 did not anticipate (out-of-cone, not near-target). Fixed exactly.
- **STEP48 §3/§6**: the barrier "implemented, compiled, unexercised" — it could not have run (§1). The design is unchanged; the fix is a shape.
- **STEP47 §4.2**: "J6 matters (free higher)" holds in the pinned box only; in the full envelope at A = 0.30 locked is higher on tight and overlapping on recovery (§2.4), with the caveats there.

## 8. Files

Modified: `scripts/rsl_rl/ap1_osc.py` (barrier shape fix), `scripts/rsl_rl/ap1_common.py` (`AP1_ELEM_BUDGET`, single-pose tiling). New: `scripts/rsl_rl/aggregate_ap1c.py`, `scripts/rsl_rl/ap1c_tail.py`, `scripts/rsl_rl/ap1c_latch_clear.py`. Unchanged: `run_ap1c_step48.sh`, `v5s_student_adapter.py` (STEP48's adoption code as it was).
Results: `p3_results/ap1c/` (24 rollouts: `ap1_osc.json`, `per_env.npz`, `latch.npz` for the six latch rows, `log.txt`; `aggregate.md/.json`, `latch_clear.json`, `tail_analysis.txt`, `tail_analysis_step47_gain.txt`), `p3_results/ap1c_chain*.log`. 128 MB.
Nothing committed. Nothing on `freeze/sim-v1` touched.

---

## 9. Run audit (same day, on request) — two corrections and one control

All 24 result directories audited from `log.txt` + `ap1_osc.json` + `per_env.npz`: 0 tracebacks; cross-check (a) PASS and the vf-evaluator check (max|Δvf| 0, pixel counts equal on 128 live configs) PASS in every log; recorded config = the chain's in every cell (128 envs, barrier 0.05, kp 1.0, wmax 0.12, seeds, J6, A, spec `student-gate-base-rd1d` in all six latch rows); sweep = 1050 steps inside the 1080-step episode, latch take-over at 240, no reset. Sweep cells of one seed share the pre-control state **exactly** (max|Δ optical origin| 0.0 at step 89 across A = 0 / 0.20 / 0.30 / 0.45 / locked) and diverge at step 90 (≈ 1 mm), so §2's within-seed comparisons are paired as the design intends. The two retried locked cells reproduce their crashed predecessors' progress lines (θ median, in_view, vf median at steps 200 / 400 / 600) to printed precision — the tiling changed nothing.

**Correction 1 — the D1d live check was never run.** `ap1_common.check_red_mask` is referenced only in a docstring; no harness calls it. STEP48 §6's "asserted pixel-exact by `check_red_mask` on live frames" was therefore true of no run. Verified now, on stored rendered frames instead (the rule is elementwise, so stored frames are as strong a test as live ones): batched `red_mask_t` vs `baseline_estimate.detect_red_blob(strict=False)` on **1,240 frames** (leaf K3 / K6 / K10 / sphere: 300 each; generator smoke: 40) — **0 differing pixels**, including 101 frames where the mask is empty (the `PERM_MIN_PX` branch). The B4 rows' D1d reduction is the numpy rule.

**Correction 2 — B4's rows are not trajectory-paired, and "controller is the only axis" holds in distribution, not per env.** At step 239, before either controller has acted, the v5-S and OSC rows of one seed differ by 3.1–3.6 cm in camera position. An A/A control settles why: the same v5-S row (seed 12345) re-run in the same configuration diverges from itself — max|Δq| 1e-6 rad at step 1, 3 mrad at 30, 21 mrad at 90, 8.1e-2 rad (1.8 cm) at 239, 0.31 rad (6.7 cm) at 439 — the student-fed closed loop amplifies the renderer's per-step churn (the 2026-08-14 A/A finding, now measured on this harness). The latch statistics are stable under it: **112 vs 113 latched, error median 1.93 vs 1.95 mm, same 9-step median** (`p3_results/ap1c/aa_latch_v5s_seed12345_rep/`). The v5-S→OSC difference at seed 12345 (113 → 115 latched, 1.95 → 2.12 mm) is inside that A/A band, which strengthens §3's conclusion — the OSC hold does not change what the latch does — while removing the per-env pairing the text implied. §2.2's "same envs" for the latch rows should be read as "same targets, same leaves, same seed".

Not verified directly: that K = 3 leaves were placed (the harness does not log K). Indirect evidence: the chain passes `--leaf-k 3`, the code path is the default, and the PARTIAL-start fraction is 0.17–0.22 against 0.33–0.36 at K = 6 in STEP46/47 with the same reset.
