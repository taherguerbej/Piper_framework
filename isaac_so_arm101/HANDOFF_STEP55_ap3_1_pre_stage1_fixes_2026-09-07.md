# STEP 55 — AP-3.1, pre-Stage-1 fixes and pins. IN PROGRESS (items 0–2 closed, 3–6 pending)

Branch `dev/hw-mainset`. Everything runs at **REST** `[-0.7249, 2.4940, -2.3962, 1.0888, 0.7642, -0.2077]`.
Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, both student checkpoints, every sim-v1
spec, `freeze/sim-v1`. No policy trained, no student retrained. Read STEP53 and the review
`REVIEW_AP3_1_brief_2026-09-07.md` first.

## 0. Verdict so far

| item | outcome | where |
|---|---|---|
| 0 anchors | **DONE, PASS.** Five sites reverted; `run_ap3_step52.sh` byte-identical to HEAD. Demo at REST/4343: freeze **519**, end error **2.5 mm**, latch step 9. The park failed to freeze at the same seed with both wrist angles → the park, not the seed. Independently confirmed by a free A/A: item 1's kp1.0/w0.12 cell reproduced STEP53 `e_amax/j6free_A0.45_seed12345` **80/80 arrays identical**. | §1 |
| 1 gains | **A_max = 0.30, STEP53 (c) stands.** kp2.0/w0.15 passed on seed 12345 (LIVE-zone 0.9567) and **failed at 3 seeds** (0.9424–0.9567; band 127/128 on 12347). Seed spread 0.014 vs margin 0.007. | §2 |
| 2 stop fix | **FAILS 3 of 4 bars; (p) re-pinned to the LIVE row.** False stops 0.181 → 0.167 (bar < 0.05); stops-at-truly-CLEAR 0.596 → **0.441** (bar ≥ 0.75); latch p90 4.79 → **6.13** (bar ≤ 5); > 20 mm 0 → 0. **Split: trusted entries 1/39 = 0.026 PASS; PRIOR entries 11/33 = 0.333.** The fallback is 46 % of PARTIAL starts and carries 11 of 12 false stops. | §3 |
| 3 hold | pending | |
| 4 radial split | pending | |
| 5 cue | pending | |
| 6 ceiling | pending | |

**Standing-rule finding (applies to items 2, 3, 5-pass-2, 6): ap2 cells are NOT bit-reproducible.** Two
runs of identical code and seed differ (`q_left` max |d| 2.05 rad, 94.7 % of elements). `--mode sweep`
cells ARE (80/80 identical today). The difference is the rendered student in the loop. Substituted, and
flagged wherever used: (i) structural identity of the untouched branch, (ii) a MEASURED A/A floor — exact
on the stop columns (stop rate, false exits, stops-at-truly-CLEAR), loose on timing (t_exit p90 50–70,
path med 21.9–24.8 mm), (iii) same-process comparison of both denominators on identical frames.

---

## 1. Item 0 — anchors

Reverted to REST: `v5s_phase1b.py:39`, `v5s_demo_student.py:45`, `v5s_render_probe.py:41-42`,
`run_ap3_step52.sh:24`, `run_ap2_step51.sh:11`. The off-park survives only in STEP54's record.

| `run_demo.sh 1`, seed 4343, box x 0.35–0.45 | latch | crossing | freeze | end err | inter-arm |
|---|---|---|---|---|---|
| **REST** | **9** (1.1 mm) | 219 | **519** (1.5 mm) | **2.5 mm** | 0.292 m |
| park + frozen cam (STEP54) | 56 (4.9 mm) | 320 | never | 6.8 mm | 0.252 m |
| park + level cam (STEP54) | 227 (1.5 mm) | 320 | never | 3.1 mm | 0.252 m |

One episode, one axis, same seed: the brief's exoneration branch did not fire. Still not the 2×2.

## 2. Item 1 — pointing gains at A = 0.45

`p3_results/ap31/gains/`, `run_ap31_gains.sh`, `aggregate_ap31_gains.py`. A = 0.45, `--wall-aware`, K = 3,
128 envs, REST. Bars: LIVE-zone ≥ 0.95, in_view ≥ 0.99, band on every env, inter-arm ≥ 0.20 m.

| kp | wmax | LIVE-zone | band(e) | band(guard) | inter-arm | tight<15 | exec/cmd | seeds |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.12 | 0.9335 FAIL | 128/128 | 19/128 | 0.325 | 0.598 | 0.814 | 1 (= STEP53 (e), 80/80 identical) |
| 1.0 | 0.15 | 0.9467 FAIL | 128/128 | 11/128 | 0.341 | 0.572 | 0.833 | 1 |
| 2.0 | 0.12 | 0.9409 FAIL | 128/128 | 17/128 | 0.362 | 0.613 | 0.821 | 1 |
| 2.0 | 0.15 | **0.9424–0.9567 FAIL** | 128, 128, **127**/128 | 9, 8, 10/128 | 0.370 | 0.584–0.592 | 0.833 | **3** |

**Pre-registered: no cell passes → A_max = 0.30.** LIVE-zone trilateration self-check 0.030 px (bar 0.5).

**Two findings the brief did not anticipate, reported not absorbed:**
- **The "range band" bar is scored 5 points looser than the executor enforces.** `aggregate_ap3_e.py:47`
  uses 0.90–1.10; the executor's guard is [0.95, 1.10] (`ap1_osc.py:306-309`). Under the guard only
  9–25/128 envs are clean **at every operating point including the adopted A = 0.30** (25/128 and 19/128
  on the STEP50 cells) — the shallow class-K excursion STEP49 recorded, not an A = 0.45 defect. `band(e)`
  kept for the verdict, for comparability; `band(guard)` reported beside it.
- **wmax legality**: legal by construction on the COMMAND (`QDOT_MAX = 0.15` rad/s clamps qdot after the
  solve, `ap1_osc.py:190, 288-290`, independent of wmax). Realised joint rates exceed 0.15 at every
  operating point (peak 0.487 at A = 0.30 vs 0.493 at the winner — unchanged; the documented implicit-
  actuator behaviour, `dual_piper_v5s_env_cfg.py:321-325`). The one cost: p99.9 0.255 → 0.320 rad/s (+26 %).

## 3. Item 2 — the range-tracked vf_hat denominator

**Built**: `AdapterSpec.vf_hat_tracked` (default False; the off branch is textually the original
expression) and `vf_hat_bias`; spec `student-gate-base-rd1d-diag-tracked`. At RECOVER entry (`reset()`
clears `_entry_ok` — take-over and each stop) the base-frame point of the last trusted claim is frozen,
order **latched > current claim > box-centre PRIOR** (`entry_src` 0/1/2), with `n_fp_entry`, `r_entry`;
then `n_fp(t) = n_fp_entry (r_entry / r_FK(t))^2`. `keep` whitelist extended (`ap1_osc.py:1041`) AFTER the
chain finished; item 2's own cells predate it, and `entry_src` is reconstructed exactly from
`latched[0]` / `claim[0]` (the arm block reads the same tensors those pushes record).

**Bias b = 0.9899**, median(true_vf / vf_hat) over 337,316 CLEAR+LIVE frames of the nine STEP53 (b) cells
(spread 0.9880–0.9920), `p3_results/ap31/vf_hat_bias.json`. Out-of-sample for every AP-3.1 run. A 1 %
correction: it moves the effective 0.90 threshold to 0.909 and cannot be what fixes the stop.

**Run design correction.** The false-stop rate is measured on the `true_vf` row (`aggregate_ap3_b.py:122`,
counterfactually, drive unperturbed) — that is what STEP53's 0.181 is. So each arm has two rows:
`true_vf` (false stops, Table 1) and `vf_hat` (the deployable columns). 12 cells; the six live ones are
STEP53's. `p3_results/ap31/stop/`, `run_ap31_stop.sh`, `aggregate_ap31_stop.py` (imports `load`,
`latch_from`, `best_window_latch` from `aggregate_ap3_b` — identical definitions).

| arm | false stops (< 0.05) | stops-at-truly-CLEAR (≥ 0.75) | latch med / p90 (≤ 5) | > 20 mm | never (horizon med/p90) |
|---|---|---|---|---|---|
| live | 0.181 (13/72) | 0.596 (47) | 2.22 / 4.79 (n 41) | 0.000 | 25 (5.81 / 7.40, n 19) |
| **tracked** | **0.167** (12/72) | **0.441** (34) | 2.77 / **6.13** (n 33) | 0.000 | 38 (5.46 / 8.00, n 28) |

| entry | n PARTIAL | false stops | rate |
|---|---|---|---|
| trusted (latched or claim) | 39 | **1** | **0.026** |
| PRIOR fallback | 33 | **11** | **0.333** |

Table 1, CLEAR bin [0.9, 1.01): live `vf_hat` med **1.007**, 98.0 % ≥ 0.90; tracked **0.941**, **65.8 %** ≥ 0.90
(n ≈ 113k each). Tracked under-reads CLEAR by 6 %: the frozen entry locks in the entry frame's claim
range error for the episode, where the live estimate averages it out. Fewer true stops → more
never-stopped → worse latch.

**Verdict: FAIL on 3 of 4 bars. Not adopted. (p) = the live row** (the only one with latch p90 ≤ 5 mm),
gate = the claim, horizon rule = best 10-claim window. **What the split says, for the operator**: the
mechanism works from a trusted entry (0.026) and fails from the PRIOR (0.333, 46 % of starts). A hybrid —
arm only from a trusted claim, live denominator until one exists — is the obvious next pre-registration.
NOT RUN: it is a new pre-registration, not in the brief.

**Mid-run error, mine**: the tracked cells were first run only on the `vf_hat` row; the `true_vf` row was
added when the aggregator's definition was read. Both rows are in the table.

## 4. Item 3 — the post-stop hold (env 90 closed; rollout running)

**The brief's premise does not hold in this code, and the finding is stronger than the fix.** `p_tgt` is
assigned once, at `ap1_osc.py:763`, from the PRIVILEGED true target, every step including the hold; the
live claim never enters the pointing. A latched-point hold would swap one near-static world point for
another a few mm away. Env 90's decay has a different cause, measured on the reference cell: with
`amp = 0`, `v_cmd = v_exec = 0`, `rdot_cmd = 0` — every task velocity off — the camera still travels
**109 mm** and the joints wind **2.0 rad** (j1 +1.08, j6 −1.42) over the 345-step hold while θ wanders
13.7° → 16.7° → 1.6° without converging: the pointing term re-aiming through a CBF-clamped null space.

**Built** (`--post-stop-hold {task,joint}`, default `task` = today; `--reenter-vf-hat`, `--reenter-hold`,
default off): `joint` freezes `q_meas` at the stop and commands it; re-entry to RECOVER iff vf_hat < 0.80
held 10, no claim window in progress (`claim_run == 0`), budget left. **Bit-identity on the deterministic
reference: 80/80 arrays identical** vs `wall_j6free_A0.30_seed12345` (`hold/bitid_sweep_seed12345`).

| env 90, seed 12345, live denominator (3-without-2) | stop k | vf stop → min → end | cam travel | \|dq\| | re-entries |
|---|---|---|---|---|---|
| STEP53 §8 reference (task hold) | 14 | 0.80 → **0.46** → 0.46 | 109 mm | 2.01 rad | – |
| task hold, CURRENT code (A/B control) | 14 | 0.80 → **0.46** → 0.46 | 109 mm | 2.06 rad | 0 |
| **JOINT hold + hysteresis** | 194 | 0.80 → **0.80** → 0.80 | **1 mm** | **0.00** | 3 [135, 173, 181] |

**Pre-registered (no longer degrades 0.88 → 0.46): PASS.** The control reproduces the reference decay
under current code, so the pathology is structural. Trade-off recorded: the joint hold freezes the
pointing error at the stop (θ 13.4° held); the task hold tried to correct it and wandered.
`p3_results/ap31/hold/`, `run_ap31_hold.sh`, `aggregate_ap31_hold.py`. 3(b), 3 seeds, is running.

## 5. Item 5, pass 1 — the gated occluder cue (DECISION OWED: the early window)

`aggregate_ap31_cue.py`, on `p3_results/ap3/stop/true_vf_seed*` (the (b)+(g) re-run), stride 5, CPU, no
Isaac. Gate 5 ≤ `occ_n` ≤ 20 px at 224×126, `occ_n` AS LOGGED (link pixels not excluded — pass 2's job).
Scores exactly as `ap3_occ_map.py` (functions imported). Per-frame records: `p3_results/ap31/cue_pass1_frames.npz`.

**Definition, corrected mid-run.** (g)'s 0.734 on 5–20 px is the `d_px` column — the estimate's sector vs the
argmax of the pixel-exact true sector histogram (sector-vs-sector). My first pass reported `d_arg` (vs a
pixel-weighted circular mean of disc directions), a harsher truth that was never the bar's basis; it read
0.589 / 0.573 and is kept beside the headline. The corrected headline reproduces (g): **0.729** vs 0.734.

| population | PARTIAL driving | gate open | frac (≥ 0.25) | scored | **same-sector** (≥ 0.70) | within-45 | vs circ-mean |
|---|---|---|---|---|---|---|---|
| all PARTIAL frames | 3191 | 1295 | **0.406 PASS** | 1887 | **0.729 PASS** | 0.911 | 0.589 |
| first 30 steps after RECOVER entry | 410 | 140 | **0.341 PASS** | 143 | **0.664 FAIL** | 0.930 | 0.573 |

**Verdict: PASSES both pre-registered bars on the population the bars were written on; FAILS same-sector
on the early window by 5 frames of 143 (±2 frames = ±0.014).** The brief asks for the early window to be
REPORTED; the bars are stated on all gate-open frames. Pass 2 (adapter FK-mask exclusion + ~6 GPU cells)
is therefore warranted by the letter and not by the operationally relevant window. **NOT RUN. Operator's
call which reading governs.**

### 4.1 Item 3(b) — the 3-seed rollout (stack = live denominator + joint hold + hysteresis; 2-without-3 not run)

| arm | stops-at-truly-CLEAR | latch med / p90 mm | > 20 mm | never (horizon med / p90) | re-entries |
|---|---|---|---|---|---|
| live, task hold (STEP53) | 0.596 (47) | 2.22 / 4.79 (n 41) | 0.000 | 25 (5.81 / 7.40) | – |
| **live, JOINT hold + hysteresis** | **0.652** (46) | **2.07 / 3.75** (n 38) | 0.000 | 26 (6.11 / 8.82) | 3 / 1 / 1 per seed |

Better on every column it touches, none broken; the hysteresis fires 5 times in 72 PARTIAL starts, so the
gain is the static hold. **Adopted into the item-6 stack.** `p3_results/ap31/hold/jointhold_seed*`.

## 6. Item 4 — the radial/tangential split: STOP

**The brief's "range task weight" does not exist** (`ap1_osc.py:272, 285`: `v_des = v_tan + v_rng` enters
the solve as ONE 3-row block; `rho` weights angular vs linear). Built instead: the linear residual split
along `fh`, `w_r² ||fh·(Jv q̇) − fh·v||² + w_t² ||P⊥(Jv q̇ − v)||²` (`--w-radial`, `--w-tangential`); at (1, 1)
the ORIGINAL two lines run textually (offline: max |Δq̇| 2.6e-13 on 256 states). Per-step radial rates now
dumped (`radial.npz`). **Bit-identity, both item-3 and item-4 edits in: default path 80/80 identical vs
`wall_j6free_A0.30_seed12345`; setpoint path 80/80 identical vs `bitid/setpoint_a3out_seed12345`.**

Sweep: A = 0.30 orbit, `--wall-aware`, sustained a3 = +1 (r\* = 1.10 r0, K_R 0.5), seed 12345. Ratio on
the APPROACH only (|r − r\*| > 0.01 r0). `p3_results/ap31/radial/`, `aggregate_ap31_radial.py`.

| w_r | approach frames | exec/cmd radial (solve) | from range_m | LIVE-zone | band(e) | inter-arm | tight<15 | CBF |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.955 | +0.013 | +0.029 | 0.860 | 87/128 | 0.388 | 0.635 | 0.568 |
| 2 | 0.935 | −0.002 | +0.009 | 0.872 | 67/128 | 0.381 | 0.622 | 0.573 |
| 5 | 0.836 | +0.202 | +0.036 | 0.881 | 31/128 | 0.426 | **0.186** | 0.544 |
| 10 | 0.793 | **+0.313** | +0.041 | 0.805 | 27/128 | 0.410 | **0.130** | 0.533 |

**Pre-registered: no w_r reaches 0.5 with co-primaries intact → STOP. a3's trainability returns to the
operator.** Three things the table says beyond that: (1) the ceiling is 0.31 at w_r = 10 and it costs
`tight<15` 0.635 → 0.130 — the pointing task is what pays; (2) **the co-primaries are broken at w_r = 1**
(LIVE-zone 0.860, band 87/128): sustained a3 = +1 is itself outside the (o) envelope, so the test as
specified has no passing cell by construction — whether a PULSED a3 could execute inside the envelope is a
different design question; (3) **the solve's executed rate and the realised range rate disagree** at high
weight (0.31 vs 0.04): the executor commands the radial motion, the plant does not follow — the implicit-
PD/bridge tail. Even 0.31 overstates what the camera does.

**Offline finding worth keeping**: in an UNCONSTRAINED solve the weight does nothing (ratio 1.000 at every
w_r; 5 rows on 6 joints are satisfied exactly). The burial is a property of the CONSTRAINED solve — the
CBF active set and the barrier — which is why no re-weighting reaches it.

Item 6 runs on the STOP branch: w_r = 1, a3 not emitted (K_R = 0).

### 6.1 The coupling check — re-scoped, and it closes item 2's mechanism

**As specified (vf_hat at sustained r\* = 1.10 r0 vs r0): UNEXECUTABLE.** Commanded 1.101 r0; the plant's
median maximum excursion **1.003 r0** (r0 run 1.000). The two runs sit ~1 % apart in range — under one
quantum in n_fp — so a cross-run Δvf_hat proves nothing. Item 4's finding, on CLEAR envs with no drive.

**Tested instead**: the tracking law as a per-frame identity, `n_fp_tracked · r_FK² = n_fp_entry · r_entry²`,
97 CLEAR envs × ~35k frames per run: **max deviation 6.7e-16 — float-exact, PASS.** The implementation is right.

**And the physics, on CLEAR frames with ≥ 2 % range excursion (task hold, so the camera moved):**

| run | frames | corr(n_fp_tracked, n_red) | corr(n_fp_LIVE, n_red) |
|---|---|---|---|
| r\* = r0 | 21077 | 0.350 | **0.737** |
| r\* = 1.10 r0 | 16449 | 0.015 | **0.765** |

**The 1/r² law is the wrong model of why the footprint varies.** Under a hold most variation is pose and
border clipping, which `vf_perenv` recomputed at the claim follows and a radial scaling cannot. This is
the mechanism behind item 2's Table 1 (tracked 0.941 on CLEAR vs live 1.007) and its FAIL.

**RETRACTION (mine, from the review's B4).** I proposed `n_fp_entry (r_entry / r_FK)²` as the fix and called
it "cheaper and stronger". It is exactly implemented and it is insufficient. The fuller form I listed
beside it — freeze the POINT, recompute `vf_perenv` at its FK re-projection every frame — keeps the
claim-noise removal and follows the geometry. **The obvious next pre-registration for item 2; NOT RUN.**
Together with the trusted/PRIOR split (§3), the operator has both halves of the fix in hand.
`p3_results/ap31/coupling.md`, `aggregate_ap31_coupling.py`.

## 7. Item 6 — the ceiling on the pinned executor, and Stage 1's numbers

Stack: A = 0.30 (item 1), LIVE denominator (item 2, no winner), joint hold + hysteresis (item 3), w_r = 1 with
a3 not emitted (item 4 STOP). (f) gradient planner, 300 steps, 128 envs × 3 seeds, K = 3, REST. Scored by
`aggregate_ap3_f.pooled` verbatim on the pooled PARTIAL-start pool (**72–73 = 24 × 3 seeds**), TRUE exit
(vf ≥ 0.90). (c)'s residual subtracted as pre-registered: 0.393 none within 7 cm, 0.138 none within 14 cm.
`p3_results/ap31/ceiling/`, `run_ap31_ceiling.sh`, `aggregate_ap31_ceiling.py`.

| row | PARTIAL | success@150 | **success@300** | **of reachable@300** | exec/cmd | blocked | inter-arm |
|---|---|---|---|---|---|---|---|
| (f) STEP53, task hold, live, stop = true_vf | 72 | 0.417 (30) | 0.597 (43) | 0.693 | 0.794 | 0.036 | 0.400 |
| **item 6, pinned, stop = true_vf** (privileged) | 73 | 0.425 (31) | **0.603** (44) | **0.699** | 0.793 | 0.037 | 0.399 |
| **item 6, pinned, stop = vf_hat** (the (p) stop) | 72 | 0.375 (27) | **0.472** (34) | **0.548** | 0.761 | 0.033 | 0.399 |

**Stage 1's pins, as numbers:**
- **Target (privileged ceiling of the pinned executor, of reachable at 300): 0.699** (raw 0.603). Unchanged
  from STEP53's 0.693 within the ±0.028 A/A band — the pins did not move planner capability, as expected.
- **Deployable ceiling with (p) = live vf_hat: 0.548 of reachable (raw 0.472).** The stop's own price,
  isolated for the first time: **−0.131 raw / −0.151 of reachable** at fixed planner capability.
- **D4 gap**: planner 0.603 − D4 memory 0.575 (STEP51, same pool) = **+0.028 raw, one A/A band.** The
  deployable row (0.472) is BELOW D4 memory. **The bottleneck is the stop, not the driver.**
- **A_max = 0.30; observation set: no cue (item 5, pending the operator's reading); (p) = live vf_hat
  denominator, claim gate, best-10-claim-window horizon rule; (q) untouched.**

---

## 8. Verdict table (final) and the three decisions that come back to the operator

| item | outcome |
|---|---|
| 0 anchors | **PASS.** REST everywhere; demo freezes at 519, 2.5 mm; the park implicated at the same seed. 80/80 A/A confirms the exact configuration. |
| 1 gains | **A_max = 0.30.** kp2.0/w0.15 passed one seed, failed 3 (LIVE-zone 0.9424; band 127/128). Band(e) is 5 pts looser than the guard — at every operating point. |
| 2 stop fix | **FAIL 3/4 bars; (p) = live row.** Trusted entries 0.026, PRIOR 0.333 (46 % of starts). 1/r² law exact but the wrong model (§6.1). |
| 3 hold | **PASS.** Joint hold: 109 mm → 1 mm, vf 0.46 → 0.80 flat; rollout better on every column. Adopted. Bitid 80/80. |
| 4 radial split | **STOP.** Ceiling 0.31 at w_r 10, costs tight<15 0.635 → 0.130; co-primaries broken at w_r 1 by sustained a3 itself; plant realises ≤ 0.04. Bitid 80/80 ×2. |
| 5 cue | **PASS on the pre-registered population (0.729 / 0.406); FAIL on the early window (0.664, n 143).** Pass 2 not run. |
| 6 ceiling | **0.699 privileged / 0.548 deployable of reachable; D4 gap +0.028 raw.** |

**Decisions owed to the operator** (everything else resolved by its own pre-registration):
1. **Item 2, the next pre-registration**: (a) arm only from a trusted claim, live denominator until one exists
   (the split predicts ~0.026 false stops), AND (b) recompute `vf_perenv` at the FK-reprojected FROZEN
   POINT each frame instead of a 1/r² scalar (§6.1: geometry, not range, drives the footprint). Both halves
   are in hand; neither was run.
2. **Item 5, which reading governs**: the letter (all gate-open frames, PASS → pass 2 warranted, ~6 GPU
   cells + adapter FK-mask edit) or the early window (FAIL by 5 frames of 143 → cue out).
3. **Item 4, a3's trainability**: sustained a3 = +1 is outside the (o) envelope before any weight, and the
   plant realises ≤ 0.04 of the commanded radial rate. Whether a PULSED a3 inside the band can execute is
   a design question, not a parameter.

**Standing-rule finding, for every future ap2 cell**: not bit-reproducible run-to-run (rendered student in
the loop); sweep cells are. Substitutes used and flagged: structural identity, a measured A/A floor (exact
on stop columns, loose on timing), same-process comparison.

**Wall-clock (launch → DONE, sequential, one Isaac at a time):** item 0 ~3 min; item 1 screen 16:29:56→16:35:20, 3-seed
16:36:20→16:39:05; item 2 tracked n/a, reference 16:53:23→16:56:04 (+ 2 A/A cells); item 3 env-90 17:02:51→17:06:16; chain 3b + 4 17:09:17→17:21:29;
item 5 pass 1 ~4 min CPU ×2; item 6 17:21:48→17:27:57. **~1 h 25 min of GPU.**

**Files** — new: `run_ap31_{gains,stop,hold,radial,ceiling}.sh`, `aggregate_ap31_{gains,stop,hold,radial,coupling,cue,ceiling}.py`,
`REVIEW_AP3_1_brief_2026-09-07.md`, `p3_results/ap31/` (+ `vf_hat_bias.json`). Edited: `v5s_student_adapter.py`
(`vf_hat_tracked`, `vf_hat_bias`, the `-tracked` spec), `ap1_osc.py` (`--post-stop-hold`, `--reenter-*`,
`--w-radial/-tangential`, `radial.npz`, 4 keep-whitelist keys). Reverted to REST: 5 anchor sites. Nothing committed.

**My own errors this step**: the item-2 cells first ran only on the vf_hat row (fixed); a self-matching
process guard aborted a launch twice (fixed with an anchored pattern); item 5's first pass used the harsher
d_arg truth (fixed, both reported); the review's B4 "minimal form" fix is retracted (§6.1); the item-4
aggregator read w_r from a JSON key that is not written (fixed).
