# STEP 51 — AP-1c CLOSED: (o) and (n) committed alone (`c4195b7ae`). AP-2 ran at K = 3 on the (o) executor: **the drivers are bounded by the budget and the executor, not by the cue** — the greedy oracle clears only 0.384 of PARTIAL starts in 150 steps (0.575 in 300), memory ascent 0.342 is the best non-oracle row, the blind circle 0.278, the cue-follower 0.264 = the circle, the sign control 0.181 (so the vf cue carries information but a memoryless rule cannot use it). **The CLEAR detector of (n) — the student's claim run-length — fires on 75 % of PARTIAL trajectories before the true exit, at vf ≈ 0.76; what it would latch there is 6.0 mm median, 11 mm p90, 5 % beyond the 20 mm gate.** STOP after AP-2, as briefed.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the sim-v1 student, `STUDENT_CKPT`, every sim-v1 spec, `freeze/sim-v1`. No learned policy, no v5-S/v5-R change, no retraining. Read STEP50 first (tasks 1–3 of this brief are there), then STEP49 §5.

---

## 0. Verdict

| item | answer | where |
|---|---|---|
| Task 4: (o) + (n) | **COMMITTED, alone, `c4195b7ae`** — the strategy document only (+61 lines). (o) = the contract and the co-primaries as briefed; (n) = the STEP49 §5 draft plus (o)'s metrics, J6 FREE, the measured limits (the barrier is a bound and rides at 83 % of its band; j4 at its bound 86–91 % with or without the projection — the STEP50 task-3 pre-registration is FALSE and is written into (n) as a limit), tight 0.70–0.73 reported, and B4: CLEAR-only latch 100 % within 40 steps under both controllers | §1 |
| AP-2 executor | the (o) co-primaries hold on **every driver, every seed**: in_view 1.000, LIVE-zone 0.984–1.000, range band on 100 % of envs, inter-arm ≥ 0.40 m | §2.2 |
| AP-2 drivers, success within 150 steps (pooled, 72–73 PARTIAL-start envs per driver) | **D5 oracle 0.384 > D4 memory 0.342 > D2 spiral 0.288 ≈ D1 circle 0.278 ≈ D3 cue 0.264 > D3- sign control 0.181.** The A/A band (run 1 vs run 2, five drivers) is ±2 envs pooled, so D1 = D2 = D3, D3- is 6–8 envs below them, D4 is 3–5 above, D5 8 above | §2.1, §2.4 |
| what bounds success | the budget and the walls, not the cue: 150 steps at A = 0.30 is 7 cm of nominal travel against a nearest-CLEAR distance of 4.4 cm median / 12 cm p90 (STEP45 §2.3); even the oracle reaches 0.575 at 300 steps; successes travel 42 mm median; **the oracle is the most wall-blocked driver** (fully blocked on 0.3–13 % of its steps, exec/cmd p05 0.49) because it knows the geometry and not the executor | §2.1, §2.3 |
| the cue | D3 > D3- by 6 envs (3× the A/A band): the privileged vf change over 10 steps IS informative. D3 = D1: a memoryless follower turns it into nothing over a blind orbit. D4 (30-step least-squares gradient) is the only non-oracle row that improves the FAILING envs' vf (+0.055 vs −0.05 for the orbit) | §2.1 |
| the CLEAR detector (the (n) candidate: claim run-length) | **not a CLEAR detector.** N = 3: fires before the true exit on 0.752 of 435 PARTIAL trajectories, at vf 0.76 median (p10 0.50); 98 % of envs starting at vf 0.7–0.9, 86 % at 0.5–0.7, 35 % at 0.1–0.5. Where it fires the student's point error is 5.8 / 10.7 mm (med / p90) and the (l) latch would take **6.0 / 11.4 mm, 13 % > 10 mm, 5 % > 20 mm** — against 1.6–2.1 mm and 0 / 686 > 20 mm on CLEAR views (STEP49 B4). N = 10 (the latch's own N): 0.664, 5.5 / 10.4 mm, 4 % > 20 mm. Recall after a true exit 0.98, delay 2 (N = 3) / 9 (N = 10) steps | §3 |
| latch after a true exit | 0.95–1.00 within 60 steps, median 9 steps, on every driver; CLEAR-start envs latch 1.000 (297 envs × 6 drivers) — B4 reproduced on this harness | §2.1 |
| take-over transient | 4 of 24 PARTIAL envs (seed 12345) exit within 15 steps under EVERY driver — the same envs — because the OSC's re-pointing at take-over moves the view; 5–6 of each driver's 13–28 successes are this. Beyond it: D1 0.224, D3 0.209, D3- 0.119, D4 0.294, D5 0.328 | §2.1 |
| reproducibility | the student-fed settle is not bit-reproducible (STEP49 §9) but the PARTIAL-start populations are the same size per seed across all 12 runs of a seed (24 / 27–28 / 21) and the A/A on five drivers reproduces success to 0–2 envs and false exits to 0.01 | §2.4 |
| my own errors this step | (i) the oracle's self-check bar was set in vf units (1e-6) and FAILED at 128 envs on a one-pixel silhouette flip (1.2e-4 = 1 px of an 8,000-px footprint); the 8-env smoke had passed it by luck — bar re-set in pixels (≤ 1.5 px), now 0.000 px on every seed. (ii) That abort was a `SystemExit`, which the script's `except Exception` did not catch, so Isaac hung on shutdown for 10 min with the chain waiting — the handler is now `BaseException`; the pre-existing `ABORT` paths (cross-check (a), the vf evaluator) had the same latent hang. (iii) STEP50 §3 said "(n) below is committed on the outcome"; nothing had been committed until this step | §5 |

---

## 1. Task 4 — (o) and (n), committed alone

`git show c4195b7ae`: one file, `PERCEPTION_CONTROL_STRATEGY_V3_2026-09-03.md`, +61 lines after (l′). (o) carries the contract (action = any 2-D tangential velocity on the viewing sphere; executor = OSC pointing + range barrier + joint-bound projection + rate CBF, returning the executed velocity; no trajectory in the contract), the four co-primaries with bars, and the reason for the re-pin. (n) carries the STEP49 §5 sequence with J6 FREE, the (o) numbers by cell, the three measured limits (barrier-as-bound, j4 at its bound regardless of the projection with the task-3 pre-registration marked FALSE, tight 0.70–0.73), B4, and the two [unmeasured] items handed to AP-2. The brief's condition "if 2 and 3 hold" is met on (o)'s outcome (LIVE-zone 0.971–0.980 ≥ 0.95 at A = 0.30 with the projection) and not on task 3's j4 mechanism; item 4 of the brief lists "j4 behaviour" among (n)'s contents, so it is in (n) as a limit, not hidden.

---

## 2. AP-2 — six drivers on the (o) executor, K = 3

### 2.0 What was run, and the choices that were mine

`ap1_osc.py --mode ap2 --driver {circle,spiral,cue,cue_neg,memory,oracle}`, the STEP50 wall-aware cell's executor exactly (A = 0.30 → |v| = 0.0140 m/s = 0.47 mm/step, K = 3 leaves, full 0.9 envelope, J6 free, barrier 5 %, kp 1.0, wmax 0.12, ×4 raster), student `student-gate-base-rd1d` in the loop, 128 envs × 3 seeds × 6 drivers = 18 rollouts of 360 steps (settle 90 under student-fed v5-S, drive to 300 steps after take-over, hold 60), 43–51 s of rollout each, 16 min for the chain. `run_ap2_step51.sh`, `aggregate_ap2.py`, `ap2_detector.py`; `p3_results/ap2/` (`ap2.npz`, `adapter.npz`, `per_env.npz`, `wall_exec.npz`, `ap1_osc.json`, `log.txt` per cell; `aggregate.md/.json`, `detector.md`).

The brief pinned the rows and the metrics; the pin's text was not on disk (it was conversational), so these are the definitions I chose, on the record:

- **The driver stops an env on the TRUE exit** (analytic vf ≥ 0.90 of the last rendered state, one step latent) and the OSC holds it at A = 0; the deployment detector ((n)'s candidate, the claim run-length) is **scored** on the same trajectory as "false exits" and does not steer. This keeps the driver table a clean executor comparison and answers the detector question on the same runs (§3). Had the driver stopped on the detector, 75 % of PARTIAL trajectories would have stopped at vf ≈ 0.76 within a few steps and no driver comparison would exist.
- **D3/D3-/D4 read the privileged analytic vf** (the reward signal AP-3 would be trained on) and the executed camera displacement; **D5 reads the leaf geometry** through the label's own evaluator at 16 directions × {2, 5} cm ahead, re-planning every 5 steps, greedy (it takes the best probe, keeps its heading when none improves). None sees the executor's walls.
- D3: every 10 steps, keep the heading if vf rose since the last decision, else turn +90°; D3-: the same rule negated. D4: least-squares gradient of vf over the last 30 executed displacements in the current tangent basis, followed when |∇vf| > 1 /m, else the heading is kept. D3/D3-/D4 turn +90° when 10 steps produced < 20 % of the nominal travel (a wall gives the cue nothing to read). D2: the circle with ω(t) = ω₀ / (1 + t/2.5 s), radius growing linearly. All headings start at +rt (the circle's phase 0).
- **The pinned 150-step horizon scores the table; the drive continues to 300 and the 300-step success is one information column.** 150 steps is 7 cm of nominal travel — below the p90 of the nearest-CLEAR distance (12 cm, STEP45 §2.3).
- HIDDEN-start (vf ≤ 0.10 at take-over, 14–15 per driver pooled) is excluded from every column but its own; CLEAR-start (297) holds at A = 0 from take-over and serves as the latch control.
- The oracle probe keeps the target's PIXEL (the minimal rotation from the current ray to the new one), not the boresight: the executor's pointing is slow (θ 16–20° while driving, STEP49 §2.2), so a probe that re-pointed at the target would score poses the executor never reaches. At radius 0 the probe pose is the current pose exactly — the self-check, ≤ 1.5 px on 128 × 32 poses, 0.000 px on every seed.

### 2.1 The driver table (pooled over 3 seeds; `p3_results/ap2/aggregate.md`)

| driver | PARTIAL n | **success in 150** | transient (≤ 15) / beyond | success beyond the transient | success in 300 | t_exit med / p90 | path to exit med | exec/cmd med (p10) | false exits (vf then) | would-be latch err med / p90, > 20 mm | latch after exit (delay) | Δvf on failures | turns med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 circle | 72 | **0.278** (20) | 5 / 15 | 0.224 | 0.417 (30) | 79 / 127 | 43.2 mm | 0.824 (0.562) | 0.722 (0.77) | 5.4 / 10.5 mm, 0.04 | 1.000 (9) | −0.053 | 0 |
| D2 spiral | 73 | **0.288** (21) | 5 / 16 | 0.235 | 0.466 (34) | 75 / 124 | 42.5 mm | 0.845 (0.564) | 0.726 (0.77) | 5.5 / 11.5, 0.04 | 0.952 (9) | −0.051 | 0 |
| D3 cue-follower | 72 | **0.264** (19) | 5 / 14 | 0.209 | 0.333 (24) | 78 / 128 | 46.0 mm | 0.891 (0.735) | 0.750 (0.77) | 5.9 / 11.4, 0.04 | 1.000 (9) | −0.014 | 20 |
| D3- sign control | 72 | **0.181** (13) | 5 / 8 | 0.119 | 0.306 (22) | 24 / 108 | 20.0 mm | 0.844 (0.661) | 0.722 (0.77) | 5.9 / 12.1, 0.08 | 1.000 (9) | −0.017 | 20 |
| D4 memory ascent | 73 | **0.342** (25) | 5 / 20 | 0.294 | 0.562 (41) | 70 / 140 | 42.1 mm | 0.857 (0.604) | 0.795 (0.74) | 6.3 / 10.7, 0.03 | 0.960 (9) | +0.055 | 3 |
| D5 greedy oracle | 73 | **0.384** (28) | 6 / 22 | 0.328 | 0.575 (42) | 67 / 137 | 41.6 mm | 0.883 (0.487) | 0.795 (0.74) | 6.2 / 11.3, 0.05 | 0.964 (9) | +0.083 | 0 |

Per-seed success spans: D1 0.190–0.407, D2 0.190–0.429, D3 0.167–0.407, D3- 0.143–0.222, D4 0.238–0.500, D5 0.292–0.429 (populations 24 / 27–28 / 21 per seed, quantised at ≈ 0.04). CLEAR-start latch 1.000 in all 18 cells; HIDDEN-start exit 0–0.07.

**Reading, in the order the brief asked for.** D3 against D3-: 19 vs 13 pooled, reproduced 19 vs 13 in run 1 — the vf change over 10 steps is informative (following its sign beats following its negation by 6 envs, 3× the A/A band). D3 against D1: 19 vs 20 — following it memorylessly is worth nothing over a blind orbit: the executor's transient and walls, and the cue's own quantisation floor (STEP45: 0.02–0.05 per 0.05 rad, the 10-step baseline here is 0.013 rad), turn most decisions into turns (20 per env in 300 steps = two thirds of the decisions). D4 against D1: 25 vs 20 at 150 (edge of the band), **41 vs 30 at 300** (clear), and D4 is the only non-oracle driver whose failing envs end with a HIGHER vf than they started (+0.055; the orbit's failing envs end 0.05 lower — it drives away as often as toward). D5 sets the ceiling: 0.384 at 150, 0.575 at 300, 42 mm of path on its successes. **The ceiling is low because the budget is:** 150 steps buys 7 cm nominal and 4–6 cm executed; the nearest CLEAR viewpoint is 4.4 cm away at the median and 12 cm at p90 (STEP45 §2.3 at K = 6; K = 3 is easier but the same order). At 300 steps the oracle still fails 43 % — the remaining envs need more than 14 cm or the direction the walls forbid (§2.3).

The transient: the OSC's take-over re-pointing alone clears 4 of 24 PARTIAL envs in seed 12345 (ids 32, 55, 66, 98 under all six drivers), 5–6 of every driver's successes pooled. That is free recovery from the pointing controller's first 15 steps, and it is inside every row equally; the "beyond" column is the drivers' own contribution.

### 2.2 The executor under the drivers — (o) holds on every row

| driver | in_view | LIVE-zone | range band | r/r0 min / max | inter-arm min | exec/cmd mean | fully blocked steps | walls/step | wall share j2 / j3 / j4 / j5 |
|---|---|---|---|---|---|---|---|---|---|
| D1 | 1.000 | 1.000 | 24/24, 27/27, 21/21 | 0.918 / 1.063 | 0.411–0.419 m | 0.812–0.827 | 0.001–0.003 | 0.84–0.95 | 0.11–0.24 / 0.00 / 0.65–0.74 / 0.01–0.04 |
| D2 | 1.000 | 0.984–0.996 | all | 0.917 / 1.065 | 0.400–0.411 | 0.820–0.847 | 0.000 | 0.88–0.95 | 0.15–0.25 / 0.00–0.02 / 0.60–0.73 / 0.00–0.01 |
| D3 | 1.000 | 1.000 | all | 0.917 / 1.056 | 0.418–0.428 | 0.863–0.890 | 0.003–0.022 | 0.83–0.94 | 0.32–0.36 / 0.11–0.13 / 0.31–0.42 / 0.02–0.05 |
| D3- | 1.000 | 1.000 | all | 0.918 / 1.068 | 0.418–0.434 | 0.826–0.857 | 0.008–0.012 | 0.84–1.01 | 0.33–0.36 / 0.09–0.12 / 0.41–0.50 / 0.01–0.03 |
| D4 | 1.000 | 0.995–1.000 | all | 0.918 / 1.056 | 0.416–0.435 | 0.791–0.812 | 0.004–0.042 | 0.91–1.04 | 0.37–0.44 / 0.11–0.17 / 0.28–0.43 / 0.05–0.09 |
| D5 | 1.000 | 0.998–1.000 | all | 0.917 / 1.056 | 0.419–0.422 | **0.692–0.805** | **0.003–0.131** | 1.06–1.23 | 0.43–0.55 / 0.12–0.19 / 0.28–0.44 / 0.13–0.20 |

Every (o) bar passes on every cell. j4 remains the dominant wall for the orbit drivers (0.60–0.74 of wall hits), as in STEP50 §3; the cue and ascent drivers, which turn, spread the walls over j2/j3/j4. The oracle is the most blocked: knowing where CLEAR is and not where the walls are, it commands into them (13 % of its steps fully blocked on seed 12345, exec/cmd p05 0.49). **That is the AP-3 observation-contract result in one number: a policy that does not observe executed-vs-commanded would be the oracle's worse half.**

### 2.3 Where the walls are (STEP50 §3's map, under the drivers)

Unchanged in structure from STEP50: the +rt / +up half of the sphere is j4-limited at 0.74–0.91 executed/commanded, the −rt / −up half (the phases pointing back toward the box) is j2/j3-limited down to 0 executed velocity. The drivers that turn on the stuck rule (D3/D3-/D4) recover from full blocks within 10 steps by construction; the oracle does not turn and keeps its 13 %.

### 2.4 A/A — run 1 against run 2

Run 1 (`p3_results/ap2_run1/`, drive 150, no adapter dump; the oracle cells aborted on the mis-set self-check bar, §5) and run 2 are the same 15 configurations with a fresh student-fed settle each. Pooled successes at 150: D1 20/72 vs 20/72, D2 20/72 vs 21/73, D3 19/72 vs 19/72, D3- 13/72 vs 13/72, D4 23/72 vs 25/73; false exits within 0.01; PARTIAL populations 24/27/21 vs 24/27–28/21. **The band is ±2 envs pooled**, and it is what the §2.1 reading uses. The rows are not trajectory-paired (STEP49 §9); the START populations are the same targets, leaves and seeds.

---

## 3. The CLEAR detector, read on 435 PARTIAL trajectories (`p3_results/ap2/detector.md`)

| run-length N | false exits | vf at the fire med / p10 / p90 | by start-vf bin 0.1–0.5 / 0.5–0.7 / 0.7–0.9 | student error at the fire med / p90 | **would-be latch error med / p90, > 10 mm, > 20 mm** | recall after a true exit, delay |
|---|---|---|---|---|---|---|
| 3 | **0.752** (327) | 0.76 / 0.50 / 0.88 | 50/141, 88/102, **189/192** | 5.8 / 10.7 mm | **6.0 / 11.4 mm, 0.13, 0.05** | 0.984, 2 steps |
| 10 | **0.664** (289) | 0.75 / 0.52 / 0.88 | 41/141, 75/102, 173/192 | 6.0 / 10.9 | 5.5 / 10.4, 0.12, 0.04 | 0.976, 9 steps |

Driver-independent within 0.08 (0.72–0.80 at N = 3), so this is the student, not the trajectory. **The claim run-length is a "the student sees enough of the target" detector, and it saturates at vf ≈ 0.75**: it fires on 98 % of envs that start at 0.7–0.9 within a few steps, on 86 % of those at 0.5–0.7, and on a third of those at 0.1–0.5. What it delivers there is a latch 3× worse than on a CLEAR view (6.0 vs 1.6–2.1 mm median) with a 5 % tail beyond the 20 mm gate — against 0 / 686 on CLEAR views (STEP49 B4). Raising N to the latch's own 10 removes 12 % of the fires and improves nothing else (the tail stays at 4 %). `T_range` is not the lever here either — c_hat is 0.999 on these frames, as STEP39 found for the border case.

What this settles for (n)'s two [unmeasured] items: the RECOVER stop cannot be "CLEAR" if the claim run is the signal — it will stop at PARTIAL on three quarters of the trajectories. The choice is (a) accept it — RECOVER stops when the student claims, the latch takes 6 mm median and the 20 mm gate rejects the 5 % tail (the gate exists for exactly this, STEP48 §1), and the orbit is then only ever needed for the 0.1–0.5 starts and HIDDEN; or (b) require a visibility signal the student does not emit — the visible-pixel count against the expected footprint at the claimed range is the observable candidate (the D1d mask already counts the pixels; the footprint is `n_fp` of the label rule). Neither is measured as a stop; both are one harness flag away (`--exit-claims` is the detector, the stop-on-detector variant is not built).

---

## 4. Files

Modified: `scripts/rsl_rl/ap1_osc.py` — `OSC.step` takes per-env `dirs` (B,2) and `amp` (B,) (the sweep path is **bit-identical**: A/A of `wall_j6free_A0.30_seed12345` after the refactor, every array and every JSON scalar equal); `--mode ap2`, `Driver`, the oracle probe with its pixel self-check, the adapter dump (`adapter.npz`, asserted aligned with the AP-2 log), the `--ap2-horizon` scoring, `except BaseException` before `os._exit`. New: `scripts/rsl_rl/run_ap2_step51.sh`, `aggregate_ap2.py`, `ap2_detector.py`. Results: `p3_results/ap2/` (18 cells, 114 MB), `p3_results/ap2_run1/` (15 cells, 46 MB, the A/A control), `p3_results/ap2_chain.log`, `ap2_run1/chain.log`. Committed: the strategy document only (`c4195b7ae`). Everything else on `dev/hw-mainset` is uncommitted, as before; `freeze/sim-v1` untouched.

## 5. Retractions and corrections

- **Mine, this step.** The oracle self-check bar (§0, item "my own errors"): wrong units, re-set in pixels; the 8-env PASS at 1e-6 was luck. The `SystemExit` hang: fixed for every ABORT path in `ap1_osc.py`, not only the new one. STEP50 §3's "(n) below is committed on the outcome": it was drafted there and committed here.
- **STEP50 §3, on the record again**: task 3's pre-registered mechanism (j4 time-at-bound < 20 %) is FALSE; (n) carries it as a measured limit. The outcome bar (LIVE-zone ≥ 0.95) passed.
- **Not a retraction, a boundary**: STEP45's nearest-CLEAR distances are at K = 6; AP-2 ran at K = 3, and I have not re-measured the map at K = 3. The budget argument in §2.1 uses the K = 6 numbers as an upper bound on the K = 3 distances.

## 6. What I would put to you next (not started; STOP as briefed)

1. **AP-3's contract needs executed-vs-commanded in the observation** — the oracle's 13 % blocked steps are the measurement (§2.2). (o) already says so; this is the number behind it.
2. **The budget is the lever, not the driver.** At 150 steps even the oracle is at 0.38; at 300 it is 0.58 and memory ascent is at 0.56. Either the horizon (a RECOVER that lasts 10 s, not 5) or the speed (A above 0.30 fails LIVE-zone unaware; with the projection it is unmeasured) is where the next 20 points are. A learned policy cannot beat the oracle by much at 150 on this executor.
3. **Decide the stop** (§3, (a) or (b)). If (a), the orbit's job shrinks to the 0.1–0.5 starts and HIDDEN, and D4 at 300 steps is the scripted baseline a policy has to beat (0.56). If (b), build the pixel-count visibility signal and re-run the detector table — CPU on `adapter.npz` for the count, a rollout for the stop.
4. **Free recovery from the take-over transient (4 of 24)** is real and belongs to the pointing controller; if the RECOVER trigger fires early, TRACK's own re-pointing already does a sixth of the work.
