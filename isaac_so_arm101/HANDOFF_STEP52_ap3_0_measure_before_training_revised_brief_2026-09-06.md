# STEP 52 — AP-3.0 "measure before training", the brief REVISED. Status: PROPOSAL, nothing here has run. Seven measurements, no policy, no retraining; the executor gets ONE edit (a third action dimension, a range SETPOINT inside the band) under bit-identity; the action contract becomes 3-D and (c) decides whether Stage 1 trains the third dimension or masks it. Stage 1's pins are written from the hand-back, not before.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the sim-v1 student, `STUDENT_CKPT`, every sim-v1 spec, `freeze/sim-v1`. Executor = (o) (`c4195b7ae`); student = retrained + D1d (`student-gate-base-rd1d`). Read STEP51 first (AP-2: the budget and the walls bound success, the claim run-length is not a CLEAR detector), then STEP50 §1 (the barrier is a bound, not a setpoint).

---

## 0. What this revises, and why

The brief as drafted is the right shape: it measures the four things AP-2 showed to be binding — the budget/horizon, the walls, the stop signal, the entry pose — before any pin. Six corrections change what is run; one design decision (3-D action) is added on your recommendation and specified so it can be built once.

| # | brief item | correction | why (the record) |
|---|---|---|---|
| 1 | (b), (g) "on the AP-2 adapter logs (free)" | **not free**: `adapter.npz` has no red-mask pixel count, no depth, no image. One re-run of the D4 cells logging `n_red`, `n_fp(r_hat)` and the 8-sector depth histogram online serves both | STEP51 §4, the adapter dump keys |
| 2 | (c) "adds ≥ 10 points of existence" | existence by joint walk is already 100 % (STEP45 §2.3) — the criterion cannot fire. **Existence is defined within a budget** (7 cm = 150 steps, 14 cm = 300). And (ii) gets a wall-aware twin (ii′) so the (i)→(ii) gap does not mix the barrier's cost with the walls' | STEP45 §2.3; STEP51 §2.2 (oracle 13 % blocked) |
| 3 | (d) compares candidate poses with HOME | **the comparator is the take-over poses**: RECOVER starts where TRACK converged, not at the entry pose; `q_left` at step 90 is in every AP-2 `per_env.npz` (free). A better entry pose has to survive TRACK | STEP51 §2.2 (exec/cmd 0.82–0.89 at take-over) |
| 4 | (b) stop-on-vf_hat alone; "0.90 held 10" | **add the one-axis control** (stop-on-claim, the (n) candidate, same protocol) and **a horizon rule** (what the stop does on envs that never reach CLEAR — 43 % even for the oracle at 300). Bars get a quantisation tolerance: one pixel of a 28-px footprint is 0.036 of vf_hat | STEP51 §3; STEP45 §2.2 |
| 5 | (g) "within 45°" on 8 sectors | that is the correct sector OR a neighbour (3 of 8). **Score at 22.5° (same sector), report 45° beside it**, and report coverage (undefined on HIDDEN and border-clipped frames) | — |
| 6 | (f) "below 0.60 → executor/envelope" | keep the 0.70 pre-registration, but **(c)'s budget-limited residual is written down before (f) runs**, so a 0.65 is not charged to the planner. Planner uses the 2 + 5 cm probe rings and EMITS the stop (it is the BC teacher) | STEP51 §2.1 (oracle 0.575 at 300; p90 nearest CLEAR 12 cm at K = 6) |
| + | action space | **3-D, as a range SETPOINT inside the band, symmetric** — §1 | STEP50 §1 (bound ≠ setpoint); rsl_rl sigma runaway on clipped dims (STAGE 3i–3l) |

---

## 1. The action contract — 3-D, specified as one executor edit

**Action** `a = [a₁, a₂, a₃] ∈ [−1, 1]³`. `(a₁, a₂)` = the tangential velocity on the viewing sphere, `|v_tan| ≤ A_max · V_MAX` (unchanged from (o); A_max from (e)). `a₃` = the **range setpoint** `r* = r0 · (0.95 + 0.075 (a₃ + 1))`, i.e. linear on **[0.95, 1.10] r0**; `a₃ = −1/3` holds r0, an untrained policy's `a₃ = 0` drifts +2.5 % (inside the band; no side saturated).

**Executor edit** (`ap1_osc.py --range-setpoint K_R`, default 0 = today's law): `v_rng = K_R (r* − R) fh` enters the task solve (STEP47's pull, aimed at r* not r0) with the barrier |r − r0| ≤ 5 % r0 → **[−5 %, +10 %]** as the guard (the lower bound stays at 0.95; inward stays forbidden). The executor returns the **executed triple** (v_tan executed, and the realised radial rate) beside the commanded one; the policy observes both. `K_R` = 0.5 /s to start, reported as a weight like `rho`.

**Why a setpoint and not an outward velocity.** (i) STEP50 §1: the barrier is a bound, the range rides at 83 % of the way to its edge; an outward *velocity* action pushes on that same barrier and fights it, a setpoint tracked inside the band is the fix STEP50 already named. (ii) An outward-only dimension is half-clipped: its mean sits on the clip whenever the policy wants "don't move out", which is exactly where rsl_rl's entropy term drove per-dim std up without bound on v5-S (STAGE 3i–3l, two runs; a tighter clip made it worse). A symmetric setpoint has no permanently saturated side. (iii) The executed range is then observed like the executed velocity — the contract stays "executed vs commanded".

**Bit-identity.** With `--range-setpoint 0` the code path must reproduce `wall_j6free_A0.30_seed12345` array-for-array (the STEP51 A/A method); with `K_R > 0` and `a₃ ≡ −1/3` it must reproduce the same cell to the pull's own effect only, reported.

**Gate on the third dimension.** Stage 1 trains `a₃` **iff (c)(iii) passes its rule (§2c)**; otherwise `a₃` is masked (`r* ≡ r0`) and the executor keeps the setpoint at r0 — which alone is the STEP50 barrier fix, worth having either way.

**What outward is expected to buy, honestly.** STEP45 places the leaves around the *target*; motion along the ray changes the parallax of an occluder near the target little — outward helps against occluders near the camera. And outward costs the student: the footprint shrinks with range (28 px at 0.35 m, ~14 px at 0.5 m), range accuracy degrades with resolution (P0.5), the latch error follows. (c) carries both sides.

---

## 2. The seven measurements, revised

**Order of execution** (free first, then the one re-run, then the rollouts): (d-comparator) → (c) → [(b)+(g) re-run] → (b) rollouts → (e) → (f) → (a) last, on the executor as pinned.

### (a) One AP episode, watchable — unchanged, with the env pre-chosen

One env, K = 3, D4 at A = 0.30, viewer + wrist window: leaves, vf / vf_hat / c_hat, commanded vs executed arrows (tangential AND radial once §1 is in), the blocked flag, the stop firing; 12-frame contact sheet. **Pick the env from the AP-2 logs**, not at random: one D4 success beyond the transient (seed 12345, env 90 or 92 — STEP51 §2.1) and one failure, two sheets. N = 1 with viewer + student fits (4.9 GB, STEP44). Nothing measured; run it LAST so it shows the executor Stage 1 will use.

### (b) vf_hat — the stop signal, with its control and its horizon rule

`vf_hat = n_red / n_fp(r_hat)`: the D1d red-mask pixel count over the footprint the label rule would count at the claimed range (the raster count, not a closed form — same quantisation). Defined on LIVE frames only (keypoint ≥ 20 px from the border); undefined before the first claim (no `r_hat`).
- **Table 1, from the (b)+(g) re-run** (D4, 3 seeds, 128 envs, `n_red`/`n_fp` logged per frame): |vf_hat − vf| median / p90 **per vf bin** (0.1–0.5, 0.5–0.7, 0.7–0.9, ≥ 0.9), with the footprint size beside each bin. Bar: median < 0.05 per bin **with the bin's one-pixel quantum reported** (0.036 at 28 px, 0.018 at 58 px); a bin whose quantum exceeds the bar is reported, not failed.
- **False-stop rate**: vf_hat ≥ 0.90 held 10 while true vf < **0.85** (one quantum below the threshold; the STEP45 floor). Bar < 2 %. Report recall: fraction of true CLEAR windows the rule fires on, and its delay.
- **Rollout, one axis = the stop** (128 envs, 3 seeds, D4, 300-step drive): row A stop-on-vf_hat (0.90 held 10), row B stop-on-claim (3 consecutive claims — the (n) candidate, STEP51 §3). Latch after the stop: error median / p90, > 20 mm, latch fraction, **and the horizon rule**: an env that has not stopped by 300 steps latches on the best-claim window seen (the (l) latch on the 10-claim window with the smallest base-frame diameter), reported as its own column. Comparator: STEP49 B4 CLEAR-view latch 1.60–2.06 mm, 0 / 686 > 20 mm; STEP51's would-be latch at the claim stop 6.0 / 11.4 mm, 5 % > 20 mm.
- **(p), recorded after the rollout, not before**: stop = the row that meets < 2 % false stops AND ≤ 20 mm p90 at the latch; gate = claim; horizon rule as measured.

### (c) The map at K = 3 under the executor's geometry, with existence *within budget*

From each PARTIAL viewpoint (the AP-2 take-over states, `q_left` at step 90, 72–73 per driver pooled — plus STEP45's grid at K = 3 for density), the nearest CLEAR viewpoint (analytic vf ≥ 0.90, ×4) reachable:
- (i) by joint distance (STEP45's walk),
- (ii) at constant range on the tangential sphere, all directions,
- **(ii′) (ii) restricted to executable directions** — the (o) projection's G-row rule at the current q, 16 directions, executable = exec/cmd > 0.5,
- (iii) as (ii′) with outward radial motion allowed to +10 % r0, inward forbidden.

Report, per variant: **existence within 7 cm and within 14 cm** (the 150- and 300-step budgets at A = 0.30 nominal; also at the executed 0.82–0.89 of nominal), distance median / p90, and the fraction unreachable at all. The gap (i)→(ii) is the barrier's cost; (ii)→(ii′) is the walls'; (ii′)→(iii) is what outward buys. **Also, per variant, the student's expected range error at the CLEAR viewpoint's range** (the STEP46 retrain's error-vs-range curve on the pilot, read at that range) — the cost side of outward.

**Decision, attached:** outward (the `a₃` dimension) is trained in Stage 1 **iff (iii) adds ≥ 10 points of existence within 14 cm over (ii′), or halves (ii′)'s p90 distance, AND the added CLEAR viewpoints' median range keeps the student's expected range error ≤ 1.5× the (ii′) set's**. Otherwise `a₃` is masked and the setpoint stays at r0.

### (d) AP entry pose — comparator first, then the re-selection

- **Free, first**: the executable fraction over the viewing sphere (16 directions, the G-row rule, exec/cmd > 0.5) and its isotropy (min over directions / mean) at the AP-2 **take-over poses** (`q_left` at step 90, 3 seeds × 128) and at HOME. If the take-over poses are already below HOME, the entry pose is not the lever and (d) stops there with that number.
- Otherwise the STEP33 selection re-run with the second criterion, subject to the box framed 100 % and the REST clearance: top 3 beside HOME, both criteria, executable fraction averaged over the box grid (it is target-dependent).
- **Decision, attached**: adopt iff the executable fraction at the *take-over poses reached from it* (a D1r2-style settle from the candidate, N = 128, 3 seeds, then the fraction at step 90) rises ≥ 20 points over today's, framing intact; TRACK re-validated on it (in_view, tight<15 vs D1r2n128) before use.

### (e) A_max — 5 minutes, unchanged

A = 0.45 with the projection, 3 seeds, K = 3: LIVE-zone ≥ 0.95, range band on every env, in_view ≥ 0.99, inter-arm ≥ 0.20 m. Pass → A_max = 0.45; fail → 0.30. A_max is a bound on the policy's `|(a₁, a₂)|`, not a behaviour. Note: what failed LIVE-zone unaware at 0.45 (0.908–0.916) is the pointing lag (kp 1.0, wmax 0.12) at speed, not a wall — the projection may or may not rescue it; either answer is a number.

### (f) The executor-aware ceiling — the BC teacher

A gradient planner on analytic ×4 vf: finite-difference gradient at 16 directions on the **2 cm and 5 cm rings** (a 2 cm difference is zero inside deep-PARTIAL plateaus; the STEP51 probe already does both), each direction weighted by its executable fraction from the G-row rule, step along the feasible gradient, re-plan every 5 steps; **emits `a₃` if (c) unlocked it** (choose r* among {0.95, 1.00, 1.05, 1.10} r0 by the same probe), **and emits the stop** ((p)'s rule). 300 steps, 128 envs × 3 seeds, K = 3, AP-2 protocol, scored at 150 and 300 with the A/A band (±2 envs pooled, STEP51 §2.4). Replaces D5 as the ceiling.

**Pre-registered**: ≥ 0.70 at 300. **Written down before it runs, from (c)**: the fraction of PARTIAL starts with no CLEAR within 14 cm executed under (ii′)/(iii) — that fraction is the budget's, not the planner's. Below 0.60 after subtracting it → the residual is executor/envelope; report which joint/direction by the wall map, and Stage 1's target is reset to the measured ceiling. Comparators: D5 greedy oracle 0.575 at 300 with 13 % blocked steps, D4 0.562.

### (g) The occluder map — validated, then decided by the ablation, not here

From the (b)+(g) re-run: per frame, the depth-buffer pixels inside the expected footprint that are nearer than the claimed range by more than the label's tolerance → 8-sector histogram in the tangent frame (the OSC's rt/up basis projected into the image). Validation against the TRUE leaf geometry (the discs' centres projected, weighted by their occluding pixel count): **estimated direction within 22.5° of the truth (same sector) — bar ≥ 0.85 of PARTIAL frames**; within 45° reported beside it; coverage reported (HIDDEN and border-clipped frames excluded, their fraction stated). Pass → the map is in the observation of the history+map arm of Stage 1's ablation; it is **not** required — the ablation decides whether it helps recovery, which correlation with the leaves cannot.

---

## 3. Costs

| item | build | run |
|---|---|---|
| §1 executor edit + bit-identity | ~1 h | 1 cell (90 s) + 1 cell for the pull's effect |
| (d) comparator | CPU, minutes | — |
| (c) map | ~2 h (the STEP45 walker + the STEP51 probe, four variants) | GPU ×4 raster, ~10–20 min |
| (b)+(g) re-run | ~1 h (two `_push`es, the sector histogram) | 3 cells, ~3 min |
| (b) rollouts | ~1 h (the stop rules, the horizon rule) | 6 cells, ~6 min |
| (e) | 0 | 3 cells, ~5 min |
| (f) | ~2 h on the STEP51 probe | 3 cells, ~4 min |
| (a) | ~1 h | 2 episodes |

One Isaac process at a time; ~2 h of GPU wall in total, ~8 h of build.

## 4. Amendments to record after the hand-back

- **(p)** stop = the (b) row that meets its bars; gate = claim; horizon rule as measured.
- **(q)** the action is 3-D `[tan-x, tan-y, r*]`, r* a setpoint on [0.95, 1.10] r0 tracked inside the barrier; the executor returns the executed triple; `a₃` trained iff (c)'s rule; A_max from (e); horizon = 300 steps (10 s) — **a horizon, not a rate, is the pin** (oracle 0.38 at 150 vs 0.58 at 300).

## 5. Standing rules (unchanged, one added)

Bit-identity on any executor edit (the STEP51 A/A method: every array of a reference cell); the A/A band is ±2 envs on 72-env pools — not to be applied to a single cell; 3 seeds; one-axis controls; every bar in units that carry their scale (px with the footprint size, vf with its quantum, mm with the range); **pre-registrations written into this file before the cell runs**, budget-limited residuals included.

## 6. Hand-back

The episode + two sheets; the vf_hat table with quanta, the stop rollout (two rows + horizon column) and (p); the map table (four variants, existence within 7/14 cm, distances, student error-vs-range) with the two decisions; the take-over-pose executable fraction, then the pose table and its decision; A = 0.45; the ceiling with (c)'s residual subtracted; the occluder-direction accuracy at 22.5° / 45° with coverage. STOP — Stage 1's pins ((q), the observation set, the target, the horizon) are written from these.

## 7. On the second opinion, for the record

Agreed: the occluder map is gated by the ablation, not by (g); A_max is a bound; outward must be measured before PPO because it changes the action space. Added here: outward as a *setpoint* (not a velocity) for the two reasons in §1; the student's error-vs-range as the cost side of (c)'s rule; the horizon as a Stage 1 pin. The "95 % / 90 % complete" figures are not verifiable from the record and are not adopted; the substantive claim — the architecture questions are closed, the remaining ones are quantitative — matches STEP45–51.
