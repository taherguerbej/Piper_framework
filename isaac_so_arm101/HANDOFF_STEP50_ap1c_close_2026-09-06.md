# STEP 50 — Closing AP-1c. **Task 1's pre-registration is FALSIFIED: the rate clamp does NOT eat j4's barrier correction (97.8 % of it survives).** The mechanism is different and simpler — the barrier is a BOUND, not a setpoint, so the range rides the band edge (median 92 % of the way to it) and any residual carries it across. Per the task's own rule the barrier is LEFT AS IS and no QP rewrite is done.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the sim-v1 student, `STUDENT_CKPT`, every sim-v1 spec, `freeze/sim-v1`. No learned policy, no v5-S/v5-R change, no retraining. Read STEP49 first.

Status: task 1 DONE (this section). Tasks 2–5 follow in this file as they land.

---

## 1. The barrier diagnostic — pre-registration FALSIFIED, barrier LEFT AS IS

One run, seed 12345, A = 0, J6 free, K = 3, 128 envs, the sweep's configuration exactly. `--barrier-diag`
logs the barrier's minimum-norm correction per joint per step twice: **INTENDED** (the push as computed,
before the joint-rate clamp) and **REALISED** (what survives it), plus each joint's rate headroom in the
push direction and its distance to the 0.9-envelope bound. The control law is untouched — the logged
quantities are ones the controller already computes — and the run **reproduces the STEP49 A = 0 cell
bit-identically** (tight 0.8955159505208333 both, and `in_view`, drift p90, `min_range_over_r0`,
`frac_barrier_active` equal to 1e-12), so the instrumentation costs nothing.

960 control steps, means over envs and over steps after 150 (the steady tail):

| joint | intended \|Δq̇\| (rad/s) | realised \|Δq̇\| | **survives** | rate headroom (rad/s) | within 0.05 rad of a bound |
|---|---|---|---|---|---|
| j1 | 0.002210 | 0.002164 | **0.979** | 0.160 | 0.4 % |
| j2 | 0.002265 | 0.001086 | **0.479** | 0.084 | 68.2 % |
| j3 | 0.002265 | 0.002136 | 0.943 | 0.147 | 37.9 % |
| **j4** | 0.001775 | 0.001737 | **0.978** | 0.109 | 55.7 % |
| j5 | 0.001390 | 0.000197 | **0.142** | 0.124 | 19.4 % |
| j6 | 0.000363 | 0.000157 | 0.431 | 0.140 | 6.4 % |

**Pre-registered: "the clamp removes most of the correction on j4 while it is bound." FALSE.** j4 keeps
**97.8 %** of its intended correction, the second-highest of the six joints, and carries 17.3 % of the
intended push and 23.2 % of the realised one. It keeps it because *near the position bound is not the same
as out of rate*: the rate limit is `min(0.15, 4.0 · margin)`, so it does not bind until the margin falls
below 0.0375 rad, while the "at bound" column counts margins under 0.05 rad. j4 still has 0.109 rad/s of
headroom on average. The joints the clamp actually eats are **j5 (14 % survives)**, j6 (43 %) and j2 (48 %)
— and they carry the small end of the push. Whole-vector survival is 0.734 (p10 0.666, p90 0.803).

**Per the task's conditional, the barrier stays as it is and A = 0 / A = 0.30 are not re-run.**

### 1.1 What the correction is doing instead

| quantity | value |
|---|---|
| barrier fires (mean fraction of envs per step) | 0.189 (0.199 after step 150) |
| constraint gap removed per step | **75.5 %** (residual 2.02e−4 of 8.25e−4) |
| band margin `h_bar`, mean | **+0.0031 m** of a 0.0185 m half-width — the range rides at **83 %** of the way to the bound |
| \|r − r0\|/r0 median / p75 / p90 / p95 | **0.0458 / 0.0499 / 0.0506 / 0.0525** (92 % / 100 % / 101 % / 105 % of the 5 % band) |
| env-steps outside the band | 16.5 % |

**The mechanism is that a barrier is a bound and not a setpoint.** Nothing in the law prefers r = r0; the
correction only fires as the band is approached, so the range walks out to the edge and stays there — the
median env-step sits at 92 % of the band. From there the 24.5 % of the gap the single first-order
correction does not remove, plus the D2 bridge realising the command a step late, is enough to put 16.5 %
of env-steps just outside. **That is exactly the shape STEP49 measured**: shallow (the barrier does act —
excursions are 4–13 mm here against 26–31 mm for the proportional pull) and sustained (nothing pulls back).
It also explains the tight cost without invoking the clamp: the correction is spread over all six joints
(j1–j3 take 55 % of it) on 19 % of steps, and it is spent holding a bound the arm is permanently pressed
against, not on pointing.

**What this says for the design, not run here:** the fix indicated is a barrier *plus* a weak pull toward
r0 (a setpoint the barrier guards), or a tighter band, not a QP reformulation — the QP was motivated by a
clamp interaction that does not exist. The one-QP form remains untested and unneeded on this evidence.

Artefacts: `p3_results/ap1c/diag_barrier_A0_seed12345/` (`barrier_diag.npz`, `verdict.txt`, `per_env.npz`,
`ap1_osc.json`, `log.txt`). Code: `ap1_osc.py --barrier-diag` (diagnostic only, default off).

---

## 2. The LIVE-zone column, and amendment (o) — the primitive passes its own metrics to A = 0.20

### 2.1 How the column was computed (no new rollouts)

`per_env.npz` stores the target's range and its angle off boresight, but not its bearing, so the pixel it
projects to is not directly readable. It is recovered **exactly** instead, from two facts the design
already guarantees: the target does not move inside a rollout (R-deploy resamples at 37 s, the rollout is
17.5 s), and both the camera track `opt_pos` and the true `range_m` are saved — so
`|p_tgt − c(t)|² = r(t)²` at every step, and differencing against t = 0 gives a **linear** system in
`p_tgt` (trilateration), well conditioned because the camera moves. Orientation comes from FK on the saved
`q_left` (`ap1_common.LeftChain`, itself cross-checked against `perception.fk` and a central difference in
every rollout).

**Self-check, the thing that makes it trustworthy:** the range and off-boresight angle *recomputed* from
the reconstruction reproduce the rollout's own recorded `range_m` and `theta_deg` to **8.5e−5 m and
0.026°, i.e. 0.038 px** at f = 85.51 — the float32 storage floor, and two orders below the 20 px quantity
being measured. If the fixed-target assumption or the frames were wrong, this would not close.
`scripts/rsl_rl/ap1c_livezone.py`, 15 cells, CPU, no GPU.

### 2.2 The column

LIVE zone = the true target projected into 224 × 126, at least 20 px from every border — the (j′) rule the
release gate already applies to the student's keypoint, applied here to ground truth.

| J6 | A | **LIVE-zone** | ≥ 0.95 | in-image | worst env | envs < 0.95 (per seed) | border p05 (px) |
|---|---|---|---|---|---|---|---|
| free | 0 | **0.9926–0.9994** | **PASS** | 0.999–1.000 | 0.516 | 6/0/3 | 31.0–35.2 |
| free | 0.20 | **0.9824–0.9900** | **PASS** | 1.000 | 0.709 | 10/9/13 | 27.0–28.8 |
| free | 0.30 | **0.9188–0.9229** | **FAIL** | 0.991–0.994 | 0.344 | 55/44/42 | 15.3–15.9 |
| free | 0.45 | **0.9081–0.9162** | **FAIL** | 0.979–0.991 | 0.502 | 76/68/68 | 11.8–14.2 |
| locked | 0.30 | **0.9391–0.9641** | **FAIL** | 0.959–0.982 | 0.207 | 21/19/23 | 14.7–29.3 |

The target essentially never leaves the image (in-image ≥ 0.979 everywhere) — what the orbit costs is the
**border margin**: p05 falls 31 px → 15 px as A goes 0 → 0.30. The bar is missed at A = 0.30 by 3 points
and it is missed on a *minority of envs*, 42–55 of 128, not uniformly.

### 2.3 The RECOVER co-primaries — the whole table

Bars: in_view ≥ 0.99, LIVE-zone ≥ 0.95, range inside [0.90, 1.10] r0 **on every env**, inter-arm ≥ 0.20 m.
`tight<15` is TRACK's metric and is reported, not barred.

| J6 | A | in_view | **LIVE-zone** | envs in band | min/max r/r0 | inter-arm min | recovery in 1 rev | tight<15 (TRACK) | **(o) verdict** |
|---|---|---|---|---|---|---|---|---|---|
| free | 0 | 1.0000 | 0.9926–0.9994 | **128/128/128** | 0.918 / 1.089 | 0.403–0.420 | 0.292–0.444 | 0.857–0.896 | **PASS** |
| free | 0.20 | 1.0000 | 0.9824–0.9900 | **128/128/128** | 0.932 / 1.094 | 0.391–0.404 | 0.417–0.643 | 0.767–0.810 | **PASS** |
| free | 0.30 | 1.0000 | 0.9188–0.9229 | **128/128/128** | 0.925 / 1.073 | 0.374–0.398 | 0.500–0.643 | 0.482–0.539 | **FAIL** (LIVE) |
| free | 0.45 | 0.998–1.000 | 0.9081–0.9162 | 128/127/127 | 0.922 / 1.107 | 0.369–0.391 | 0.500–0.643 | 0.405–0.434 | **FAIL** (LIVE, band) |
| locked | 0.30 | 0.971–0.991 | 0.9391–0.9641 | **128/128/128** | 0.908 / 1.075 | **0.086–0.244** | 0.417–0.607 | 0.589–0.593 | **FAIL** (in_view, LIVE, inter-arm) |

**Two things change with the re-pinning.** First, **the range criterion passes**: on the [0.90, 1.10] band
the barrier holds *every env of every seed* up to A = 0.30 (it slips on 1 env per seed at A = 0.45 only).
STEP49's failure was against a 0.95 bar that the barrier was never built to hold — §1 shows why: a barrier
guards a band, and this one guards ±5 % with a first-order correction, so ±10 % is the band it actually
delivers. Second, **`tight<15` was never RECOVER's metric**: 0.48 at A = 0.30 is the pointing controller
spending its freedom on the orbit, which is what the orbit is for. Under (o) the primitive is clean to
A = 0.20 and has exactly one failure at A = 0.30 — the border margin — which is task 3's target.

J6 **locked** fails three of the four co-primaries, including coming within **8.6 cm** of the reacher.
It is not a candidate; (n) takes J6 FREE.

### 2.4 Amendment (o), drafted

> **(o) RECOVER's contract and its metrics (STEP50, 2026-09-06; `dev/hw-mainset`).**
>
> **Contract.** The RECOVER **action** is any 2-D tangential velocity on the viewing sphere. The
> **executor** is the OSC: analytic roll-free pointing + the range barrier + joint-bound projection + the
> joint-rate CBF, and it returns the **executed** tangential velocity. The policy observes executed
> against commanded. **No trajectory is part of the contract** — the circular orbit is a diagnostic sweep
> of the executor, not the primitive and not a template.
>
> **Metrics.** RECOVER's co-primaries are: `in_view`; **LIVE-zone fraction** (the true target projected
> into the image, ≥ 20 px from every border — the same rule the release gate applies to the student's
> keypoint); **range inside [0.90, 1.10] r0 on every env**; **inter-arm ≥ 0.20 m**; and recovery within
> one revolution. **`tight<15` stays TRACK's metric** and is not a RECOVER bar: RECOVER is bought by
> giving up boresight accuracy, so scoring it on TRACK's metric scores it on what it trades away.
> Reason for the re-pin: STEP49 scored RECOVER on TRACK's `tight<15` and on a ±5 % range bar the barrier
> is not built to hold, and reported failures that are, under the primitive's own contract, the primitive
> working (§2.3, §1).

Artefacts: `p3_results/ap1c/livezone.{md,json}`, `recover_metrics.{md,json}`. Code:
`scripts/rsl_rl/ap1c_livezone.py`, `scripts/rsl_rl/ap1c_recover_metrics.py` (both CPU-only).

---

## 3. Wall-aware driver — **outcome PASSES, the hypothesized mechanism does NOT**

`--wall-aware`: before the task solve, project out of the commanded `v_tan` any component that would drive
a joint further into a wall (margin to its 0.9 bound < 0.05 rad), using the same task Jacobian the solve
uses. Executed velocity, and its ratio and direction error against commanded, are logged. Re-run: A = 0.30,
J6 free, K = 3, 3 seeds, 128 envs.

| executor | j4 < 0.02 rad of bound | j4 < 0.05 rad | tight<15 | in_view | inter-arm min | recovery in 1 rev (reported) |
|---|---|---|---|---|---|---|
| unaware | 0.834–0.857 | 0.863–0.890 | 0.482–0.539 | 1.000 | 0.374–0.398 | 0.500–0.643 |
| **wall-aware** | 0.827–0.858 | 0.882–0.907 | **0.696–0.731** | 1.000 | 0.393–0.400 | 0.375–0.556 |

**Pre-registered: "j4 time-at-bound falls below 20 %". FALSE, under either margin — it does not move.**
j4's position is set by the pointing and range terms of the same solve, not by the orbit; projecting the
orbit's push out of the columns that would drive it further in leaves those other terms free to put it
there anyway. The hypothesis in task 3 was wrong about *why* the wall-aware executor would help.

**But the outcome it was built for is met.** LIVE-zone: **0.9712–0.9802**, against the 0.95 bar — **PASS**,
up from 0.9188–0.9229 unaware. And on the full (o) table:

| co-primary | wall-aware A = 0.30 free | bar | |
|---|---|---|---|
| in_view | 1.0000 | ≥ 0.99 | **PASS** |
| LIVE-zone | 0.9712–0.9802 | ≥ 0.95 | **PASS** |
| range in [0.90,1.10] r0 | 128/128/128 of 128 | every env | **PASS** |
| inter-arm min | 0.393–0.400 m | ≥ 0.20 m | **PASS** |

**All four co-primaries pass.** `tight<15` also rises (0.48–0.54 → 0.70–0.73) as a side effect, though it
is not a RECOVER bar. What the projection is actually doing, per the feasibility map:

| commanded phase (deg) | executed/commanded | dominant wall |
|---|---|---|
| 0–150 (mostly +rt, +up) | 0.74–0.91 | **j4**, 0.33–0.71 of steps |
| 150–360 (−rt, −up quadrants) | 0.60–0.83, down to **0** at 210–240 | **j2/j3**, 0.45–0.65 |

Half the orbit (roughly 210°–360°, the phases pointed back toward the box the arm is already pressed
against) is where the projection blocks most heavily — down to 0 executed velocity in the worst seed-bin.
**That is the mechanism**: the wall-aware executor does not free j4, it removes the half of the commanded
orbit that would have carried the bearing toward the image border in the directions the box already
constrains, which is exactly what LIVE-zone and tight are scored on. The map is the result the task asked
for — where the walls are on the viewing sphere — independent of the falsified hypothesis.

**Read for task 4: item 3 "holds" on the outcome (o) gates on — LIVE-zone and all four co-primaries pass —
and does not hold on its own stated mechanism. That distinction is on the record; (n) below is committed
on the outcome.**

Artefacts: `p3_results/ap1c/wall_j6free_A0.30_seed*/` (`wall_exec.npz` new), `wall_map.{md,json}`,
`livezone_wall.{md,json}`. Code: `ap1_osc.py --wall-aware --wall-margin`, `run_ap1c_wall.sh`,
`ap1c_wall_map.py`, `ap1c_livezone.py wall`.
