# STEP 53 — AP-3.0 "measure before training", RUN. All seven measurements are in, and six decisions fall out of them: **the entry pose is not the lever ((d) stops)**, **`a₃` is masked — outward buys nothing inside the band ((c))**, **A_max = 0.30, the projection does not rescue 0.45 ((e))**, **neither deployable stop meets the 2 % false-stop bar, but `vf_hat` dominates the claim run-length on every column and the 20 mm gate absorbs what it costs ((b))**, **the ceiling is 0.60 raw / 0.69 of what the budget makes reachable, and an executor-aware planner halves the oracle's blocked steps ((f))**, and **the occluder map fails its bar and does not enter the observation ((g))**. The executor edit of §1 is in and **bit-identical** with the setpoint off. Nothing is trained; no policy exists.

Branch `dev/hw-mainset`. Frozen and untouched: v5-S `model_399.pt`, v5-R `model_1499.pt`, the sim-v1 student, `STUDENT_CKPT`, every sim-v1 spec, `freeze/sim-v1`. Read STEP52 (the brief) first, then STEP51 §2–3.

---

## 0. Verdict

| item | answer | where |
|---|---|---|
| §1 the 3-D action contract | **built and bit-identical**: `--range-setpoint 0` reproduces `wall_j6free_A0.30_seed12345` array for array and scalar for scalar (80 compared). The brief's `v_rng = K_R (r* − R) fh` is the RANGE rate, not the camera velocity — as a camera velocity it must be `K_R (R − r*) fh`, and that is what is implemented | §1 |
| (d) the entry pose | **NOT the lever, (d) stops here.** Executable fraction 0.929 at the take-over poses vs **1.000** at HOME (2304 poses; on PARTIAL starts 0.920 vs 1.000). No re-selection was run, no GPU spent | §2 |
| (c) the map, and `a₃` | **MASK `a₃`.** Existence within 14 cm: (ii) 0.862 = (ii′) 0.862 = (iii) 0.862 — outward to +10 % r0 adds **0.0 points and 0 states**. Moving out changes vf by 0.0031 median (p90 0.011), under the 0.02 quantisation floor STEP45 measured. The walls cost 0.0 points at 14 cm (0.014 at 4 cm). **The budget is what binds**: 0.393 of PARTIAL starts have no CLEAR viewpoint within 7 cm, 0.138 none within 14 cm | §3 |
| (b) the stop | **no row meets < 2 % false stops.** `vf_hat` fires falsely on 0.181 of PARTIAL starts (bar 0.02) — but stops at a truly CLEAR view 0.63 of the time against the claim run-length's **0.031**, latches at 2.22 / 4.79 mm against 5.98 / 9.26, and **0 of 1039 latches exceed 20 mm on any row**. Recall after a true exit 0.976, delay 13 steps | §4 |
| (b) the horizon rule | works: an env that never stops latches on its best 10-claim window at **5.8 / 7.4 mm** (med / p90), 0 > 20 mm | §4 |
| (e) A_max | **0.30.** At A = 0.45 the projection lifts LIVE-zone from STEP49's 0.908–0.916 to **0.925–0.934** — a real gain, still under the 0.95 bar; `tight<15` falls to 0.567–0.598. in_view, the range band and inter-arm all pass at 0.45; LIVE-zone alone fails | §5 |
| (f) the ceiling | see §6 | §6 |
| (g) the occluder map | see §7 | §7 |
| (a) the episode | see §8 | §8 |

---

## 1. §1 — the action contract, built as one executor edit

`ap1_osc.py --range-setpoint K_R` (default 0 = today's law) with `--a3` and `--range-band-hi`. `a₃` enters as a
SETPOINT, `r* = r0 (1 − f_lo + (f_lo + f_hi)/2 (a₃ + 1))` — linear on [0.95, 1.10] r0, `a₃ = −1/3` holding r0 —
tracked by STEP47's pull aimed at r\* instead of r0, with the barrier guard widened to [−5 %, +10 %] (asymmetric:
the binding side is the smaller margin, which on a symmetric band is exactly the old `sign(r − r0)` rule). The
executor returns the **executed triple**: `v_tan` executed against commanded, and the realised range rate
`dR/dt = −fh · (Jv q̇)` against the commanded `K_R (r* − R)`.

**One correction to the brief.** §1 writes `v_rng = K_R (r* − R) fh` as a camera velocity. It cannot be: `dR/dt =
−fh · v`, so that expression drives the range AWAY from r\*. `K_R (r* − R)` is the commanded RANGE rate; the camera
velocity that realises it is `K_R (R − r*) fh` — STEP47's pull with r0 replaced by r\*, which is what §1's own prose
says. Implemented as the latter; both read the same way in the log.

**Bit-identity (the standing rule).** Two checks, both PASS:
- offline, before any GPU time: the joint-bound projection moved into `ap1_common.wall_project` reproduces the
  pre-STEP52 in-line block **element for element** on 256 random states at three wall margins (including the
  degenerate "every joint is a wall" case);
- on the executor: `p3_results/ap3/bitid/aa_setpoint0_seed12345` vs `p3_results/ap1c/wall_j6free_A0.30_seed12345`
  — **80 arrays and scalars, every one equal** (`scripts/rsl_rl/ap3_bitid.py`).

**The pull's own effect** (`--range-setpoint 0.5 --a3 -1/3`, i.e. r\* ≡ r0, seed 12345 against the same cell):
`tight<15` 0.731 → 0.817, exec/cmd 0.774 → 0.852, bearing p50 8.10° → 4.97°, and the barrier goes from active on
0.501 of steps to **0.252** — the pull does the work the barrier was doing at its bound. It costs range drift
(p50 0.0060 → 0.0107, p90 0.0194 → 0.0248, both inside the band). This is the STEP50 §1 fix ("the barrier is a
bound, not a setpoint") measured, and it is worth having **with `a₃` masked**.

**But the third dimension is barely executable.** On that cell the executed range rate tracks the commanded one at
a median ratio of **−0.08** — the radial command is buried by the tangential and pointing terms of the same
least-squares solve. Cells at `a₃ = ±1` (a sustained ±10 %/−5 % ask) are in `p3_results/ap3/bitid/setpoint_a3{out,in}_seed12345`
and are the direct measurement; with (c) already masking `a₃` this is corroboration, not the decision.

---

## 2. (d) — the entry pose is not the lever

`scripts/rsl_rl/ap3_takeover_pose.py`, free, CPU, no rollout. At each pose, 16 unit directions on the tangent
plane; executable = executed/commanded > 0.5 under the (o) G-row rule at that cell's own OSC box.

| pose set | n poses | executable frac med | p10 | mean | isotropy med | fully isotropic | blocked poses |
|---|---|---|---|---|---|---|---|
| take-over (`q_left[ctrl_start − 1]`, 6 drivers × 3 seeds × 128) | 2304 | 1.000 | 0.812 | **0.929** | 0.617 | 0.550 | 0.000 |
| HOME (`HOME_POSE_K1`, same targets) | 2304 | 1.000 | 1.000 | **1.000** | 0.965 | 0.992 | 0.000 |

On PARTIAL starts only: 0.920 vs 1.000, isotropy **0.285** vs 0.956. FK self-check: the FK range at the take-over
pose reproduces the cell's logged `range_m` to 0.003 mm over every pose.

**The brief's rule fires**: the take-over poses are below HOME, so re-selecting the entry pose cannot move the
poses RECOVER actually starts from — TRACK's converged states are not the entry pose's to choose. (d) stops with
that number; no pose sweep, no D1r2 settle, no GPU.

What the number is made of: nothing is blocked outright (0 poses below 0.5), the deficit is **anisotropy**. j4 is
the wall on the +rt half (wall share 1.00 at 0–68°, 24–38 % of poses below exec/cmd 0.5 there), j2 on the −rt
half — the STEP50 §3 map, seen at the take-over pose rather than around the orbit.

---

## 3. (c) — the map, and the decision on `a₃`

`scripts/rsl_rl/ap3_map.py`, 435 PARTIAL take-over states, K = 3, analytic ×4 vf, 16 s on the GPU, no Isaac.

**The leaves are reconstructed, not assumed.** The env draws its leaf RNG at every `_reset_idx` and a rollout
resets TWICE before it starts (construction, then the explicit `env.reset()`), so the episode's configuration is
the **second** draw of each env's stream. Measured: draw 2 reproduces the cells' logged `vf` to 1e-4 on 128/128
envs; draws 1 and 3 disagree on ~48 % of them. The script aborts if that check fails (it reads max |Δvf| 0.0009
over all 18 cells).

| variant | existence 7 cm | existence 14 cm | dist med | p90 | unreachable ≤ 14 cm |
|---|---|---|---|---|---|
| (i) joint walk, range free | 0.510 | 0.621 | 3.8 cm | 8.9 cm | 0.366 |
| (ii) constant range, all directions | 0.607 | 0.862 | 5.0 cm | 11.0 cm | 0.138 |
| (ii′) constant range, executable directions | 0.607 | 0.862 | 5.0 cm | 11.0 cm | 0.138 |
| (iii) (ii′) + outward to +10 % r0 | 0.607 | 0.862 | 5.0 cm | 11.0 cm | 0.138 |

**Read the sign of (i).** (i) is NOT an upper bound on (ii): the joint walk moves the camera without re-pointing
it, so a step that improves the leaf geometry can carry the target out of the image, where the label rule counts
no visible pixels. The pair therefore does not measure "the barrier's cost" — the barrier costs nothing here —
it measures that keeping the target FRAMED is worth more than letting the range float.

**The walls cost 0.0 points at 14 cm** (0.607 → 0.607 at 7 cm; the only bite is at 4 cm, 0.340 → 0.326): where the
nearest CLEAR viewpoint lies in a blocked direction, another direction reaches CLEAR within the budget anyway.

**Outward buys nothing.** (iii) = (ii′) at every budget, 0 newly reachable states. Directly: the same
(direction, arc) pose at +10 % r0 against no offset differs by |Δvf| **0.0031 median, 0.011 p90, 0.049 max** —
below the 0.02 quantisation floor of STEP45 §2.2. This is the brief's own prediction ("leaves are placed around
the *target*; motion along the ray changes the parallax of an occluder near the target little") confirmed with a
number. **Decision: `a₃` is masked, `r* ≡ r0`.** The setpoint law stays in the executor because §1's measurement
says it is worth having on its own.

**Pre-registration for (f), written before (f) ran**: 0.138 of PARTIAL starts have no CLEAR viewpoint within
14 cm under (ii′), 0.393 none within 7 cm. That fraction is the BUDGET's, not the planner's. For scale, STEP51's
oracle reached 0.384 at 150 steps and 0.575 at 300 — **0.63 and 0.67 of what exists inside the same budget**.

**Caveat carried forward**: the cost side of (c)'s rule (the student's range error at the CLEAR viewpoint's range)
is read from STEP46 §3.1's 0.25 m bins, which are wider than the ±10 % band the decision concerns, so the ratio
is 1.00 by construction. With `a₃` masked it does not bind; if outward is ever revisited, a finer curve is needed.

---

## 4. (b) — the stop signal, with its control and its horizon rule

Three rows, one axis (`--stop-rule`), D4 memory driver, 128 envs × 3 seeds, 300-step drive, the retrained + D1d
student with the new `vf_hat_diag` logging (`student-gate-base-rd1d-diag`: same checkpoint, same gate, same latch).
`vf_hat = n_red / n_fp(r_hat)` — the D1d red-mask pixel count over the footprint the LABEL rule would count for a
target at the claimed point, at the live intrinsics, so it carries the label's own quantisation.

### Table 1 — `vf_hat` against the truth

| true vf bin | n frames (driving) | footprint px med | quantum (1 px) | \|vf_hat − vf\| med | p90 | vf_hat > 1 | range err med | bar 0.05 |
|---|---|---|---|---|---|---|---|---|
| [0.1, 0.5) | 5273 (4567) | 88 | 0.011 | **0.087** | 0.872 | 0.147 | 5.3 mm | **FAIL** |
| [0.5, 0.7) | 3979 (3242) | 120 | 0.008 | 0.044 | 0.125 | 0.052 | 1.5 mm | PASS |
| [0.7, 0.9) | 11500 (7680) | 118 | 0.008 | 0.046 | 0.171 | 0.036 | 1.1 mm | PASS |
| [0.9, 1.01) | 113472 (40) | 116 | 0.009 | 0.028 | 0.087 | 0.522 | 1.0 mm | PASS |

Scored on ALL LIVE frames, not only driving ones: a `true_vf` stop ends the drive at CLEAR, which would leave the
top bin with 40 frames. **Quantisation is not the excuse** — the quantum is 0.008–0.011 against a 0.05 bar.
**The mechanism is the range**: on PARTIAL frames `vf_hat` is off by more than 0.10 on 0.255 of them, and the
student's range error there is **3.5 mm against 1.3 mm** where `vf_hat` is good. The denominator `n_fp(r_hat)`
inherits the range error exactly where the signal is needed. The `vf_hat > 1` column is the same fault from the
other side (and 0.52 in the CLEAR bin, where the red mask is simply larger than the footprint at the claimed
range — `vf_hat` is biased high by construction, which is why 0.90 is easy to reach at true vf 0.7).

### The rollout — one axis, the stop

| stop rule | PARTIAL starts | stopped | of stops, truly CLEAR | vf at stop med | TRUE success @150 | latch of stops | latch err med / p90 | > 20 mm | never stopped | horizon latch med / p90 | > 20 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `vf_hat` (0.90 held 10) | 72 | 0.653 | **0.630** | 0.90 | 0.297 | 0.872 | **2.22 / 4.79 mm** | 0.000 | 25 | 5.81 / 7.40 mm | 0.000 |
| `claim` (3 consecutive, the (n) candidate) | 73 | 0.918 | **0.031** | 0.74 | 0.210 | 0.925 | 5.98 / 9.26 mm | 0.000 | 6 | – | – |
| `true_vf` (privileged reference) | 72 | 0.583 | 0.944 | 0.90 | 0.311 | 0.976 | 2.29 / 4.79 mm | 0.000 | 30 | 6.10 / 8.00 mm | 0.000 |

**False stops** (`vf_hat ≥ 0.90` held 10 while the true vf is under 0.85): **0.181** of PARTIAL starts, bar < 0.02
— **FAIL, by 9×**. Recall after a true exit 0.976, delay 13 steps.

**Self-check**: the offline latch replay reproduces the adapter's own online latch step for step on **1039 envs
over 9 cells, 0 disagreements**.

### (p), as measured

Neither deployable row meets the brief's rule as written (`< 2 % false stops AND ≤ 20 mm p90`), because neither
meets the first half. What the numbers say beyond the rule:
- `vf_hat` **dominates the claim run-length on every column**: it stops at a truly CLEAR view 0.63 vs 0.031, at
  vf 0.90 vs 0.74, and latches at 2.2 / 4.8 mm vs 6.0 / 9.3 mm — the claim stop is STEP51 §3's "not a CLEAR
  detector" finding, now measured as a *stop* and costing 10 points of true success by halting the search early;
- the **20 mm gate absorbs the failure**: 0 of 1039 latches exceed 20 mm on any row, `vf_hat` included;
- the **horizon rule works**: the best 10-claim window latches at 5.8 / 7.4 mm on envs that never stop, 0 > 20 mm.

**Recommendation, for your call**: `vf_hat ≥ 0.90 held 10` as the stop, the claim as the gate, the horizon rule as
measured — with the false-stop bar recorded as FAILED and the 20 mm gate as the thing that makes it survivable.
The lever on the false-stop rate is the student's RANGE, not the threshold: fix the denominator and the rate falls.

---

## 5. (e) — A_max = 0.30

| cells | LIVE-zone | ≥ 0.95 | in_view | envs in band | inter-arm min | tight<15 |
|---|---|---|---|---|---|---|
| A = 0.45, projection ON (this step) | 0.9247–0.9335 | **FAIL** | 1.0000 | 128/128 ×3 | 0.325 m | 0.567–0.598 |
| A = 0.30, projection ON (STEP50) | 0.9712–0.9802 | PASS | 1.0000 | 128/128 ×3 | 0.393 m | 0.696–0.731 |
| A = 0.45, projection OFF (STEP49) | 0.9081–0.9162 | FAIL | 0.9981–1.0000 | 127–128/128 | 0.369 m | 0.405–0.434 |

The projection is worth **+1.7 points** of LIVE-zone at A = 0.45 and 16 points of `tight<15`, and it is not
enough: the bar is 0.95 and the pointing lag (kp 1.0, wmax 0.12) at speed is what fails, as STEP52 §2(e)
anticipated. Every other bar passes at 0.45. **A_max = 0.30.** Trilateration self-check 0.028 px, bar 0.5 px.

---

## 6. (f) — the executor-aware ceiling

The planner is a new driver on the same executor: D5's probe (16 directions × {2, 5} cm), read as a
finite-difference gradient instead of an argmax, each direction weighted by what the executor can execute along it
(`ap1_common.wall_project` at the current q), re-planned every 5 steps. `a₃` is not emitted — (c) masked it.

| row | PARTIAL starts | success at 150 | success at 300 | exec/cmd | fully blocked | in_view | inter-arm min |
|---|---|---|---|---|---|---|---|
| **(f) planner** | 72 | **0.417** (30) | **0.597** (43) | 0.794 | **0.036** | 1.000 | 0.400 m |
| D5 greedy oracle (STEP51) | 73 | 0.384 (28) | 0.575 (42) | 0.760 | 0.071 | 1.000 | 0.400 m |
| D4 memory ascent (STEP51) | 73 | 0.342 (25) | 0.562 (41) | 0.804 | 0.026 | 1.000 | 0.399 m |
| D1 circle (STEP51) | 72 | 0.278 (20) | 0.417 (30) | 0.821 | 0.002 | 1.000 | 0.401 m |

The planner beats the oracle by 2 envs at 150 and 1 at 300 — **at and inside the ±2-env A/A band**, so as a
success rate it ties D5. Where it is unambiguously better is the thing it was built for: **fully blocked steps
0.036 against the oracle's 0.071**, exec/cmd 0.794 against 0.760. STEP51's "the oracle would be the policy's
worse half because it does not observe the executor" is now measured from the other side: giving the same
information the executor's own feasibility halves the blocked steps and does not cost success.

**Against the bar, with (c)'s residual subtracted as pre-registered**: raw 0.597 at 300 — FAIL against 0.70. Of
what EXISTS inside the budget (existence 0.862 at 14 cm under (ii′)), **0.693** — still just under, and well above
the 0.60 floor, so the residual is NOT the executor/envelope. The reading: **the reachable set is what bounds
RECOVER, and an executor-aware planner already reaches ~0.69 of it.** Stage 1's target should be set from this
number, not from 0.70 in the abstract.

---

## 7. (g) — the occluder-direction map: FAILS its bar, but not everywhere

Estimate: of the pixels whose ray meets the sphere at the CLAIMED point, those whose depth buffer is nearer than
that sphere by more than the label's tolerance, histogrammed into 8 sectors of the (rt, up) basis at the claimed
ray. Nothing privileged enters it. 4281 PARTIAL frame-envs over 3 cells at stride 5, coverage 0.983.

| estimator | within 22.5° (same sector) | within 45° | bar 0.85 |
|---|---|---|---|
| argmax sector, vs the brief's truth (disc centres, count-weighted) | 0.490 | 0.759 | **FAIL** |
| count-weighted circular mean, same truth | 0.588 | 0.811 | – |
| argmax sector, vs a PIXEL-EXACT truth | 0.542 | 0.784 | **FAIL** |

The brief's truth is each disc's CENTRE; a disc clipping the silhouette edge occludes far from its centre, so I
added the pixel-exact truth — the same sector statistic computed from the true geometry instead of the depth
buffer — to isolate the estimator. It fails too, so the proxy is not the problem.

**Where it fails is structured**, and this is the useful part:

| occluding pixels found | n | within 22.5° | within 45° | median true vf |
|---|---|---|---|---|
| 0–5 px | 50 | 0.540 | 0.680 | 0.89 |
| **5–20 px** | 1774 | **0.734** | **0.917** | 0.82 |
| 20–50 px | 1989 | 0.421 | 0.685 | 0.59 |
| 50–∞ px | 394 | 0.287 | 0.701 | 0.39 |

Accuracy **falls as occlusion deepens**. At vf ≈ 0.82 (early occlusion, 5–20 px) the map is right to one sector on
0.73 and to a neighbour on 0.92; at vf ≈ 0.39 it is right on 0.29. Two mechanisms, both plausible and not
separated here: the claimed footprint is misplaced when the range is wrong (§4's finding, and deep occlusion is
where the range is worst), and a deep occluder covers several sides at once so a single direction is not
well-defined. A third: the depth buffer also contains the ROBOT's own links, which the analytic truth does not
know about (LD-1) — where the estimate points at the arm it is marked wrong here.

**Decision, per the brief**: the map FAILS as pre-registered, so it does **not** go into the observation of the
history+map arm. Recorded as the option not taken: a *gated* map (emit a direction only when 5–20 occluding
pixels are found) would sit at 0.73 / 0.92 — worth revisiting only if Stage 1's ablation shows recovery is
direction-starved.

---

## 8. (a) — the episode, with the executor Stage 1 will use

`p3_results/ap3/a_episode/memory_seed12345/`: two 12-frame contact sheets at the configurations STEP51 §2.1 names
(seed 12345, D4, A = 0.30, K = 3, stop = `vf_hat`), env **90** (a success in STEP51: true exit at k = 129) and env
**73** (never exited). Each frame carries the true regime and vf, `vf_hat`, `c_hat`, the claim run and latch, the
commanded heading with exec/cmd and the BLOCKED flag, the stop, and the commanded/executed radial rate.

What env 90's sheet shows, and it is the step's most legible result: the run stops at **k = 14** on `vf_hat`,
while the true vf is 0.88 — a false stop just under the 0.90 line, where `vf_hat` reads 0.98. The drive ends
there; over the following 350 steps of hold the view degrades from vf 0.88 to 0.46 and `vf_hat` swings to 3–5.6
(the >1 pathology of §4, in the tail rather than the median). In STEP51's run the same env reached a true CLEAR
view at k = 129. **The stop cut the search short, and the hold is not static** — both are Stage 1 inputs.

---

## 9. Files

New: `scripts/rsl_rl/ap3_takeover_pose.py` (d), `ap3_map.py` (c), `ap3_occ_map.py` (g), `ap3_bitid.py` (the A/A
tool), `aggregate_ap3_b.py`, `aggregate_ap3_e.py`, `aggregate_ap3_f.py`, `run_ap3_step52.sh`.
Modified: `ap1_osc.py` — `--range-setpoint` / `--a3` / `--range-band-hi` (§1), the asymmetric guard, the executed
triple, `--stop-rule {true_vf,vf_hat,claim}` with the true exit always recorded, the `planner` driver (f), the
wall rule moved to `ap1_common.wall_project`, `vf_hat` and the radial rates on the contact-sheet overlay;
`ap1_common.py` — `wall_project`, `tangent_basis`; `v5s_student_adapter.py` — `vf_hat_diag` spec flag,
`vf_hat_observables` (n_red, n_fp(r_hat), the 8-sector histogram), the `student-gate-base-rd1d-diag` spec.
Results: `p3_results/ap3/` — `d_takeover/`, `c_map/`, `bitid/` (6 cells), `stop/` (9 cells), `e_amax/` (3),
`f_ceiling/` (3), `a_episode/` (1 + 2 sheets), `g_occmap/`, `b_stop.md`, `e_amax.md`, `f_ceiling.md`, `chain.log`.
Nothing committed. `freeze/sim-v1` untouched; no checkpoint, spec or sim-v1 path changed (the diag spec is a new
entry, the frozen ones are byte-identical).

## 10. My own errors this step

1. **I inverted (d)'s pre-registered decision rule** on the first pass — wrote "take-over below HOME → the pose may
   be the lever" when the brief says the opposite. Caught on reading the output, corrected, re-run. The number was
   never in doubt; the conclusion would have been.
2. **The (c) radial offsets were applied in metres, not as fractions of r0** — so (iii) first probed 2.5–10 cm
   outward, outside the [0.95, 1.10] band it is meant to test. Found by reading a suspicious "+0.0 points" before
   reporting it; fixed and re-run. The conclusion did not change, but the first run was not the contract's test.
3. **I edited `run_ap3_step52.sh` while bash was executing it.** Bash reads scripts by byte offset; inserting text
   above the execution point can corrupt the run. It survived (the loops were already buffered), but the added
   cells were skipped and had to be run in a second pass. Do not edit a running script.
4. **I edited `ap1_osc.py` between cells of a chain**, so the first A/A cell ran on a different revision from the
   later ones. Repaired properly rather than argued away: a fresh A/A cell on the FINAL code
   (`p3_results/ap3/bitid/aa_final_seed12345`) is **IDENTICAL** on all 80 arrays and scalars.
5. `vf_hat` was computed and pushed but not added to the adapter dump's `keep` list, so the first cells lack the
   key; the aggregator recomputes it from `n_red`/`n_fp_hat` with the same LIVE mask. Later cells have it.
6. My first check of the offline latch replay compared against the first latch **anywhere** in the record rather
   than after the stop, and appeared to show a 255-step disagreement. Re-checked correctly: **0 disagreements on
   916 envs**, now a standing self-check in the aggregator.

## 11. What is owed, and what Stage 1's pins would be

Not run: the finer student error-vs-range curve (only needed if `a₃` is ever revisited); the STEP45 grid as a
second population for (c); a live viewer session for (a) (one command, `--viewer --viewer-env 90` with a small
`--num-envs`).

From these measurements, the pins **as I would write them, for your decision**:
- **(q)** the action stays **2-D** — `a₃` masked, `r* ≡ r0`, the setpoint law ON in the executor (it is worth ~10
  points of `tight<15` and halves the barrier's activity at no cost the band cannot absorb, 3 seeds,
  non-overlapping); A_max = **0.30**; horizon **300 steps**, since the oracle and the planner both gain ~18 points
  between 150 and 300;
- **(p)** stop = `vf_hat ≥ 0.90 held 10`, gate = the claim, horizon rule = the best 10-claim window — with the
  false-stop bar recorded as FAILED (0.181 against 0.02) and the 20 mm gate recorded as what makes it survivable
  (0 of 1039 latches over 20 mm). The lever is the student's range, not the threshold;
- **the target**: the measured ceiling, 0.60 raw at 300 / 0.69 of what exists — not 0.70;
- **the observation set**: executed-vs-commanded (measured to matter: it halves the oracle's blocked steps),
  without the occluder map (it fails its bar, §7).
