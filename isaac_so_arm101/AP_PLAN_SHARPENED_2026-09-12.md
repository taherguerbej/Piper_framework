# AP plan, sharpened — 2026-09-12 (rev 2, FROZEN after external review)

Inputs: `HANDOFF_AP_INTEGRATED_PLAN_2026-09-12.md` (content kept, §15 order replaced), the
"AP strategy update" brief and its critique, HANDOFF_STEP71 (statistics), `LITERATURE_AP.md`, and
the reviewer's five corrections (§6). Branch `dev/hw-mainset`, HEAD `ebc642330`. Nothing here is
committed or pre-registered yet.

## 1. The claim, fixed

> A policy acting on **target observations** (deployable; P6's term) improves active viewpoint
> recovery over **undirected exploration**, under the frozen `first_stop_v1` endpoint, on the frozen
> Stage-0b `k1_mixed` pool, through the executor contract that is in force when the comparators are
> measured.

| element | value | source |
|---|---|---|
| primary endpoint | correct-stop@300, `first_stop_v1`, scored at s_(k−1) | STEP68/69 |
| primary comparator | blind circle (persistent, deterministic undirected sweep) | STEP68; LITERATURE_AP §3A |
| secondary comparator | random-direction driver (stochastic undirected, the P2/P4 convention) | LITERATURE_AP §3A |
| claim rule (G1) | **RL must beat BOTH comparators independently**, each on its own paired Tango interval; the two tests are a conjunction, so no alpha correction is needed | §4 |
| reference rows, never gates | D4 memory; oracle | STEP68 |
| current numbers (privileged tangent frame) | circle 149/384; D4 178/384; oracle 170/384; memory − circle +7.55 pp, Tango [+3.69, +11.66] | STEP68/71 |
| the unresolvable gap | oracle − D4 = −2.08 pp, Tango [−6.21, +1.98]; A/A band ±2.91 pp on `k1_direct` | STEP71 |
| statistic | paired per-scene Tango score interval + Nam one-sided test; `legacy_conditional_ci` retired | STEP71 |
| unit of analysis (A6) | **two levels.** Each training seed is an independent policy replicate. Within one replicate the evaluation unit of the paired risk-difference analysis is the scene (384). Results are never pooled across training seeds. The claim is accepted only if every pre-registered replicate clears both comparator gates. With n = 3 replicates report each seed's result, the median and the range; median ± SE only if F3 allows ≥ 5 | brief A6; LITERATURE_AP §3B |

Retired numbers, do not reuse: "+42 envs, CI [+27.3, +52.6]", "1.8 pp privileged headroom",
"~4.3 pp resolution", "paired McNemar" as the named test.

**Comparator validity rule.** Comparators are valid only under the executor they were measured under.
If A4 changes the tangent frame, every comparator row is re-measured under the new frame before it is
frozen (§2, A4). The numbers above are the privileged-frame values and become historical if A4 adopts.

**Scope statement that travels with the claim.** Correct-stop is an image-appearance criterion at a
deployable stop (P1's Search category). The localisation-error calibration is the downstream proxy
(P1's Completion analogue). Pointing geometry stays privileged unless A4 adopts.

**Seed namespaces, fixed now.** `scene_seed` (the 12345/12346/12347 pool draws), `driver_rng_seed`
(random-direction only; derived deterministically from scene id so the row stays paired), and
`training_seed` (policy) are three separate namespaces and are never equal.

## 2. Execution order

### Phase A — instrumentation, no training

Order matters: A4 runs before A2 and A5 so the A/A control and the convention row are measured
under whichever executor is adopted.

| item | what | cost | output |
|---|---|---|---|
| A0 | housekeeping: copy the integrated plan into the repo; commit STEP71 + STEP72; write a handoff for the uncommitted coupled-execution code in `oscbf-piper-fork` and shelve it | CPU | commits |
| A1 | observation contract: `RL_AP_OBS_SPEC_V1` in P6/P1 vocabulary; non-claim `vf_hat` semantics + clip ceiling; rename `exec_over_cmd` to the wall-projected-over-raw ratio it computes; online assembler + bit-equivalence test on one stored cell; assembler wrapper-agnostic. Frame-stack depth is fixed HERE from the spec, not assumed (no source in the repo for any particular depth) | CPU | spec + test |
| A3 | free measurements from stored arrays: **F1** the full distribution of t_first_CLEAR and of 300 − t_first_CLEAR for D4's 55 CLEAR-but-timeout episodes, split into late-CLEAR vs unstable-after-CLEAR; **F2** `inter_arm_min`, `inter_all_min`, `cbf_env` activity across all AP cells; **F5** localisation calibration (below) | CPU | three verdicts |
| A4 | **F4**: tangent basis from the student's keypoint bearing instead of the true target, one axis, 3 scene seeds, on the same `k1_mixed` scenes as the privileged-frame rows. **Adoption criterion is NOT the A/A band** (A2 has not run yet). It is an executor-equivalence test with pre-declared bars: (i) commanded tangent direction difference per step, deg, median and p95 — bar: p95 below the searcher's measured tolerance of 5.95° (STEP30), expected 0.13–0.5° from the student's bearing error; (ii) realised camera displacement difference per step; (iii) projection / constraint-activity rate difference; (iv) correct-stop@300 and true-CLEAR@300 paired differences with Tango intervals against a pre-declared non-inferiority margin M (proposal: M = 3 pp, i.e. 11.5 envs of 384, to be fixed in the A-task prompt before the cell runs). Adopt if (i) passes and (iv)'s lower limit is above −M. **If adopted: re-run circle, D4, and (optional) oracle under the new frame and freeze those as the comparators** (6–9 cells) | 3 cells, +6–9 if adopted | executor frozen; comparators valid |
| A2 | statistics: adopt STEP71; measure the A/A control on `k1_mixed` under the frozen executor (3 repeat runs of one driver, same scenes) | 3 cells | A/A band on the pool that decides |
| A5 | random-direction driver under the frozen executor, 3 scene seeds, one realisation per scene (a second realisation would re-open STEP71 §4.2's pooling problem). Spec pinned before the run: uniform **angle** on the tangent circle (not uniform x/y), magnitude `A_max`, resample every control step, `driver_rng_seed = f(scene id)` | 3 cells | the convention row |

Phase A total: 12 cells if A4 is not adopted, 18–21 if it is. No training.

**F5, the localisation calibration, specified.** From `adapter.npz` and `per_env.npz` of the existing
`k1_mixed` cells (stop disabled in effect: the episodes run through the stop). Per frame:
e_p = ‖p̂_target − p_target^GT‖ in base frame (`p_est_root` vs `target_root` lifted through
`root_pose`). Per quality band (by `vf_hat`, and separately by true `vf`): median, p90, p95,
P(e_p ≤ 20 mm), P(e_p ≤ 30 mm), n, and the detection/association failure rate. **Two populations:**
all valid estimates, and stable handover-like windows (`win_stable`). Report both; the ratio between
them is itself a finding. 20 mm and 30 mm are **candidate** bars: 20 mm is v5-R's own funnel width and
its 3 cm success metric is the outer bound (STEP40/41), not a literature value (P4's 2 cm is a
detection-recall threshold and unrelated). Tying a bar to reach success needs v5-R cells and belongs
to the later usable-view validation.

Standing rules apply: no-op gate after every edit, one axis per comparison, stop metrics at [k−1].

### Phase B — pre-registration (CPU)

Written from A2–A5 **before** F3 reveals the training cost. Fixes: G1 as above; the three seed
namespaces; the reward grid (§4 D2/D5); the validation-scene set, frozen and disjoint from the 384;
the selection rule; the exact statistic; and the **fallback reduction rule** for the grid if F3 makes
18 policies unaffordable (which axis is dropped first), decided now so the grid is not cut to fit a
result.

### Phase C — environment build + F3

The registered K=1 environment without optimisation (online observations, frame stack per A1, 2-D
action, reward timing, A/B/C termination, async resets, one wrapper for scripted drivers and
policies; tests for s_0 ownership and s_300 stop-before-timeout). Then F3 = cost of one policy seed.

### Phase D — the first thesis result

Sweep per pre-registration, selected on validation scenes; the winner's ≥ 3 seeds run once on the
benchmark; each seed must beat circle and random-direction.

### Phase D2 — the actual SEARCH → PARTIAL system (first follow-up, before HIDDEN and yielding)

SEARCH explores → stores BEST as the joint configuration q with its deployable `vf_hat` (**the initial BEST metric for this first experiment only**; the integrated system's BEST is a reach-relevant view score to be defined from F5's calibration — `vf_hat`, `c_hat`, localisation uncertainty, stability, validity — and is NOT frozen here) → returns
to BEST when it cannot improve → the already-selected PARTIAL policy runs from there. Question: does
refinement improve on the best view a search could find? Prerequisites, in order: (i) the one
measurement from the brief — return to a stored q and compare achieved `vf_hat` to the stored value
(the loop is not bit-reproducible with a student in it, so the bar is a band); (ii) build SEARCH with
BEST selected by `vf_hat`, never true `vf`; (iii) freeze and save the SEARCH-best start pool before
any policy sees it. Scored as its own benchmark, never pooled with Phase D.

### Then, in this order
Minimum usable view → v5-R validation (`usable_view_v2`); HIDDEN (separate benchmark; scripted
persistent search → return-to-BEST → teacher/BC → RL); coupled OSCBF + right-arm yielding only if F2
shows the constraint is ever active; full integration.

## 3. What the literature changed

1. Added A5, the random-direction row: two of eight papers use a random control, both per-step
   resamples; none uses a blind trajectory.
2. Seeds stated against the norm: 3 is the floor (P7), 5 safer (P2); decide at F3.
3. Vocabulary: target / privileged / scaffolded observations, asymmetric critic; Vapnik & Vashist 2009
   through P6 and P1.
4. The executor contract is a named contribution phrased "not reported in the papers retrieved"; the
   A1 rename must describe the ratio exactly.
5. D2 caveat: P7's dense-visibility loss was under HER and attributed to HER; P8's per-step penalty is
   unablated precedent.
6. Nothing retrieved bears on 0.90 or the ten-frame window; they stay frozen.

## 4. Decisions

| id | question | decision / recommendation |
|---|---|---|
| G1 | which undirected row gates | **both, independently** (replaces "higher of the two") |
| A6 | unit of analysis | 3 training seeds minimum, each must clear both gates; 5 if F3 permits |
| D2 | time cost in the reward | **kept in the grid regardless of F1**: {0, moderate}. F1 interprets (late-CLEAR vs unstable-after-CLEAR), it does not gate inclusion |
| D5 | sweep budget | measure F3 first; grid {dense vis 0, small, large} × {time cost 0, moderate} × 3 seeds = 18 policies, validation-selected; fallback reduction rule pre-registered |
| E1 | pilot student now or wait | now; a later swap moves both rows together |
| P | plan §9 vs the first result | first RL trained and scored under `first_stop_v1`; §9's usable-view objective deferred |
| V | comparator validity | comparators re-measured under any executor change before freezing |

## 5. Next task prompt (one line each)

1. Phase A as tabled, in the order A0, A1, A3, A4 (with the conditional re-runs), A2, A5, with the
   critique's corrections applied to the brief's PART 1 numbers.
2. Hand back: A1 spec + equivalence test; A3's F1 distribution, F2 verdict, F5 calibration curves in
   both populations; A4 verdict and, if adopted, the re-frozen comparator rows; A2 A/A band; A5 row.
   Then STOP. Phase B is written next, before F3.

## 6. Reviewer corrections, disposition

| # | correction | taken? | note |
|---|---|---|---|
| 1 | SEARCH-best as Phase D2, before HIDDEN/yielding | yes | with three prerequisites added (return-to-q measurement, BEST by `vf_hat`, frozen start pool) |
| 2 | re-run comparators if A4 adopts | yes, and stronger | A4 moved BEFORE A2 and A5 so the A/A band and the random row are measured under the frozen executor |
| 3 | G1: circle primary, random secondary, or both | yes: both | RNG namespaces and the random-driver spec pinned; one realisation per scene |
| 4 | keep time cost in the grid; F1 interprets | yes | plus the fallback reduction rule for the grid |
| 5 | strengthen F5; two populations; 20/30 mm are candidates | yes | correction to the reviewer: 20 mm comes from v5-R's funnel and 3 cm metric in our own record, not from the literature |
| — | "H = 30 stack initially" | **not taken** | no source in the repo; depth is fixed in A1 from the spec |
| r2-1 | A4 cannot use the A/A band A2 has not measured | yes | A4 is an executor-equivalence test with pre-declared bars (direction p95 < 5.95°, NI margin M on correct-stop); A2 stays after A4 |
| r2-2 | unit of analysis has two levels | yes | policy replicate at training level, scene at evaluation level; per-seed listing + median + range at n = 3 |
| r2-3 | `vf_hat` is the initial BEST metric only | yes | D2 text marks it initial; the reach-relevant score is defined after F5 |

**Status: FROZEN as the execution roadmap, 2026-09-12 rev 2. Next action is Phase A.**
