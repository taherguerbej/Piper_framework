# SPRINT 1 PRE-REGISTRATION — the diagnostic line after V-HALT: minimum usable visibility, acceptance-v2, the BEST signal, the training-budget rule, Tier 2 re-posed

**Written 2026-09-16, BEFORE any sweep, any calibration beyond §3's document-side extraction, and any GPU cell. Branch
`dev/hw-mainset`. This document is committed ALONE; its sha256 is recorded in the handoff before any number it governs is
computed. The computations are the next task and read this file.**

## Authority and scope

- This is a **new pre-registration for the diagnostic line**. It is **not** an amendment to `PHASE_B_PREREG_2026-09-13.md`,
  whose 2000-iteration budget governs the reward GRID — halted by recorded amendment (`AP_VHALT_AMENDMENT_2026-09-15.md`,
  `ADAPTIVE_HALT_2026-09-16.json` in the grid root). The V-HALT was decided under the frozen contract and stands.
- **`first_stop_v1` (`AP_EPISODE_CONTRACT_first_stop_v1.json`, sha `7bb926…caa2d`) stays frozen and is not edited by anything
  here.** Nothing in this document retroactively changes any registered result. Any re-scoring of an existing row under a rule
  defined here is reported as a **separate robustness read, never as a correction.**
- Evidence base this document rests on: HANDOFF_STEP94 (V-HALT), HANDOFF_STEP95 (Tier 1), HANDOFF_STEP96 (the clear→stop
  cross-tab). Their numbers are cited, not re-derived.
- Standing rules (PHASE_B §1, STEP71, STEP95 §4): pre-registration before computation; one axis per comparison; paired
  per-scene Tango 95 % with the A/A band (±2.914 pp per 128-scene pair, STEP74 A2); never pool repeats or pools; **never
  compare across pools** — the validation pool (22345–7) and the benchmark pool (12345–7) are different populations and
  the STEP95 §4 refusal stands; report every candidate including losers.

## The data every item reads (CPU, existing artefacts, read-only)

The **seven validation rows** STEP96 used, 384 scenes each (3 scene seeds × 128 envs), `first_stop_v1` AP2 cells:

| row | cells |
|---|---|
| circle (pinned comparator) | `p3_results/phaseC/validation/circle_seed{22345,22346,22347}` |
| random | `p3_results/phaseD/validation_random_support_20260915/random_seed{s}` |
| RL `wd1_wt0` seeds 0/1/2 | `p3_results/phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed{n}/validation_seed{s}` |
| hat-memory W=3, W=30 | `p3_results/tier1_memory_hat_2026-09-16/hat_W{3,30}_seed{s}` |

Optional eighth row if the operator runs it: `tier1_memory_hat_2026-09-16/true_W30_seed{s}` (the true-vf memory row;
`run_truevf.sh` is written, args byte-identical to Tier 1 except `--vf-source true`).

Per-decision fields, all `(360, 128)` per cell, row k = decision k (0-based, k < 300 driving, 300–359 post):

| field | file | meaning (verified against `v5s_student_adapter.py` 2026-09-16) |
|---|---|---|
| `point_err_mm` | `adapter.npz` | **instantaneous localisation error** `‖point_cam_student − p_cam_true‖`, mm. The student network runs at EVERY decision (`student_predict` in `__call__`), so this is a fresh estimate at every row — verified identical to `‖p_est_root − target_root‖` on **all** 24 132 pre-stop rows of one cell (max 0.04 mm = float32 noise), `src ≠ 0` included. `src` marks what the POLICY is fed, not estimate freshness. |
| `p_est_root` | `adapter.npz` | the lifted student point, env-local root frame, every decision |
| `c_hat`, `vf_hat` | `adapter.npz` | student confidence; estimated visible fraction |
| `claim` | `adapter.npz` | `c_hat ≥ 0.90 ∧ border_px ≥ 20 ∧ fk_clear` (the (p) gate; `T_RANGE = 0.90`, line 48; conjuncts lines 719–721, 765) |
| `border_px`, `fk_clear`, `src` | `adapter.npz` | the two other claim conjuncts; policy source 0 live / 1 bridge / 2 prior |
| `r_true` | `adapter.npz` | camera-to-target distance, m (privileged) |
| `latched`, `win_stable` | `adapter.npz` | latch state and the window-stability flag, every decision |
| `vf` | `ap2.npz` | **true visible fraction** (privileged), same-row aligned with `adapter.npz` (RL_AP_OBS_SPEC_V1 same-row alignment, STEP73) |
| `exited` | `ap2.npz` | the stop decision; first chronological True = the stop |
| `target_root` `(128,3)` | `ap2.npz` | true target, env-local root frame |
| `vf`, `range_m` `(128,)` | `start_state.npz` | s_0 truth |

**Frame:** "root" = world minus `env_origins`. e_pos is a norm and is invariant under the rigid root↔base transform, so the
base-frame question does not affect Item 0; it is noted for Item 2 (a stored BEST pose is a joint vector, frame-free).

**Alignment check (mandatory, once, before any surface is computed):** on the circle row, the Pearson correlation of
`vf_hat[k]` with `vf[k]` must exceed that with `vf[k−1]` and `vf[k+1]` over pre-stop rows. If it does not, stop and report.

**Pre-stop only, everywhere:** `--post-stop-hold joint` holds the pose after `exited`, so a stop at decision 50 leaves ~310
rows of one pose. Every per-decision statistic in this document uses rows `k < first_exited_k` (all 300 rows for timeouts).

**The latched (windowed) point, reconstructed exactly as the adapter builds it** (`v5s_student_adapter.py` 766–781, spec
`student-gate-base-rd1d-diag`: `latch_n = 10`, `latch_dr_mm = 10.0`, `latch_mode = "base"`):
- the window holds the last 10 `p_est_root` values, pushed at **every** decision (line 770), not only claim decisions;
- `win_stable[k]` = max pairwise distance among the 10 window points < 10 mm (lines 773–775);
- the latch fires at the first k with `claim_run[k] ≥ 10 ∧ win_stable[k]` and the **latched point = mean of the 10 window
  points** (line 779).
- Therefore, at any decision k ≥ 9, **the point the consumer would receive if accepted at k** is
  `P_lat(k) = mean(p_est_root[k−9..k])` and `e_lat(k) = ‖P_lat(k) − target_root‖`.
- **Reconstruction check (mandatory):** on every env where `latched` flips True at some k_L, assert `win_stable[k_L]` and
  `claim` True on rows k_L−9..k_L. Report the count of violations; any violation stops Item 0.

---

## ITEM 0 — THE MINIMUM VISIBILITY FOR RELIABLE LOCALISATION

### 0.1 The question, and which 0.90 is at stake

The bar 0.90 appears twice; only one is the subject.
- The **stop rule** requires `vf_hat ∈ [0.90, 1.036]` on claim frames. STEP96 §3 measured the lower bound refusing
  **0.000** of true-clear decisions on every row. **Under the current scoring bar**, lowering it changes nothing. If Item 0
  produces a lower usable bar, `vf_hat ≥ 0.90` becomes binding on the newly eligible population; lowering it is then a
  superset change and offline-exact (§1). Not the subject of this item.
- The **scoring contract** defines a correct stop as **true vf ≥ 0.90** at the stop decision. **This is the subject.**
  On the validation pool, STEP96 §1: **157–184 of 384 scenes (41–48 %) never reach true vf ≥ 0.90** within the budget on
  any of the seven rows. (STEP82's 26–37 % is the benchmark pool; not comparable, not cited for sizing.) If the reacher's
  real requirement is lower, a large part of that population is a convention, not a failure.

**Sizing, so the priority is justified without a guess:** the next task reads, from the STEP96 records (`recs.npy`, field
`max_vf`), the number of never-clear episodes per row whose max true vf lies in [X, 0.90) for X ∈ {0.60, 0.70, 0.80}. That
is the population a lower bar would re-classify, upper-bounded. Against it: acceptance-v2's measured headroom **+6.5 to
+9.9 pp** (STEP96 §5) and the best driver effect ever measured on this pool **+3.65 pp** (STEP95).

### 0.2 Measure localisation error, not success
The quantity is `e_pos = ‖p̂ − p_GT‖` (root frame, mm). Do **not** correlate visibility with correct-stop. The output is a
**curve**, `P(e_pos < e_max)` as a function of the true-visibility band, and a **table** of its tail.

### 0.3 Two estimates, both reported
- **PRIMARY** = the windowed/latched estimate `e_lat(k)` (§Data), because v5-R receives the latched point, not a reading.
- **SECONDARY** = the instantaneous `point_err_mm[k]`.
The gap between them is the value of aggregation; expected large.

### 0.4 e_max is cited, not chosen
v5-R's reach funnel tightens to 0.02 m and its success metric is `success_at_3cm` (`model_1499.pt`, STEP40).
**e_max = 20 mm** is the bar, **30 mm** the outer bound. Report the curve at both. No third value.

### 0.5 Report the tail
Per cell: **n decisions, n episodes, median, p90, p95, max.** A threshold may be stated on **p95 only**.

### 0.6 Condition on range as well as visibility
Bins: true vf **{0.5–0.6, 0.6–0.7, 0.7–0.8, 0.8–0.85, 0.85–0.9, 0.9–0.95, ≥ 0.95}** × `r_true` **{0.20–0.30, 0.30–0.40,
0.40–0.50, 0.50–0.65} m**. 28 cells. Report the full table, per row and pooled over the seven rows (pooling rows is
pooling *drivers* on one pool — allowed for this descriptive surface, stated as such; it is not a paired comparison).

### 0.7 Minimum-count rule
A cell may state a threshold only if it holds **≥ 200 pre-stop decisions from ≥ 20 distinct episodes**. **The episode count
is the binding one**: within an episode the robot sits on one view for 85–180 decisions (STEP96 §2), so decisions are not
independent samples. Report n_decisions and n_episodes for **every** cell, including refused ones. **The surface is over the
frames the drivers happened to visit** — which is also what deployment sees — not a designed sweep; say so in the report.

### 0.8 Every decision, not claimed ones
The question is "if we accepted at visibility X, what error would we get", which includes decisions the claim gate refuses.
Conditioning on `claim` answers a circular question. Report the **`src` mix and the claim fraction per bin** as diagnostics.

### 0.9 The deployable counterpart
The scientific surface is on true vf. Produce the **same surface binned on `vf_hat`** (other axis, same rows, same bins).
The **padding** = for a true-vf bin passing 0.11, the `vf_hat` bin whose p95 matches it. The vf_hat↔true relationship is
already measured — `p3_results/ap31/vf_hat_bias.json`: median(true/vf_hat) = 0.9899 over 337 316 CLEAR+LIVE frames — cite
it, do not refit a model.

### 0.10 Two pre-registered sub-questions
- **(a) The upper gate's rejects.** Among pre-stop decisions with `vf_hat > 1.036` (7–41 % of true-clear decisions,
  STEP96 §3): n, and the e_pos tail (primary and secondary). STEP82 rev 2 found "well-localised true-clear rejects, p95 < 10 mm
  on every population". If p95 ≤ 20 mm here, the upper gate discards good data and Item 1 family (d) has a clean target.
  **Actionable; in the decision rule.**
- **(b) Range-dominated → occlusion-dominated inflection.** Frozen method: per true-vf bin, OLS of e_pos (primary) on
  `r_true` over pre-stop rows; report slope with 95 % CI and intercept. "Range-dominated" = slope CI excludes 0. The
  inflection is the highest vf bin, descending from ≥ 0.95, at which the slope CI first includes 0 or the intercept exceeds
  20 mm. **Exploratory: reported, not in the decision rule.** (STEP85's 0.27 was a fit choice; this one is frozen so it
  cannot be re-chosen.)

### 0.11 Decision rule, both directions
- **A region exists**: some cell with true vf **< 0.90** has **primary p95 e_pos ≤ 20 mm** and passes 0.7 → that region
  is the evidence base for `usable_view_v2`; Item 1's family (c)/(d) is read against it (§1.6).
- **No such region**, or every candidate cell fails 0.7 → **0.90 stands as the operational bar on this evidence**, and the
  41–48 % never-clear population is a **budget** problem, not a threshold problem. **Recorded as a result.**
- **Falsifier of the premise:** if the ≥ 0.95 cells themselves fail p95 ≤ 20 mm at some range, localisation is
  range-limited before it is visibility-limited and the question is mis-posed; report and stop.

### 0.12 What this does not license
No retroactive change to any `first_stop_v1` result. Evidence for `usable_view_v2` only. If v2 later replaces the endpoint,
**the Q1 claim does not transfer**: a driver superior under one acceptance rule need not be superior under another. v2
governs future work.

---

## ITEM 1 — ACCEPTANCE-v2 (offline sizing on stored trajectories)

### 1.1 Header
Acceptance is the lever (STEP96): acceptance failures outnumber fixation 7–19× on every row; the camera holds clear views
85–180 decisions while the gate's best run is median 1, max 9; the refusal is **claim flicker** (no-claim on 0.60–0.93 of
true-clear decisions), with the **1.036 upper gate** secondary (0.07–0.41) and the 0.90 lower gate never (0.000). Because
`claim = c_hat ≥ 0.90 ∧ border ∧ FK` and border/FK refuse ≈ 0.000, **the flicker is `c_hat` crossing 0.90.** The sweep is on
`c_hat`, not the boolean.

### 1.2 The superset constraint (why this is exact offline, and what it excludes)
A candidate rule v2 is scored on the stored trajectory. That is exact only if v2 fires **at or before** v1 on every episode:
up to v1's stop the trajectory is real, after it the pose is held. **Every candidate below is a superset of v1 by
construction.** The constraint is nevertheless a **checked assertion**: `fire_step_v2 ≤ fire_step_v1` on every episode where
v1 fired; any violator is a bug in the implementation, reported, and the candidate is dropped. **What is excluded:** any rule
that can fire later than v1 (an added stability condition, a raised threshold) cannot be sized offline and needs live cells.

### 1.3 The scoring of a candidate
Replay each episode: v2's stop = the first k ≤ 300 at which v2's predicate has held for its required count; truth at the stop
= `s_k` per the contract's mapping; **A/B/C exactly as `first_stop_v1` classifies them, with v2's stop in place of v1's.**
Primary: **`correct_stop_at_300`** (a false stop already counts against it by ending the episode).
**Mandatory secondary (reported for every candidate):** B count; **false-stop localisation** `e_lat` at the stop, p50 and
p95; C count; the fire-step shift distribution vs v1.

### 1.4 The candidate family (frozen; 38 candidates)
Frozen predicate v1: `accept = claim ∧ 0.90 ≤ vf_hat ≤ 1.036`, 10 consecutive. `border ∧ FK` are kept in every candidate.
- **(a) m-of-n on the frozen accept:** stop when ≥ m of the last 10 decisions satisfy v1's `accept`. m ∈ {5, 6, 7, 8, 9}. (5)
- **(b) window-mean confidence:** stop when `mean(c_hat[k−9..k]) ≥ T_c` ∧ border ∧ FK at k ∧ `vf_hat ∈ [0.90, 1.036]` on all
  10. T_c ∈ {0.70, 0.80, 0.90}. (3)
- **(c) lowered instantaneous threshold:** `claim' = c_hat ≥ T'_c ∧ border ∧ FK`, 10 consecutive, band unchanged.
  T'_c ∈ {0.70, 0.80, 0.85}. (3)
- **(d) upper-gate relaxation:** `vf_hat_max ∈ {1.10, 1.20, ∞}`, everything else v1. (3)
- **(e) products:** (a) × (d) and (c) × (d). (15 + 9 = 24)
Superset proof per family: (a) m < 10; (b) ten consecutive `c_hat ≥ 0.90` implies mean ≥ 0.90 ≥ T_c; (c) T'_c < 0.90;
(d) larger max; (e) products of supersets.

### 1.5 The veto, numeric
**X: primary `e_lat` at false stops, p95 ≤ 30 mm** (0.4's outer bound), computed over the candidate's B episodes pooled over
the seven rows (a per-row p95 on 16–34 episodes is too thin). A candidate that fails X is reported and excluded regardless of
A. Rationale: a false stop is only a failure by the 0.90 convention; what reaches the gripper is e_lat. **This is where Item 0
and Item 1 couple** — Item 0's curve says whether e_lat ≤ 30 mm at sub-0.90 visibility is even plausible.

### 1.6 The every-row criterion, stated
A candidate **wins** iff, with ΔA = A_v2 − A_v1 paired per scene:
1. **ΔA ≥ 0 on all seven rows** (raw, per-row); and
2. **Tango 95 % lower bound of ΔA > 0 on the circle row**; and
3. **veto X satisfied.**
Justification: (1) guards against a rule that fixes one driver's failure mode and breaks another's — an acceptance rule is
shared by every driver; (2) puts the registered effect on the canonical comparator only, avoiding 7× multiplicity; (3) is the
consumer's bar. If several win, the one with the largest circle-row lower bound is the candidate; ties broken by fewer B.
**Consistency with Item 0** is reported, not enforced: whether the winner's implied operating point lies in Item 0's region.

### 1.7 Pools
- **22345–7 is DEMOTED to a development pool** for Item 1 (every STEP96 number came from it; a threshold read off it is
  fitted to it). With 38 candidates the winner's dev-pool ΔA is subject to winner's curse; that is what confirmation is for.
- **Confirmation seeds: 42345, 42346, 42347.** Verified 2026-09-16: no occurrence in `scripts/`, `tools/`, `artifacts/`,
  any plan or handoff; no result directory; none is in the training family `30000 + 7·i` (32345 = 30000 + 7·335 **is**,
  which is why 32345–7 were rejected); disjoint from 12345–7 and 22345–7. `test_ap_scene_disjoint.py --validation` must be
  run against them before use.
- **Confirmation = 3 circle cells on 42345–7 (≈ 3 min GPU), scored v1 and the single winner v2**, paired, Tango lower bound
  > 0 required. The benchmark pool 12345–7 is **not** touched.

### 1.8 Decision rule, both directions
- **A winner exists and confirms** → `acceptance_v2` is frozen as a separately versioned contract (`AP_EPISODE_CONTRACT_
  acceptance_v2.json`), governs the D2 `usable?` box and future work; v1 rows are re-scored under it as a **robustness
  read** only.
- **No candidate wins on the dev pool, or the winner fails confirmation** → **the flicker is upstream, in the student's
  confidence stability; a RETRAIN question; recorded as a result.** No gate change is adopted.
- **Falsifier of the premise:** if every candidate's gain comes with B rising past the veto, the "acceptance" population of
  STEP96 was not well-localised and the STEP96 attribution is wrong in the direction that matters; report it as such.

---

## ITEM 2 — THE D2 "BEST" SCORING SIGNAL

### 2.1 Question
"Return to BEST" works only if the **deployable** signal's argmax lands where the **true** best view was. Measurable now.

### 2.2 Procedure (frozen)
Per episode, pre-stop rows, for each deployable candidate S:
`S ∈ { vf_hat, c_hat, mean10(vf_hat), mean10(c_hat), c_hat·vf_hat }` (mean10 = trailing mean over 10 decisions, defined from
k ≥ 9). `k* = argmax_k S_k`. **Regret** `= max_k vf_k − vf_{k*}` (true vf). **Separation** `= |k* − argmax_k vf_k|`.
Report per row and per S: regret p50 / p90 / p95, `P(regret ≤ 0.05)`, `P(regret ≤ 0.10)`, separation p50. Timeouts and
stops both included (the stop is a pre-stop row).

### 2.3 Freeze rule
The frozen BEST score is the S with the **lowest pooled p90 regret** subject to being within **0.02** of the best S's p90 on
**every** row (the every-row criterion again). If none satisfies the every-row clause, the pooled winner is frozen and the
rows it loses on are named.

### 2.4 Decision rule and falsifier
- p90 regret of the frozen S **≤ 0.10** → BEST-as-argmax-of-one-scalar is supported; D2 stores `(q, S, k)` at the running
  argmax.
- p90 regret **> 0.20** → **falsified**: on ≥ 10 % of episodes "return to BEST" returns to a materially worse view than the
  true best; the store must hold **multiple** candidates or a different signal. Between 0.10 and 0.20: supported with a
  top-k store (k = 3) and the regret of the best-of-3 reported.
- Reminder, stated so nobody over-reads the sim milestone: in sim, recovery on return is near-guaranteed by determinism
  (same q → same view). The D2 milestone's real content in sim is **return feasibility** (walls/CBF on the way back),
  **settle time**, and **deployable-score consistency at re-verification**. Fresh-perception verification is a hardware test.

---

## ITEM 3 — THE TRAINING-BUDGET RULE (diagnostic runs only)

### 3.1 Scope split
**CLAIM runs** (anything that would enter a G1-style comparison) keep PHASE_B's fixed 2000 iterations. **DIAGNOSTIC runs**
(Item 4 and any later ablation) may stop early under this rule. The split is the protection against turning "did not learn
yet" into "cannot learn" on a claim.

### 3.2 The statistic
`A_b` = CORRECT_STOP fraction over the episodes ending in iteration block b (100 iterations; ~1440 episodes at N = 128,
24 steps/iteration; from `train/episodes.csv`, column `step` = total env steps, `iters` from `summary.json`).

### 3.3 The rule (two-window)
At the end of block b (b ≥ 2K−1): **fire if `mean(A[b−K+1..b]) − mean(A[b−2K+1..b−K]) ≤ δ`.** Effective floor = 200K
iterations; hard floor 300; ceiling 2000. Fire = stop training, checkpoint, record the fired iteration.

### 3.4 Calibration (document-side, from the five existing `wd1_wt0` curves — old-root seeds 0/1, new-root seeds 2/0/1;
never pooled with each other, each an independent flat curve)
`artifacts/sprint1_prereg_2026-09-16/item3_calibration{,_v2}.{py,txt,json}`:
- per-block binomial SE at n ≈ 1440: **0.0127**; observed per-curve block std 0.0135–0.0151 (= binomial, no excess);
  block-to-block |diff| p95 0.037, max 0.048.
- SE of the two-window difference: K=2 0.0127, **K=3 0.0104**, K=4 0.0090, K=5 0.0080.
- **Slope blindness** (the rule cannot see a rise slower than δ/K per block): K=3, δ=0.015 → 0.005/block = **+0.075 over
  1500 remaining iterations** missed at worst; δ=0.020 → +0.100; K=4, δ=0.015 → +0.056.
- **Fired-iteration table:** every (K ≥ 2, δ ≥ 0.010) fires at its floor on all five curves (K=3 → **600** on all five;
  K=4 → 800–900); forgone gain `A(last quarter) − A(at fire)` at K=3: **−0.017 … +0.037**, all within 3 SE of zero.
**What these curves can and cannot calibrate:** all five are flat from ~200, so they fix the **noise level** and show the rule
does not false-fire on noise; they **cannot measure the miss rate on a rising curve** — none exists yet.

### 3.5 The frozen choice
**K = 3, δ = 0.015** (≈ 1.5 SE of the difference; floor 600; ceiling 2000). Conservative alternative recorded: K = 4,
δ = 0.015 (floor 800, blindness +0.056). **On the first run the rule did not calibrate on — Item 4's — it is RECORDED, not
enforced**: the run goes to 2000, the fired iteration is logged, and the forgone gain is measured. Only after that may the
rule govern a diagnostic budget, and the choice between K = 3 and K = 4 is made on that run.

### 3.6 Decision rule
Item 4's curve: forgone gain at the recorded fire ≤ 0.03 → the rule is adopted for diagnostics. > 0.03 → the rule missed a
learner; K/δ are re-derived from that curve and the rule stays recorded-not-enforced for one more run.

---

## ITEM 4 — TIER 2, RE-POSED (the privileged actor, scored past the gate)

### 4.1 Why re-posed
STEP96: the acceptance gate refuses 60–93 % of genuinely clear decisions. A privileged actor scored on `correct_stop_at_300`
would be measured through that gate; a null could not separate "the observation is insufficient" from "the gate refused what
the actor found". The endpoint is declared **now**, privileged, bypassing the gate.

### 4.2 The run
One policy, one seed (a diagnostic, not a claim): the Phase C env with the actor's observation extended by the **true**
quantities — true vf, true bearing in the tangent frame, and the occluder geometry (`occ_sector` from the privileged depth
buffer) — critic unchanged; everything else `wd1_wt0` verbatim (reward w_dense = 1, w_time = 0; PPO cfg; training seed
`30000 + 7·3 = 30021`, the next unused index). Trained under §3.5 recorded-not-enforced (to 2000).

### 4.3 Endpoints (paired vs the pinned circle on 22345–7, Tango 95 %)
- **Primary: max true vf over the episode** (pre-stop rows; the stop is a row).
- **Secondary: time-in-clear** = number of decisions with true vf ≥ 0.90.
- `correct_stop_at_300` is **reported and labelled gate-limited; not the decision.**

### 4.4 Decision rule, both directions
- Primary Tango lower bound **> 0** → privileged information improves view-finding under this executor and budget; **the
  observation is a bottleneck for the deployable actor**; Phase D′ is licensed, with a deployable proxy for what helped.
- Primary lower bound **≤ 0** → even privileged information does not improve view-finding; **the ceiling is the executor /
  budget, not the observation**; Phase D′ is **not** licensed; the budget and the executor become the object.
- **Falsifier of the re-posing:** if the primary shows a gain but time-in-clear does not, the actor finds better peaks it
  cannot hold — a fixation effect STEP96 did not see in the drivers; report it as new.

---

## What each item needs in GPU time, later (none is run by the next task)

| item | GPU | what |
|---|---|---|
| 0 | **0** | all on stored cells |
| 1 dev | **0** | all on stored cells |
| 1 confirmation | **≈ 3 min** | 3 circle cells on 42345–7, after `test_ap_scene_disjoint.py` |
| 2 | **0** | all on stored cells |
| 3 | **0** | document-side calibration done; enforcement waits on Item 4 |
| 4 | **≈ 3.5 h** | one training run to 2000 + 3 validation cells |
| (owed, independent) | ≈ 3 min | the three true-vf memory cells, `run_truevf.sh` |

## Not in scope of the task that wrote this
Running Item 0's analysis; running Item 1's sweep; any GPU cell; the true-vf cells; the confirmation cells; any code change to
the acceptance predicate in the live harness. The next task reads this file and its sha256.
