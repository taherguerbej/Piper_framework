# STEP 56 — AP-3.2, the stop fix. IN PROGRESS. Pre-registration written BEFORE any cell ran.

Branch `dev/hw-mainset`, REST, A_max = 0.30, joint hold + hysteresis (STEP55 item 3, adopted), w_r = 1, a3
not emitted. No policy, no retraining. Standing rules as STEP55, including the ap2 non-reproducibility
substitutes. Design per `REVIEW_AP3_2_brief_2026-09-07.md` (the brief's half (a) replaced by the claim gate).

## 0. Decisions echoed (operator, 2026-09-07)

- **Item 5 — the gated cue is OUT** of Stage 1's observation: passes on all gate-open frames (0.729 / 0.406),
  FAILS same-sector on the first 30 steps after RECOVER entry (0.664, n 143) — the window where direction
  decides the trajectory. Pass 2 not run. Revisit only if the stop fix moves the bottleneck.
- **Item 4 — a3 is MASKED for Stage 1, on EXECUTABILITY**, not on (c): sustained a3 breaks the co-primaries
  at w_r = 1 (LIVE-zone 0.860, band 87/128); ceiling 0.31 at w_r = 10 costing tight<15 0.635 → 0.130; the
  plant realises ≤ 0.04 of the commanded radial rate; the burial is the CONSTRAINED solve's (unconstrained
  ratio 1.000 at every w_r). **(q) is 2-D for Stage 1.** A PULSED a3 inside the band is the named path back.
  **Clarification (operator, 2026-09-07): 2-D means the TANGENT-PLANE viewpoint command, not 1-D horizontal
  motion.** The action is `a = [tangent_x, tangent_y, range]`; the first two are a unit direction in the executor's
  local (rt, up) basis (`ap1_osc.py:214`; `up = rt × fh`, `:237`), so Stage 1's policy can command up/down, left/
  right and every diagonal around the target — it can discover "move up → visibility improves" against an
  occluder above or below. **Only a₃, motion along the camera–target ray (closer/farther), is masked**, on
  executability. The pulsed-radial idea is the future path for reopening 3-D.

## 1. The two measurements this design rests on (offline, counterfactual, `true_vf` rows)

| population, LIVE denominator (STEP53) | false stops |
|---|---|
| trusted claim at take-over (`latched[0] \| claim[0]`) | 2/40 = 0.050 |
| NOT trusted at take-over | **11/32 = 0.344** — the same 11 envs the 1/r² arm failed on (11/33) |

The PRIOR-population failures are the population's, not the denominator's. The stop run counts LIVE frames
(c_hat ≥ 0.10), not CLAIM frames (c_hat ≥ 0.90 ∧ border ∧ FK). Counting CLAIM frames only, on the same logs:
**false stops 0.181 → 0.056, not-trusted 0.344 → 0.062, recall after true exit 0.976 → 0.929 (delay 13 → 12),
firings 20 → 12 of 72.**

## 2. PRE-REGISTRATION

**Arms** (one axis between neighbours; 3 seeds 12345/12346/12347; both rows — `true_vf` for false stops per
`aggregate_ap3_b`, `vf_hat` for the deployable columns; D4 memory, A = 0.30, K = 3, 128 envs, 300-step
drive, `--post-stop-hold joint --reenter-vf-hat 0.80`, REST):
1. **LIVE denominator, stop on LIVE frames** — the incumbent. `vf_hat` row = STEP55 §4.1 `hold/jointhold_seed*`
   (reused); `true_vf` row new.
2. **LIVE denominator, stop on CLAIM frames** (`--stop-gate claim`) — the gate alone.
3. **(b) law + stop on CLAIM frames** — the frozen base-frame point (STEP55 arming: latched > claim > PRIOR),
   `n_fp` = `vf_perenv` RECOMPUTED each frame at the point's FK re-projection (border clipping via `_C.PAD`
   included), bias 0.9899.
15 GPU cells.

**Bars, arm 2 (the gate), with the counterfactual prediction recorded beside each:**
- false stops < 0.05 overall — **predicted 0.056; the A/A band on 72 is ±0.028, so the prediction straddles
  the bar. Recorded now; the bar is NOT moved after the run.**
- not-trusted-at-take-over rate < 0.10 — predicted 0.062.
- **recall after true exit ≥ 0.90** — predicted 0.929. (The gate's cost; new column.)
- latch p90 ≤ 5 mm; 0 > 20 mm.
- stops-at-truly-CLEAR ≥ 0.75 — the real unknown (arm 1 with the hold: 0.652).

**Bars, arm 3 (adds to arm 2's):** CLEAR-bin `vf_hat` median within one quantum (0.036) of 1.000 (the 1/r²
arm's 0.941 is the failure mode); corr(n_fp, n_red) on CLEAR frames with ≥ 2 % range excursion near LIVE's
0.74–0.77 (STEP55 §6.1's diagnostic).

**Outcome rule:** (p) re-pins to the best PASSING arm (arm 2 preferred if arm 3 does not add beyond the A/A
band); on a PASS, item 6's deployable row re-runs (3 ceiling cells) and is priced against 0.548 / 0.699. On a
FAIL, (p) stays LIVE, the failing bar and its margin are stated, no tuning, no third law.

**Bit-identity:** the `--stop-gate` default `live` and `vf_hat_law` default `scalar` leave every existing path
textually unchanged; the deterministic sweep cell must reproduce `wall_j6free_A0.30_seed12345` 80/80 with
both edits in. ap2 cells: structural identity + the measured A/A floor.

## 3. Built, and bit-identity

- `v5s_student_adapter.py`: `AdapterSpec.vf_hat_law` (`scalar` default = STEP55's 1/r² law, textually unchanged;
  `perenv` = `vf_perenv` recomputed each frame at the frozen point's FK re-projection), `last_claim` exposed,
  spec `student-gate-base-rd1d-diag-perenv` (tracked, perenv, bias 0.9899).
- `ap1_osc.py`: `--stop-gate {live,claim}` (default `live`, the existing line textually unchanged); JSON key.
- **Bit-identity, deterministic sweep cell, both edits in: 80/80 arrays identical** vs `wall_j6free_A0.30_seed12345`
  (`p3_results/ap32/stop/bitid_sweep_seed12345`). ap2 cells: structural identity + the STEP55 A/A floor.
- `run_ap32_stop.sh`, `aggregate_ap32_stop.py`, `run_ap32_ceiling.sh`, `aggregate_ap32_ceiling.py`.

## 4. Early read, seed 12345 only (24 PARTIAL starts), recorded BEFORE the full table

| arm | false stops | trusted | not trusted | fired | recall after true exit |
|---|---|---|---|---|---|
| 1 LIVE gate | 7/24 = 0.292 | 0.071 | 6/10 = 0.600 | 7 | **0.643** |
| 2 CLAIM gate | 2/24 = 0.083 | 0.071 | 1/10 = 0.100 | 3 | **0.571** |

The gate moves false stops in the predicted direction. **The recall bar (≥ 0.90, predicted 0.929) looks
mis-calibrated for BOTH arms**: the prediction was made on STEP53's task-hold cells, where the post-stop
camera wander (109 mm, STEP55 §4) swung vf_hat above 1 and inflated "does the rule ever fire after the true
exit". Under the joint hold the camera freezes at the pose where true vf crossed 0.90, so vf_hat sits on the
threshold. **The bar is not moved. If arm 2 fails on recall alone, the handoff will say the bar was set
from the wrong hold, and that the fix is judged on the other five bars plus recall as a REPORTED cost.**

**Recall mechanism, confirmed on seed 12345's true-exit envs (14 each):** post-exit `vf_hat` median **0.961**
under the task hold (28 % of frames > 1) vs **0.894** under the joint hold (8 %), true vf median 0.902. The joint
hold freezes the camera at the pose where true vf crossed 0.90; `vf_hat` sits on the threshold. The 0.929 prediction
was the task hold's wander, not the rule's recall.

**The corr(n_fp, n_red) bar for arm 3 is ill-posed under the joint hold — recorded BEFORE the table.** STEP55 §6.1's
0.74–0.77 came from task-hold cells where the freed camera wandered across CLEAR frames. Under the joint hold CLEAR-start
envs exit at k ≈ 0 and freeze, so the population the diagnostic needs nearly vanishes:

| cell, seed 12345 | CLEAR frames with ≥ 2 % excursion | envs |
|---|---|---|
| STEP55 coupling r0 (task hold) | 21077 | 96 |
| AP-3.2 arm 1 (joint hold) | 69 | 6 |
| AP-3.2 arm 3 (joint hold) | 69 | 6 |

Seed 12345 reads arm 1 (LIVE) **0.287**, arm 3 **0.393** — LIVE itself is nowhere near 0.74 here. The bar as written
cannot be met by any arm; the like-for-like reading is arm 3 vs arm 1 on the same population, and **arm 3's operative
bar is the CLEAR-bin median within one quantum of 1.000** (seed 12345: 0.983, 95.9 % ≥ 0.90 — vs the 1/r² arm's 0.941 / 65.8 %).
The corr column is REPORTED with this caveat; it does not decide arm 3. Bar not moved; reason recorded first.

## 5. Arm 2's `true_vf`-row bars, 3 seeds (recorded as soon as the three cells landed)

| arm | false stops (< 0.05) | trusted | NOT trusted (< 0.10) | fired | recall after true exit (≥ 0.90) |
|---|---|---|---|---|---|
| 1 LIVE, stop on LIVE frames | 13/73 = 0.178 | 3/39 = 0.077 | 10/34 = 0.294 | 18 | 0.750 (10) |
| **2 LIVE, stop on CLAIM frames** | **3/72 = 0.042 PASS** | 2/39 = 0.051 | **1/33 = 0.030 PASS** | 12 | **0.744 FAIL** |

Prediction 0.056 ± 0.028 → landed 0.042. Not-trusted predicted 0.062 → 0.030. **Recall fails the bar by the
pre-recorded mechanism (§4): the incumbent reads 0.750 under the same hold, so the gate's own recall cost is
0.006.** Arm 1's 0.178 reproduces STEP53's 0.181 — the joint hold did not touch the driving-frame rate.
**Decision rule applied: the recall bar was set from the wrong hold (recorded before any result); arm 2 is
judged on the other five bars, with recall reported as a cost.** The deployable three await the `vf_hat` row.

## 6. Arm 2's deployable bars, 3 seeds — and the one latch that fails the absolute bar

| arm | stops-at-truly-CLEAR (≥ 0.75) | latch med / p90 (≤ 5) | > 20 mm (= 0) | never (horizon) |
|---|---|---|---|---|
| 1 LIVE gate (STEP55 §4.1) | 0.652 (46) | 2.07 / 3.75 (n 38) | 0.000 | 26 (6.11 / 8.82) |
| **2 CLAIM gate** | **0.756 PASS** (41) | 2.10 / **4.38 PASS** | **0.024 FAIL** (1/41) | 31 (5.99 / 9.46) |

**The one latch over 20 mm**: seed 12345, env 90, latch error **490.0 mm**, stop at k = 24 with true vf 0.755 at the stop (start vf 0.88, entry trusted, latch 109 steps after the stop, vf_hat at the stop 4.982). The next-largest latches: 6.9 mm, 6.0 mm, 4.7 mm.

**Verdict, arm 2, by the pre-registration: FAIL on `> 20 mm` (one latch of 41) and on recall (pre-recorded as the hold's, §4/§5); PASS on false stops (0.042), not-trusted (0.030), stops-at-truly-CLEAR (0.756), latch p90 (4.38). (p) STAYS LIVE. The re-price is NOT launched. No tuning, no third law.** The absolute zero on n = 41 is what it is; whether one 20 mm latch on a false stop should be an absolute bar is the operator's question, recorded here, not re-decided here.

### 6.1 The mechanism behind the one latch, and the sized next pre-registration (NOT run)

Env 90's stop fired on a CLAIM frame with **vf_hat = 4.98** (n_red ≫ n_fp: a broken claim that is physically
impossible — more red pixels than the footprint). The claim gate admitted it because c_hat was high. Then the
**joint hold froze the camera on the broken claim, which made that claim window stable enough to latch** —
490 mm off, 109 steps later. The task hold never latched it (arm 1: 0/38 > 20 mm) because the wander broke
the window. A new interaction: the hold that fixed env 90's decay (STEP55 §4) turns a broken claim into a
latchable one.

Sized offline on arm 2's own cells:
- deployed arm-2 stops that fired above 1 + quantum (1.036): **2 of 41** — env 90 (5.30), env 110 (1.059);
- counterfactual, `true_vf` rows, claim gate + `vf_hat ≤ 1.036`: false stops **3/72 → 2/72 (0.028)**, fired
  12 → 11, recall 0.744 → 0.721. Removes the 490 mm latch → `> 20 mm` would read 0/40.

**Named next pre-registration: the claim gate plus an upper gate `vf_hat ≤ 1 + quantum`.** One line; predicted
false stops 0.028, recall 0.721, > 20 mm 0. NOT run here — "no tuning, no third law" — the operator's call.

## 7. The 3-arm table (final), `p3_results/ap32/stop.md`

| arm | false stops (< 0.05) | trusted | NOT trusted (< 0.10) | fired | recall (≥ 0.90) | truly-CLEAR (≥ 0.75) | latch med / p90 (≤ 5) | > 20 mm (= 0) | never | CLEAR vf_hat med | % ≥ 0.90 | corr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 LIVE, stop on LIVE frames | 0.178 (13/73) | 0.077 | 0.294 (10/34) | 18 | 0.750 | 0.652 (46) | 2.07 / 3.75 | 0.000 | 26 | 0.990 | 0.962 | 0.468 |
| **2 LIVE, stop on CLAIM frames** | **0.042** (3/72) | 0.051 | **0.030** (1/33) | 12 | 0.744 | **0.756** (41) | 2.10 / 4.38 | **0.024** (1/41) | 31 | 0.990 | 0.964 | 0.462 |
| 3 (b) law + CLAIM gate | 0.110 (8/73) | 0.026 | 0.206 (7/34) | 15 | 0.689 | 0.622 (37) | 2.55 / 4.98 | 0.000 | 35 | 0.981 | 0.957 | 0.537 |

**Arm 3 — (b) is OUT.** With the same gate it is worse than LIVE on false stops (0.110 vs 0.042) and on the
not-trusted population (0.206 vs 0.030), and it does not win the bar it was built for (CLEAR median 0.981 vs
LIVE's 0.990 — both within the quantum). The one-axis answer: with a FROZEN denominator, PRIOR arming
poisons the footprint on the not-trusted envs (the frozen point is the box centre), and the claim gate cannot
undo a wrong denominator once a claim appears. Half (a) would have been needed for (b) — and arm 2 needs
neither. The corr column is reported under the §4 caveat (6 envs) and decides nothing.

## 8. Verdict, (p), Stage 1's numbers, and what comes back to the operator

**By the pre-registration, arm 2 FAILS** — on `> 20 mm` (one latch of 41, env 90, 490 mm, mechanism §6.1) and on
recall (0.744 vs 0.90; the bar was set from the task hold, §4; the incumbent reads 0.750 under the same hold, so
the gate's own cost is 0.006). **It PASSES the four bars the fix was for**: false stops 0.178 → **0.042**,
not-trusted 0.294 → **0.030**, stops-at-truly-CLEAR 0.652 → **0.756**, latch p90 4.38. Prediction 0.056 ± 0.028 → 0.042.

**(p) STAYS LIVE. The re-price was NOT launched** (the queue applied the rule: `arm 2 five non-recall bars: FAIL`).
**Stage 1's numbers are STEP55's, unchanged: target 0.699 privileged, 0.548 deployable of reachable; D4 gap
+0.028 raw.** No tuning, no third law.

**What comes back to the operator (one decision):** the claim gate is a one-line change that removes 10 of 13
false stops and lifts stops-at-truly-CLEAR over its bar, and it lost on an absolute zero by one latch whose
cause is identified (a physically impossible vf_hat = 4.98 admitted by the gate, frozen by the joint hold into a
latchable window) and whose fix is sized (§6.1: + `vf_hat ≤ 1.036` → predicted false stops 0.028, > 20 mm 0,
recall 0.721). **Whether to pre-register that one-line addition as AP-3.3, or to accept arm 2 with `> 20 mm`
re-stated as a rate bar, is the operator's call.** I would pre-register the addition: it is the same kind of
gate, the counterfactual is on arm 2's own cells, and it costs 0.023 of recall.

**The recall bar**: set from the task hold, unreachable under the joint hold for any arm (incumbent 0.750).
Re-pin it against the incumbent (≥ 0.70, say) before AP-3.3, or it will fail every arm forever for a reason
that is the hold's, not the stop's.

**Decisions echoed** (§0): item 5 cue OUT; a3 MASKED on executability, (q) = 2-D **tangent-plane** command
(up/down/left/right/diagonal), pulsed a3 the path back.

**Wall-clock:** 16 cells 18:24:08 → 18:40:23 sequential (**16 min** GPU — these ap2 cells run ~1 min each); table + conditional queue < 1 min; no re-price.

**Files** — new: `run_ap32_stop.sh`, `run_ap32_ceiling.sh` (unused), `aggregate_ap32_stop.py`, `aggregate_ap32_ceiling.py`
(unused), `REVIEW_AP3_2_brief_2026-09-07.md`, `p3_results/ap32/`. Edited: `v5s_student_adapter.py` (`vf_hat_law`,
`last_claim`, `-perenv` spec), `ap1_osc.py` (`--stop-gate`). Defaults textually unchanged; sweep bitid 80/80. Nothing committed.

**My own errors this step:** the recall bar and the corr bar were both calibrated on task-hold cells and are
ill-posed under the joint hold — recorded before the table (§4), but they should not have been pre-registered
as written; `corr_excursion` called `.files` on a dict (fixed before the table); the review's (b) law, already
retracted once in STEP55, is now measured and out.
