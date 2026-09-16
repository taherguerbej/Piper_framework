# STEP101 — D2 built and run: SEARCH → BEST → RETURN → VERIFY. Under the registered verify rule (`acceptance_v2`) BEST-return is NOT supported (13 vs 6); under the claim-gated hold without a visibility band (`usable_view_v2`, pre-registered after D2-1a, sized on D2-1b) it converts 45 % of timeouts into ≤ 20 mm target estimates with zero false accepts (79 vs 29, Tango lb +0.20). The return itself is capped at ~55–60 % by an under-actuated wrist-pitch joint in the plant

**2026-09-16, 16:10–16:55. Commits: `967c770da` D2_PREREG (alone), `e3af12b39` amendment 1, `c63c200d8` USABLE_VIEW_V2_PREREG (alone,
sha `ef43cff5…3b67`), then this records commit. GPU: three D2 runs of 6 cells on the dev pool (D2-1 as registered, D2-1a, D2-1b), each
preceded by a passing sweep no-op gate on the edited `ap1_osc.py`; all 18 cells exit 0 / 0 tracebacks. Nothing else launched.**

## 0. What was built (`ap1_osc.py`, flag-gated, `--best-return {off,best,inplace}`; `off` byte-identical, no-op gate PASS ×3)
Search phase unchanged. Each env keeps a BEST store (top-3 `c_hat` among claim frames; fallback top-3 over all frames, flagged), resolved
at decision 300 as the most recent of the three. TIMEOUT envs then return to `q_best` through the joint-hold path (`osc.q_cmd ← q_best`),
settle, and re-verify on fresh frames with the hold counter reset at the verify start; `inplace` returns to the pose at decision 300.
New per-env outputs `d2_*`; per-step `hold_run`, `verify_fire`, `returning`. Three dated amendments: **2** (return 90 → 400 decisions;
store admits only in-envelope poses — 16–18 % of BEST picks were uncommandable), **3** (ramped return command). Scorer `d2_score.py`;
verify-rule scorer `uverify_score.py`. The Phase D grid pins are invalidated by the edit (grid already halted; noted).

## 1. Registered D2-1 result (primary = verified ∧ `e_ver` ≤ 30 mm under `acceptance_v2`; 175 contract timeouts per arm; paired)
| run | return | reached BEST | BEST verified & accurate | in-place | Δ | Tango 95 % | false verifies |
|---|---|---:|---:|---:|---:|---|---:|
| D2-1 (as registered) | 90-step | 27/175 | 14 | 8 | +6 | [−0.0086, +0.0826] | 0 / 0 |
| D2-1a (amend. 2) | 400-step | 104/175 | 13 | 6 | +7 | [−0.0068, +0.0919] | 0 / 0 |
| D2-1b (amend. 3, ramp) | 400-step ramp | 104/175 | 13 | 6 | +7 | [−0.0068, +0.0919] | 0 / 0 |
**NOT supported** under the registered rule; veto OK in all three; gates §6.2/§6.3 PASS (the §6.2 reset-edge definition was widened to its
actual mechanism — harness fired at 9 with rows 0–8 hot — one scene in 384). Two things stand regardless: **fresh-verify produced zero
false accepts in every run**, and when it fires the view is excellent (true vf p50 0.996).

## 2. Why the registered verify rule refuses BEST — and the `usable_view_v2` finding
On reached envs, perception on return matches the BEST frame almost exactly (`c_hat` 1.00 vs 1.00, `vf_hat` 0.62 vs 0.61): re-verification
is not failing on noise. **The BEST frame was never accept-eligible**: the store selects by `c_hat` among *claim* frames, and `claim` ≠
`accept` — most BEST frames have `vf_hat` 0.33–0.81, below `acceptance_v2`'s 0.90 lower bound, with the arm parked on a genuinely fair view
(true vf 0.56–0.73) and `claim` holding for the whole window. That is the bound Item 0 rev 3 said accuracy does not depend on.
**The verify window is a held pose, so any verify rule is exact offline.** Pre-registered after D2-1a (`USABLE_VIEW_V2_PREREG`, committed
before D2-1b's windows were examined), sized on D2-1b:

| verify rule (D2-1b, 175 timeouts/arm) | BEST fires / accurate ≤ 20 | in-place | inaccurate > 30 | max `e_ver` | paired Δ, Tango 95 % |
|---|---:|---:|---:|---|---|
| `acceptance_v2` = `claim ∧ 0.90 ≤ vf_hat ≤ 1.2` | 13 / 13 | 6 / 6 | 0 | 4.7 mm | +7, [−0.007, +0.092] |
| **`usable_view_v2` = `claim ∧ vf_hat ≤ 1.2`** | **79 / 79** | **29 / 29** | **0** | **18.7 mm** | **+50, [+0.205, +0.367]** |
Accurate stops by true-vf band (BEST): < 0.5: 10, 0.5–0.7: 26, 0.7–0.9: 30, ≥ 0.9: 13 — **66 of 79 are at views the 0.90 convention
calls failures, and every one is within v5-R's 20 mm bar.** U-verify WINS on the dev pool (sizing). The return carries it (79 vs 29),
not the second verify window.

## 3. The return is capped by the plant, not by D2 (amendment 3's hypothesis falsified)
Reached 104/175 under both the step and the ramped command (per-seed identical: 33/28/49). Of the not-reached, **joint 4 (wrist pitch)
dominates (18–21 of 24–27)**: inside the envelope it tracks at ~0.002 rad/decision (half the ramp, a third of the other joints, which land
at 0.000); **beyond ~1.6 rad it moves AWAY from an in-envelope target and settles at ±2.6 rad** — gravity on the folded wrist beats the
implicit PD. **It got there during the search: joint 4 leaves the envelope on 30/128 envs per cell**, i.e. the camera pose deviates from
the OSC's command on ~1 in 4 episodes. Same family as the right-arm sag/creep (memory). Plant-side fix (joint-4 gains / effort limit /
a wrist-pose constraint in the search), separate item; D2 is testable on the reached subset meanwhile.

## 4. Other findings, briefly
- **Run-to-run**: search-phase stops differ between D2-1a and D2-1b only through perception noise (the ±1/128 floor); q identical for timeouts.
- **Store rule**: 84/175 timeouts have no claim frame (fallback); after the envelope filter 36 envs lost qualifying frames. The premise
  falsifier (verify at reached BEST < 25 %) fired under `acceptance_v2` (4/104) and does NOT under `usable_view_v2` (55/104 = 53 %).
- **In-place** returns "reached" only 75 %: the pose at decision 300 can itself be outside the envelope (the same joint-4 issue).
- The 11 envs that stop, re-enter under the hysteresis, and are un-exited at 300 are excluded from the contract's timeout set (correct), and
  they re-verify easily — a population to remember for the store design.

## 5. Next (nothing launched; the prereg's confirmation is the operator's)
1. **U-verify confirmation on the fresh pool 62345 / 62346 / 62348** (`USABLE_VIEW_V2_PREREG` §5): `test_ap_scene_disjoint.py` first; 3 `best`
   + 3 `inplace` cells with `--best-return … --d2-return-steps 400` (≈ 15 min); `D2_ROOT=… uverify_score.py`. Support = Tango lb > 0 ∧ Δ ≥ +6
   ∧ veto. If it holds, `usable_view_v2` becomes the D2 verify contract and D2-2 (reach from verified views, `v5s_phase1b.py`) follows.
2. **U-stop offline sizing** (CPU, 0 GPU): the same rule as the SEARCH stop on the seven dev rows (exact on four), endpoint accurate-stop
   ≤ 20 mm, max veto — the document's §2 second use.
3. Joint-4 plant fix, then re-measure the reachable fraction.
4. Still owed: the three true-vf memory cells; the FK-mask sweep stays paused.

## 6. Retractions in this step (mine)
Amendment 3's diagnosis ("step-command actuator saturation") — falsified by D2-1b; the cause is joint-4 under-actuation present in the
search itself. My first D2 scorer's §6.2 reset-edge pattern (9-vs-10 only) was too narrow. The first verify-rule count (85) included 11
re-entered envs outside the contract's timeout set; the registered-population figure is 79.

## 7. Files
Committed with this handoff: `scripts/rsl_rl/ap1_osc.py` (D2 flag + amendments 2–3), `oscbf-piper-fork/artifacts/d2_2026-09-16/*`
(runners, scorers, patches, logs), D2 amendments 2–3, PROJECT_STATE. Results (untracked): `p3_results/d2_2026-09-16/`,
`p3_results/d2_1a_2026-09-16/`, `p3_results/d2_1b_2026-09-16/` (each with `d2_score.txt`; 1a/1b with `verify_rules_offline.txt` /
`uverify_score.txt`).
