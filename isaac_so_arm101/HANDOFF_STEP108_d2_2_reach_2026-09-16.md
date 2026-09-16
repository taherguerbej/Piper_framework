# STEP108 — D2-2: v5-R reaches from the D2 estimate. As registered (window 300): NOT closed — premise. Window 600 (amendment 3): 288 vs 197 reaches, +91 scenes [+0.196, +0.283], reach-given-latch 0.983 — NOT closed on the letter of the veto (4 latched envs > 100 mm, none a wrong estimate)

**2026-09-16 20:20–21:10. Two roots, both kept as run, nothing re-scored: `p3_results/d2_2_reach_2026-09-16/` (as registered, reach 300,
source sha `bfb296bf…`) and `p3_results/d2_2a_reach600_2026-09-16/` (amendments 3 + 4, reach 600, `--steps 1400`, source sha `9d9d5164…` =
the committed `ap1_osc.py`). Both chains: default-task sweep no-op gate PASS (bit-identical), N=8 smoke OK, gate 6.1 PASS. Runners
`run_d2_2_reach.sh` / `run_d2_2a_reach600.sh`, scorer `reach_score.py` (pool now an env var, default output unchanged, diffed).**

## 1. As registered (reach window 300): NOT closed — premise: OFF reach-given-latch < 0.90
| | latched | reach_success | given latch | `t_reach` p50 | end err p50 (latched) | latched & end > 100 mm |
|---|---:|---:|---:|---:|---:|---:|
| D2 | 293/384 | 87 | 0.297 | 265 | 25.8 mm | 18 |
| OFF | 225/384 | 69 | 0.307 | 265 | 25.2 mm | 14 |

Paired D2 − OFF 87 vs 69, Δ +18, Tango [+0.023, +0.076]. **Cause = the window, not the reacher or the estimate:** v5-R closes from REST at
~1 mm/decision; at the last row 126 of 293 latched D2 envs were still converging (p50 28 / p90 85 more decisions needed, 1 stalled; OFF 92
converging, 2 stalled). Recorded as amendment 3 (window 300 → 600) before the rerun. Two facts for the record: v5-R's training env sets
`right_arm.velocity_limit_sim = 0.15` (`dual_piper_v5r_env_cfg.py:349`) and the vel15 task raises only the LEFT arm, so v5-R reaches here
on the plant it was trained on; and 27 of OFF's 186 "timeouts" had latched from stops AFTER the 300-decision budget (no mask in the OFF
arm) — outside the contract, conservative for D2, masked in both arms by **amendment 4** (`03b7c80ae`) before D2-2a.

## 2. D2-2a (reach window 600): the reach transfers; the veto fires on its letter
| | latched | reach_success | given latch | `err_at_reached` p50/p95/max | end err p50 (latched) | `t_reach` p50 | latched & end > 100 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| D2 | 293/384 (95 via verify) | **288/384** | **0.983** | 10.8 / 17.3 / 27.3 mm | 5.0 mm | 317 | 4 |
| OFF | 199/384 (0 late) | 197/384 | 0.990 | 10.2 / 16.7 / 18.6 mm | 4.2 mm | 317 | 1 |

- **PRIMARY reach_success paired D2 − OFF: 288 vs 197, Δ +0.237 (+91 scenes), Tango95 [+0.196, +0.283]**, discordant 93 (D2-only 92,
  OFF-only 1 = seed 22345 env 104, where OFF stopped at k = 231 and D2 neither stopped nor verified — the perception floor).
- Premise holds (OFF 0.990 ≥ 0.90); D2 reach-given-latch 0.983 ≥ 0.90; Δ ≥ +6; lb > 0; contacts 0 (`inter_arm_min` ≥ 0.05 m on every reach).
- **By latch type:** stop-latched 196/198 = 0.990 (OFF's own rate), **verify-latched 92/94 = 0.979** — the returned-and-verified BEST view
  delivers a reacher-grade estimate at the same rate as a search stop. Latch estimate error p50 2.7 mm, max 17.2 mm. Every success lands by
  decision 396 of 600.
- **End to end, this plant, 384 scenes: 288 (75 %) end with the right-arm link6 within 3 cm of the true target held 30 decisions, from a
  30 s memory search; of the 96 that do not, 91 never latched (timeouts whose verify did not fire) and 5 latched but did not reach.**
- **Registered decision line: `NOT closed — veto`.** The veto (§3: "any reach that ends > 10 cm on a LATCHED env … a confidently wrong estimate
  reached with confidence") fires on 4 D2 envs. None is what it names — the estimate is ≤ 17 mm on all four:
  - 1 **schedule leak** (22345 env 0): the verify fire is not bounded to the verify window, fired at k = 1169 inside the reach window; v5-R got
    220 decisions and ended at 153 mm still closing. One-line fix, sibling of amendment 4; impossible in the frozen 790-row D2 cells.
  - 3 **v5-R failures** (22346 env 105 / 119, 22347 env 49): targets inside v5-R's training box with 5–20 successes within 5 cm; v5-R commands
    joint 2 to its lower limit (0.157) while the joint sits at 1.9–2.4 rad and moves ≤ 0.1 rad per 100 decisions (blocked or saturated —
    not the left arm, ≥ 0.05 m). Env 119 fails identically in OFF. 3/292 = 1.0 % vs v5-R's in-env 3.8 % (success_at_3cm 0.9621).
- §4 (iii) says stop and report; I stopped. **`D2_2_REACH_PREREG_AMENDMENT_5_DRAFT_2026-09-16.md` (NOT committed, NOT in force)** proposes,
  for the promotion run on the registered pool 62345/62346/62348: (a) wrong-estimate veto = latched, end > 100 mm AND latch error > 20 mm,
  must be 0; (b) reacher-failure budget = accurate-estimate envs ending > 100 mm ≤ 3.79 % of latched (v5-R's own rate); (c) contact unchanged;
  plus the fire bound. Offline, D2-2a reads 0 / 4 ≤ 11.1 / 0 under (a)–(c) — a reason to run the confirmation, not a decision. Scorer
  `reach_score_a5.py`; runner `run_d2_2b_confirm.sh` (identical to 2a apart from pool and root, diffed; runs both scorers). **Not launched.**

## 3. Corrections and retractions
- My first-cell diagnosis of the as-registered run ("window truncation") is confirmed by the rerun; the "bridge-rate" wording in STEP107's
  plan was loose — the right-arm term is v5-R's J5-clipped joint-position term under the 0.15 rad/s actuator limit, and the slow approach is
  v5-R's trained behaviour from REST, not a plant mismatch.
- Nothing in §1 is re-scored; the 87-vs-69 line is the as-registered result and stays.

## 4. Hand-back
Approve or edit amendment 5, then (from a clean shell, no heredoc — the guard self-matches):
`cd /mnt/data/oscbf-piper-fork/artifacts/d2_2026-09-16 && setsid nohup bash run_d2_2b_confirm.sh > run_d2_2b_confirm.log 2>&1 < /dev/null &`
(~25 min; the fire bound must be applied and the amendment committed first — I will do both on your word.) If the confirmation closes, the
contracts' `governs` extend to the reach handover and the next document is the hardware plan. U-stop stays parked, sized and ready.

## 5. Files
- Records: `D2_2_REACH_PREREG_AMENDMENT_4_2026-09-16.md` (`03b7c80ae`), this handoff, `HANDOFF_STEP107` (vel15 comparators), draft amendment 5.
- Code: `scripts/rsl_rl/ap1_osc.py` — `--d2-reach / --d2-reach-steps`, `_park_right`, `d2_latch`, the reach scoring, amendment-4 mask (as run).
- Artifacts (`oscbf-piper-fork/artifacts/d2_2026-09-16/`): `run_d2_2_reach.sh`, `run_d2_2a_reach600.sh`, `run_d2_2b_confirm.sh`,
  `reach_gate61.py`, `reach_score.py`, `reach_score_a5.py`, `run_vel15_comparators.sh`, `vel15_comparators_score.py`, logs.

## 6. Live demo + recording (22:00)
`run_d2_2_live.sh` scanned seeds headless at N=1 and picked **22347** (timeout → BEST row 46, c_hat 1.00, true vf 0.88 → return reached →
verify at k=740, estimate 4.2 mm → v5-R reached at +345, 5.8 mm). The live viewer replay of the same seed **stopped directly at k<300**
(perception-path nondeterminism, standing rule 7) and reached from the stop latch; the offscreen recording (`run_d2_2_offscreen.sh`, frame
dumps every 2 decisions, nothing on the display) reproduced the scan's full chain: **`video/d2_2_reach_seed22347_third_and_wrist.mp4`**
(1280×480, 46 s, 15 fps; third-person | annotated wrist) and `..._wrist.mp4`. Root `p3_results/d2_2_live_2026-09-16/`. N=1 draws easy scenes;
this is a demo, not a number.
