# STEP 41 — Phase 1b closed by a RETRACTION, not an amendment: **STEP40's never-latched envs, false latches, (j′) would-be aborts and end-of-rollout drift were all one harness bug — the 400-step transition plus the 1050-step rollout overran the 36 s episode and every env RESET at step 678.** With the episode length fixed, the STEP40 configuration latches 128/128 envs on every seed in ~9 steps, 0 false latches, reaches 128/128, and ends 2.4–2.9 mm from the target. Amendment (l) was NOT committed: its premise (camera motion breaking the range window) has no failures to explain. Steps 2–3 not run, per the STOP rule.

Policies frozen. N = 128, 3 seeds. Wall-clock ~15 min.

---

## 0. RETRACTION of STEP40 §B3

The trace of the STEP40 configuration (seed 12345, re-run with per-step logging) shows the
latched fraction at 1.000 at step 600, **0.000 at 678–680**, 0.570 at 700: an episode
`time_out` reset at 36 s = 1080 steps, of which the transition had consumed 400. New targets
were drawn, the searcher teleported to HOME, the latch state cleared, and the adapter's arrays
truncated to 371 rows. Everything STEP40 read at the END of the rollout described the truncated
second episode:

| STEP40 §B3 claim | what it actually was | corrected (3 seeds, clean) |
|---|---|---|
| 9–17 envs per seed never latch | envs that had not re-latched within the 370 steps after the reset | **0 / 128 ×3** |
| 9 / 347 false latches (11–15 mm) | second-episode latches while the reacher still sat at the first target | **0 / 384** |
| (j′) would-be aborts 4 / 347 | second-episode disagreements with a first-episode latched point | **0 / 384** |
| end EE error p90 12–56 mm, two envs at 80–95 mm ("v5-R hovering past its 12 s interval") | the reacher on the second target's PRIOR | **p90 4.6–5.1 mm** |
| reach success 117/117, 111/111, 119/119 | first-episode reaches counted against second-episode latches | **128/128 ×3** |

The harness now sets `episode_length_s = 60` (target once per episode at 61 s) and asserts that
the command is unchanged from enable to the end of the rollout. My error; the STEP40 handoff
stands as written with this note attached, and the memory notes are corrected.

## 1. The decomposition (seed 12345, clean, RANGE criterion — the STEP40 configuration)

There is nothing to decompose: **all 128 envs latched at their FIRST 10-claim window; 0 of the
128 pre-latch windows failed** the |ΔR| < 10 mm test. Time to latch (median 9.5, p90 39.3 steps)
is exactly the time to ten consecutive claims (first claim: median step 0, p90 30).

Margins on those 128 windows, for the record:

| quantity over the latch window | q50 / q90 / max |
|---|---|
| \|ΔR_hat\| (the tested quantity, bar 10 mm) | 2.85 / 6.77 / **9.50 mm** |
| camera radial motion \|ΔR_true\| (target fixed) | 2.80 / 6.84 / 9.25 mm |
| student range jitter (max−min of r_hat − r_true) | 0.74 / 1.18 / 2.63 mm |
| camera origin displacement over the window | 13 / 21 mm |
| \|dp_base\|, diameter of the 10 FK-lifted base-frame points | 2.02 / 6.01 / 10.70 mm |

So the amendment's MECHANISM is real in the sense it named — camera radial motion is the dominant
term of |ΔR| (2.8 mm vs 0.7 mm jitter) — but it produced no failures: the searcher starts at HOME
with the target near the axis and the first window arrives before the arm has moved far. The base
criterion would have latched at the same window in 127/128 envs (one env later). **Robustness,
measured over all 23,112 ten-claim windows in the rollout (camera and reacher moving):** the RANGE
test fails 921 (**3.98 %**), the BASE test fails 6 (**0.03 %**). That is the honest argument for the
base-frame criterion — a margin, not a fix — and it is left for the decision, not committed.

## 2. Amendment (l) — NOT committed

Pre-registered: "camera motion accounts for the window failures … If NOT, report what is, and
stop." What is: the failures were the episode reset. The post-success hold likewise had nothing to
solve (the "drift" was the second target's prior). Both remain available as design choices: the
base-frame stability test is 130× more robust on moving windows (above), and freezing the reacher
after the hold is a grasp-entry decision. Neither is supported by a failure any more; V3 is
unchanged since `a8e7286d2`.

## 3. Phase 1b — the corrected table (STEP40 configuration, RANGE criterion, no hold, episode fixed)

| seed | latched | time to latch med/p90 | false latches @10 / @20 mm | latch err med/p95 mm | reach success given latch | time to reach med/p90 | EE err at end med/p90 | inter-arm during reach q10/q50/min | contacts | (j′) would-be aborts | searcher post-latch in_view / tight | B2 max m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12345 | **128/128** | 9.5 / 39.3 | **0 / 0** | 1.09 / 1.65 | **128/128** | 285 / 341 | **2.4 / 4.8 mm** | 0.279 / 0.295 / 0.238 | 0 | **0** | 1.000 / 0.51 | 1.12e-6 |
| 12346 | **128/128** | 9.5 / 37.3 | 0 / 0 | 1.06 / 1.82 | **128/128** | 290 / 352 | 2.9 / 5.1 mm | 0.279 / 0.295 / 0.234 | 0 | 0 | 1.000 / 0.52 | 1.26e-6 |
| 12347 | **128/128** | 9.0 / 37.6 | 0 / 0 | 1.10 / 2.00 | **128/128** | 285 / 354 | 2.8 / 4.6 mm | 0.278 / 0.294 / 0.233 | 0 | 0 | 1.000 / 0.51 | 1.3e-6 |

Every STEP40 pre-registration is met on the corrected run: false latches 0 / 384 at both 10 and
20 mm; reach success given latch 1.0000 ×3 against the 0.960 bar; (j′) would-be aborts 0 / 384;
never-latched 0 / 384; transition realised clearance 0.272 m, 0 holds; no contacts; B2 cross-check
at 0.15–0.17 float32 ulps. Time to reach ≈ 9.5 s after the latch from REST at the 0.15 rad/s clamp.

Steps 2–3 (base-frame criterion + post-success hold, and the no-hold control) were not run: the
STOP clause fired on step 1's pre-registration.

## 4. Wall-clock and artefacts

Step-1 re-run (contaminated, 2.5 min) → diagnosis → fix → clean re-run (2.5 min) → correction
seeds ×2 (4.2 min) → decomposition; ~15 min. `v5s_phase1b.py` (episode length 60 s, no-reset
assert, `--latch-mode`, `--post-success-hold`, adapter arrays saved), `v5s_student_adapter.py`
(`latch_mode`, per-step lifted point / optical origin / window flag);
`p3_results/v5s_noise/{B3log_range_seed12345, B3fix_range_seed12346, B3fix_range_seed12347}`.
Uncommitted. Strategy doc unchanged.
