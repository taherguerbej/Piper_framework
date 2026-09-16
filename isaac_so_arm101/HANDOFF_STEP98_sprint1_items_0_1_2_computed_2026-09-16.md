# STEP98 — Sprint 1 Items 0, 1, 2 computed under `SPRINT1_PREREG_2026-09-16.md` (sha `24e69bc9…f9f3`): localisation is RANGE-limited, not visibility-limited; the 1.036 upper gate is the one fixable acceptance lever (+2.6…+3.9 pp on every row, winner `d_hi∞`); a single deployable scalar cannot pick the BEST view (c_hat p90 regret 0.224, top-3 0.159)

**2026-09-16, CPU only, read-only on stored cells. Nothing committed after `10dbd0e5e`. No GPU cell run. Two dated amendments
recorded before the numbers they touch (`SPRINT1_PREREG_AMENDMENT_{1,2}_2026-09-16.md`); the frozen document is unchanged.**
Scripts + outputs: `oscbf-piper-fork/artifacts/sprint1_2026-09-16/` (`prechecks`, `alignment_exact`, `item0_surface`,
`item2_best_signal`, `item1_sweep`, `item1_residual12`, each `.py` + `.txt` + `.json`).

## 0. Pre-checks (all before any governed number)
- Committed document == disk; every path it names exists; contract sha `7bb926…caa2d` as cited.
- **Latch reconstruction: 0 violations on all seven rows** (268–290 latched envs each); reconstructed `e_lat` at the latch p50 3.6–4.1 mm, p95 11–12 mm.
- **Alignment:** the pre-registered correlation check was inconclusive by construction (three correlations equal to 1e-4 — held views
  make `vf` autocorrelated at ~1); per the document, stopped and reported → **amendment 1**: exact identity test
  (`adapter.latched == ap2.latched`; `adapter.r_true == per_env.range_m` at lag 0 to 0.0000 mm and ≠ at lag ±1 by 3.0–3.6 mm on
  61k–71k moving rows; `per_env.vf == ap2.vf` bitwise) → **adapter row k ↔ `ap2.vf` row k is exact on all seven rows.** Loop order
  confirms it (`env.step` 1013 → `LOG["vf"].append` 1035); the contract's `s_k = vf[k−1]` is the decision-index convention.
- Coverage: every one of the 28 Item 0 cells has ≥ 662 decisions / ≥ 53 episodes — **no cell refused by the min-count rule.**

## 1. Item 0 — the surface (pooled, PRIMARY `e_lat` p95 mm; `item0_surface.txt` has per-row, secondary, claim/src diagnostics)

| true vf \ range | 0.20–0.30 | 0.30–0.40 | 0.40–0.50 | 0.50–0.65 |
|---|---:|---:|---:|---:|
| 0.50–0.60 | 606 | 198 | 659 | 661 |
| 0.60–0.70 | **15.3** | 34.0 | 632 | 708 |
| 0.70–0.80 | **12.4** | **18.2** | 628 | 701 |
| 0.80–0.85 | **11.2** | **14.0** | 675 | 549 |
| 0.85–0.90 | **11.1** | **14.6** | 629 | 381 |
| 0.90–0.95 | 13.4 | 18.4 | 337 | 515 |
| ≥ 0.95 | 11.4 | 11.7 | 23.6 | 475 |

**The surface is range-dominated, not visibility-dominated.** Within **0.40 m**, p95 ≤ 20 mm holds down to **true vf 0.60**
(0.20–0.30 m) and **0.70** (0.30–0.40 m). Beyond 0.40 m, p95 is 300–700 mm at **every** visibility including ≥ 0.95 (the single
exception, ≥ 0.95 @ 0.40–0.50, is 23.6 mm — marginal). Those far cells have P(≤ 20 mm) 0.75–0.94: the distribution is **bimodal**, a
6–25 % catastrophic tail (hundreds of mm), which is exactly why 0.5 said tail not mean. 0.10(b), exploratory: **every** vf bin is
range-dominated (slope 177–362 mm/m, CI excludes 0); the inflection rule returns **None** — there is no visibility at which
occlusion takes over from range.

**0.11 — both branches fire, split by range, and the document did not anticipate that.** (i) A region **exists**: seven cells below
0.90 pass at r < 0.40 m → an evidence base for `usable_view_v2` **within 0.40 m**. (ii) The **premise falsifier also fires** at
r ≥ 0.40 m: the ≥ 0.95 cells fail, so there the question is mis-posed — localisation is range-limited before it is visibility-
limited. Honest statement: *a lower visibility bar is supported inside 0.40 m and meaningless outside it; any `usable_view_v2` must
be a (visibility, range) rule, not a visibility threshold.*

**0.9 — the deployable counterpart is broken.** Binned on `vf_hat`, the close-range bins ≥ 0.85 have p95 **256–532 mm** (P(≤20) 0.35
at ≥ 0.95 @ 0.20–0.30 m) — the relationship is *inverted* at high `vf_hat`, because `vf_hat > 1` marks bad footprints. Beyond
0.30 m no `vf_hat` bin passes. **`vf_hat` alone is not a usable proxy for localisation quality**; the padding table is mostly None.

**0.10(a) — the upper gate's rejects are a 50/50 mix.** n = 51,044 decisions / 1,457 episodes; 48.7 % true-clear; overall `e_lat`
p95 **492 mm**, P(≤20) 0.51 — but the true-clear subset has p95 **10.5 mm**. The gate discards good and bad together, and cannot tell
them apart on `vf_hat`. What does separate them is Item 1's result: `claim ∧ 10-hold`.

**0.1 sizing bound (max true vf of never-clear episodes, per row):** in [0.70, 0.90): 68–87 = **17.7–22.7 pp**; in [0.80, 0.90):
34–44 = 8.9–11.5 pp. Not yet restricted to r < 0.40 m (not pre-registered; the obvious next descriptive read).

## 2. Item 1 — the 38-candidate sweep (dev pool; `item1_sweep.txt`)
- **Replay check:** predicted stop decision == actual on **2676/2688** episodes; **all seven frozen A counts reproduced exactly.** The 12
  residuals are one mechanism (**amendment 2**): three scenes hot from row 0 stop at decision 9 in the harness (its counter saw the
  reset-frame observation, not stored) and at 10 in the replay. Identical for every candidate; the superset assertion is read
  relative to v1's replay; **0 real violations on any candidate.**
- **Seven winners** (ΔA ≥ 0 all rows ∧ circle Tango lb > 0 ∧ veto): `d_hi∞`, `d_hi1.2`, `d_hi1.1`, `e_T0.85_hi∞`, `e_T0.80_hi∞`,
  `e_T0.85_hi1.2`, `e_T0.80_hi1.2` — **every winner is a (d)**. **CANDIDATE by the frozen rule (largest circle lb): `d_hi∞`** —
  drop the 1.036 upper bound, everything else v1:

| | circle | random | rl s0 | rl s1 | rl s2 | hat W3 | hat W30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ΔA (episodes / 384) | **+12** | +10 | +12 | +15 | +12 | +14 | +13 |

  circle Δ **+3.12 pp, Tango [+1.46, +5.48]**; pooled B 232 vs 207 (+25 over 2,688 episodes = +0.9 pp); **false-stop `e_lat` p50 2.7 /
  p95 7.6 mm** (veto 30 mm, passes with room — the new false stops are well-localised boundary views, as STEP82 said); C 1279 vs 1392.
  `d_hi1.2` is within noise ([+1.25, +5.16], B 230, p95 7.0) — a more conservative deployment choice, **flagged, not applied**.
- **What did NOT work, and what it means:** (a) m-of-10 is **harmful** — m ≤ 8 loses on every row, B up to 526; the 10-consecutive
  structure is protective. (c) lowering the confidence threshold to 0.85/0.80/0.70 is **≈ 0** (+2/−1/−2/0/+5/0/0 at 0.80); (b)
  window-mean confidence is ≈ 0. **The claim flicker is deep, not marginal**: on the refused true-clear frames `c_hat` falls far
  below 0.70, not just below 0.90. **No superset rule reaches it → §1.8's retrain branch applies to the remainder.** `d_hi∞` captures
  roughly a third to a half of STEP96's +6.5…+9.9 pp acceptance headroom.
- Consistency with Item 0 (reported, not enforced): the winner admits `vf_hat > 1.036` only under `claim ∧ 10-hold`; 0.10(a) shows the
  unconditioned rejects are 50/50, the winner's false stops are p95 7.6 mm → the conjunct is the discriminator. Consistent.

## 3. Item 2 — the BEST signal (`item2_best_signal.txt`)
| signal | pooled p90 regret | every-row clause |
|---|---:|---|
| `vf_hat` | 0.595 | fails all rows |
| `mean10(vf_hat)` | 0.557 | fails all rows |
| `c_hat · vf_hat` | 0.441 | fails all rows |
| `mean10(c_hat)` | 0.233 | fails rl_seed0, hat_W30 |
| **`c_hat`** | **0.224** | fails rl_seed2 only (0.257 vs 0.229) |

**Frozen: `c_hat`** (pooled winner; every-row clause satisfied by no S). **p90 0.224 > 0.20 → BEST-as-argmax-of-one-scalar is
FALSIFIED**, exactly as pre-registered. The prescribed remedy — a multi-candidate store — gets **best-of-top-3 p90 regret 0.159**
(the 0.10–0.20 "supported with top-3" band). Median regret is small (0.02–0.03), P(regret ≤ 0.10) 0.75–0.79: the argmax is usually
right, the tail is the problem. **`vf_hat` must not rank candidates** (p90 0.595; consistent with Item 0's inverted high-`vf_hat` bins).
D2 design input: store top-3 `(q, c_hat, k)` and re-verify on return.

## 4. Hand-back
1. **Item 1 confirmation (≈ 3 min GPU, yours):** `artifacts/sprint1_2026-09-16/run_confirm_42345.sh` — 3 circle cells on 42345–7
   from the pinned tree (args token-identical to the validation circle), disjointness vs benchmark and vs the old validation pool,
   then `confirm_score.py`: v1 vs `d_hi∞`, paired Tango, **lower bound > 0 = adopt as `acceptance_v2`; ≤ 0 = not adopted.**
   ```
   setsid nohup bash /mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/run_confirm_42345.sh > /mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/run_confirm_42345.log 2>&1 &
   ```
2. The three true-vf memory cells, still owed (`run_truevf.sh`, ≈ 3 min).
3. **Decisions for you:** `d_hi∞` (rule) vs `d_hi1.2` (within noise, keeps *a* bound); whether `usable_view_v2` is pursued as a
   (visibility, range) rule — Item 0 says a visibility threshold alone is the wrong object.
4. Not computed (not pre-registered, flagged as next descriptive reads): the sizing bound restricted to r < 0.40 m; whether `c_hat`
   separates the good from the bad upper-gate rejects.

## 5. Retractions / corrections in this task
The pre-registered alignment check (mine) could not discriminate and was replaced by an exact test (amendment 1). My STEP96-era
`accept` validation compared row k with decision k; the harness reads row k−1 — the 5 % residual was that, now 0.45 % and fully
explained (reset frame). Item 0's decision rule did not foresee both branches firing in different range bands; recorded as written.
