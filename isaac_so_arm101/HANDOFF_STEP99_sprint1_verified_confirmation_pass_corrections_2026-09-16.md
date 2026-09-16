# STEP99 — Confirmation PASS on the fresh pool (+5.7 pp, lb +3.6); every STEP98 number survives an 11-agent adversarial re-derivation; three STEP98 CONCLUSIONS are corrected: the "deep flicker → retrain" inference FALLS, the "range law" is an under-sampled few-scene tail, Item 2's "falsified" is over-stated. acceptance_v2 drafted as PROPOSED, two operator decisions pending

**2026-09-16 ~15:40. HEAD `10dbd0e5e` + uncommitted work. GPU: the three confirmation cells ran 14:58–15:02 (a cell listed by the
frozen pre-registration §1.7). CPU: an ultracode workflow (`wf_ad3d19ce-481`, 12 agents, 20 min) re-derived every claim from raw
cells with independent code; my own follow-ups are in `artifacts/sprint1_2026-09-16/{followup_reviewers,critic_checks}.{py,txt}`.**

## 1. The registered confirmation (pre-registered §1.7; `p3_results/sprint1_confirm_42345/`, `confirm_score.txt`)

| pool | v1 | `d_hi∞` | Δ | Tango 95 % | discordant | B v1 → v2 | false-stop `e_lat` p95 / max |
|---|---:|---:|---:|---|---:|---|---|
| dev 22345–7 | 161 | 173 | +3.12 pp | [+1.46, +5.48] | 14 | 32 → — | 7.6 / **907** mm (pooled 7 rows) |
| **fresh 42345–7** | **162** | **184** | **+5.73 pp** | **[+3.61, +8.60]** | 24 (23 won / 1 lost) | 26 → 25 | 8.4 / 9 mm |

Disjointness PASS vs the benchmark and vs the dev pool. v1's replay reproduces its actual count (2 reset-edge mismatches, labels
equal, verified by two agents). No winner's-curse shrinkage. **Confirmation criterion (lower bound > 0): PASS.**

## 2. What the adversarial review found (`wf_ad3d19ce-481/journal.jsonl`; 7 refuters, 2 code reviewers, 2 analysts, 1 critic)

**Every numerical claim reproduced** to tolerance by two independent replicates each (Item 0 surface to 0.1 mm; Item 1 dA to the
episode, Tango to 4 dp; Item 2 to 3 dp); the scorer's sign convention is right (`paired(a,b)` = a − b); the runner's args are
token-identical to the validation circle (43/43 keys). The corrections are to INTERPRETATION and to what I failed to report:

**(a) "The claim flicker is deep, only a retrain reaches it" — FALLS.** C3 measured it directly: on refused true-clear frames
(34,061 pooled), **57 % have `c_hat ≥ 0.90`** and are refused by the geometric gates (`!fk_clear` 42 %, `border < 20 px` 27 %); of the
43 % with `c_hat < 0.90` the median is 0.80 and 77 % lie in [0.70, 0.90); only **7.5 %** are low-confidence with the gates passing.
STEP96's "border/FK ≈ 0.000" was a median-by-episode over the acceptance-failure episodes; the per-episode MEANS are border
0.19–0.31, FK 0.17–0.35, `c_hat` 0.21–0.35 — **three roughly equal refusers** (reconciled in `followup_reviewers.txt` §1). Families
(b)/(c) relaxed one of the three, which is why they scored ≈ 0. **And the FK mask over-refuses well-localised frames:** true-clear,
`c_hat ≥ 0.90`, band OK, refused only by FK — **7,167 decisions / 160 episodes, `e_lat` p50 2.9 / p95 7.3 mm, P(≤ 20) 0.998**,
indistinguishable from accepted frames (6.3 mm). The remainder under the winner (129 held-clear timeouts, 3–6 pp) decomposes
offline as: perfect `c_hat` → 47, perfect FK → 22, both → 66; the other 63 need the `vf_hat` band itself (NaN when border fails —
not sizeable offline, amendment 3 §5). **The retrain branch is withdrawn; the next lever is the FK sightline mask (`fk_mask_r`).**
An FK-drop candidate sized offline by the critic: +20 A / +18 B pooled, false-stop p95 11.3, max 1017, 6 > 30 mm — **not adopted**;
the mask catches real self-occlusions too; a tuned radius, not a drop.

**(b) "Localisation is range-limited" — WEAKENED to "under-sampled and tail-dominated beyond 0.40 m".** The far-range failures are
1,254 true-clear rows > 300 mm from **19 scenes** (top-5 = 75 %), gross wrong-target lifts that are claim-refused anyway. My
"episode" count treated one scene as up to seven (once per row): the 0.50–0.65 m column has **12–14 distinct scenes per cell** and
is REFUSED under a distinct-scene minimum (amendment 3 §1). Removing 3 tail scenes takes (≥ 0.95, 0.40–0.50) from 23.6 → 11.6 mm
(the premise falsifier becomes marginal) but leaves (≥ 0.95, 0.50–0.65) at 271 mm on 3,316 rows — not a range LAW, a thin,
tail-dominated column. The seven near-range sub-0.90 cells (60–136 distinct scenes) **stand**. Far-cell p95 is a failure-RATE
statistic (median ≤ 11 mm, 6–43 % tail); P(≤ 20) should be the registered statistic there. `vf_hat` is still not a localisation
proxy (E2: `claim` separates the upper-gate rejects — claim=True keeps 34 %, 97 % true-clear, p95 6.8 mm; range adds nothing).

**(c) Item 2 "FALSIFIED" — over-stated.** Scene-cluster bootstrap on the 0.224 p90: [0.185, 0.271]; "not supported as a single
scalar, top-3 band" is the defensible wording. The refuters' "argmax is non-causal" is wrong for the argmax and right for top-3
(picking among three needs true vf → 0.159 is ranking quality, not achievable regret). C4's extension: on episodes with any claim,
"keep the last claim" beats `c_hat`-argmax (p90 0.175 vs 0.224) — recency matters; a D2 store should prefer recent high-`c_hat` views.

**(d) Under-reported costs of the winner.** Superset in TIME is not superset in OUTCOME: **11 correct v1 stops become false stops**
(fires earlier at a worse view; 4 scenes, one recurring in 7/7 rows). **2 of 232 dev-pool false stops are catastrophic** (804,
907 mm at `vf_hat` 6.3–9.7 with `c_hat` ≥ 0.995 — the student confidently wrong; the bound was the only guard); the p95 veto is blind
to that tail (amendment 3 §3). `vf_hat` > 1.2 at only 7 of 1,409 winner stops; > 2.0 at 2 (the two catastrophes).

**(e) Presentation / convention bugs, fixed:** Item 0 PRIMARY counts now count rows entering the p95 (`item0_surface.txt` rev 2;
min cell 655/53 by (row,seed,env), still passing the registered rule); `confirm_score.py` compares truth in float64 (harness
convention; inert on the fresh pool, flips one dev-pool env); `mean10(vf_hat)` NaN→0 fill stated (ordering unchanged under any
convention); §0.1 sizing used STEP96's full-budget `max_vf` (pre-stop: never-clear 170–200/row, [0.70, 0.90) 80–98, of which 61–76
at r ≤ 0.40 m, E1).

## 3. Two decisions for you (acceptance_v2 is drafted as PROPOSED: `AP_EPISODE_CONTRACT_acceptance_v2.PROPOSED.json`)

1. **`stop_vf_hat_max`: ∞ (the registered tie-break's pick) or 1.2 (post-hoc).** On the fresh pool: ∞ → 184 [+3.61, +8.60]; **1.2 →
   182 [+3.18, +7.99]**; 1.1 → 178. Two episodes apart, inside noise, identical B (25) and false-stop tails (p95 8.4, max 9). On the
   dev pool 1.2 has max false-stop `e_lat` 13 mm against ∞'s 907. **I recommend 1.2** — same gain, keeps a guard against physically
   impossible `vf_hat`. Recorded as a deviation from the frozen rule if you take it.
2. **Live-harness reproduction before adoption** (critic §4(iii); the OBSV1 self-check is skipped when the stop constants differ):
   `artifacts/sprint1_2026-09-16/run_live_v2_42345.sh` — 6 circle cells on 42345–7 (`--stop-vf-hat-max 1.2` and `1e9`), ≈ 6 min,
   then `live_v2_compare.py`: the harness's stops must equal the offline replay except the hot-from-row-0 scenes (9 vs 10) with 0
   label flips. **Not launched** (not a pre-registered cell).
   ```
   setsid nohup bash /mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/run_live_v2_42345.sh > /mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/run_live_v2_42345.log 2>&1 &
   ```
Adoption = rename the PROPOSED file, status adopted, commit alone with sha.

## 4. Next levers, in the order the evidence ranks them
1. **FK sightline mask** (`fk_mask_r = 0.04`, `v5s_student_adapter.py:560`): 7,167 well-localised true-clear decisions refused; a
   radius sweep needs LIVE cells (the mask feeds the claim, which feeds the latch). Pre-register before running.
2. Border margin 20 → 10 px — live only (offline-unsizeable), scored against STEP39's precision bar.
3. D2 BEST store: top-3 by `c_hat`, recency-weighted, re-verify on return; never rank by `vf_hat`.
4. Item 0 re-tabulated on distinct scenes with P(≤ 20) as the registered far-cell statistic; inspect the 19 tail scenes
   (top: 22345/127, 22345/92, 22347/36) for what the student locks onto.
5. The three true-vf memory cells, still owed (`run_truevf.sh`).

## 5. Retractions in this step (mine)
"Deep flicker / retrain" (STEP98 §2) — withdrawn, contradicted by direct measurement. "Localisation is range-limited" (STEP98 §1)
— reduced to an under-sampled, tail-dominated far column. "Item 2 falsified" — reduced to "not supported as a single scalar".
STEP96 §3's "border/FK ≈ 0.000" — a median artefact; withdrawn as a statement about the mechanism. The counting unit in the
Item 0 min-count rule (my pre-registration) double-counted scenes.

## 6. Files (uncommitted): this file; `SPRINT1_PREREG_AMENDMENT_3_2026-09-16.md`; `AP_EPISODE_CONTRACT_acceptance_v2.PROPOSED.json`;
`artifacts/sprint1_2026-09-16/{run_live_v2_42345.sh, live_v2_compare.py, followup_reviewers.*, critic_checks.*, confirm_score.py (float64), item0_surface.* (rev 2)}`;
`p3_results/sprint1_confirm_42345/` (3 cells + `confirm_score.txt`); the workflow journal at
`~/.claude/projects/-mnt-data-oscbf-piper-fork/…/subagents/workflows/wf_ad3d19ce-481/`; agent scratch under `/mnt/data/tmp/sprint1_verify/`.
