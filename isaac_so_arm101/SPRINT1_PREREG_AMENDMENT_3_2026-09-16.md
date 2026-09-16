# SPRINT1_PREREG amendment 3 — recorded AFTER the adversarial review of the Items 0/1/2 results and the confirmation run (2026-09-16); every item below is POST-HOC and is labelled as such. The frozen document's sha is unchanged (`24e69bc9…f9f3`); nothing here re-selects a winner.

1. **Counting unit (Item 0 §0.7).** "Episode = (row, seed, env)" counts the same scene up to seven times (once per driver row). The
   honest unit is the **distinct scene (seed, env)**. Re-tabulated: the 0.50–0.65 m column has **12–19 distinct scenes per cell**, the
   0.40–0.50 m column 57–65, near cells 60–136. **Under a ≥ 20-distinct-scene rule the whole 0.50–0.65 m column is REFUSED.** Item 0's
   decision rule is re-read accordingly (§HANDOFF_STEP99 §1).
2. **Truth comparison dtype.** The harness labels via `vf_prev.double()` (`ap1_osc.py:905`): **float64**. One dev-pool env
   ((22347, env 86), rl_seed2) sits exactly on float32 0.9 and flips A↔B under float32 comparison. `confirm_score.py` compared in
   float32 (inert on 42345–7 — 0 boundary envs, verified) and is fixed to float64; the contract JSON pins it.
3. **Veto (Item 1 §1.5).** p95 on the pooled B episodes is blind to a < 5 % catastrophic tail: the registered winner `d_hi∞` has
   **2 of 232 dev-pool false stops at 804 and 907 mm** (`vf_hat` 6.3–9.7 with `c_hat` ≥ 0.995 — the student confidently wrong, and the
   `vf_hat` bound was the only guard). A **max / n(> 30 mm) clause** is added to the veto **for future use**; it is NOT applied
   retroactively to re-select (the frozen tie-break chose `d_hi∞`; the alternative `d_hi1.2` is put to the operator, §HANDOFF_STEP99 §3).
4. **The (b)/(c) family mis-aim.** §1.1 wrote "border/FK refuse ≈ 0.000" from STEP96's median-by-episode statistic; per-episode MEANS on
   the acceptance-failure episodes are border 0.19–0.31, FK 0.17–0.35, c_hat < 0.90 0.21–0.35 — three roughly equal refusers.
   Families (b)/(c) relaxed one of the three. Their ≈ 0 result is explained, and the "flicker is c_hat" premise is withdrawn.
5. **Offline-exactness limit.** `vf_hat` is NaN exactly when `src ≠ 0` (border < 20 px or `c_hat` < 0.10), so a border relaxation
   cannot be sized offline (the band fails on those rows by construction). An FK relaxation can (§HANDOFF_STEP99 §2).
6. **Convention drift in §0.1.** The sizing bound read STEP96's `max_vf`, which spans the full budget (post-stop rows included, a held
   pose that still drifts). Under the document's own pre-stop rule, never-clear is 170–200 per row and the [0.70, 0.90) population is
   80–98 per row (E1), of which 61–76 at r ≤ 0.40 m.
7. **Item 2 wording.** The pooled p90 regret 0.224 carries a scene-cluster bootstrap 95 % band of [0.185, 0.271] (critic); "FALSIFIED"
   is over-stated — "not supported as a single scalar; top-3 band" is the defensible reading. The refuters' "argmax is non-causal"
   objection is wrong for the argmax (a running argmax equals the window argmax) and right for top-3 (choosing among three needs
   true vf, so 0.159 is a ranking-quality figure, not an achievable regret).
