# SPRINT1_PREREG amendment 1 — the §Data alignment check replaced by an exact identity test (2026-09-16, before any Item 0/1/2 number)

The pre-registered check (`corr(vf_hat[k], vf[k])` must exceed the lag ±1 correlations) was run on all seven rows and is
**inconclusive by construction**: the three correlations agree to 1e-4 (e.g. circle 0.2607 / 0.2608 / 0.2605) because the
robot holds one view for 85–180 decisions, so `vf` is autocorrelated at ~1 and a one-step shift is invisible. Six rows
"failed" on noise. Per the document, computation stopped and this is the report.

**Replacement (exact, `artifacts/sprint1_2026-09-16/alignment_exact.py`):** (i) `adapter.latched == ap2.latched`
row-for-row (the harness's own assertion, `ap1_osc.py:1283`); (ii) `adapter.r_true[k] == per_env.range_m[k]` at lag 0
(max |Δ| 0.0000 mm) and ≠ at lag ±1 on moving rows (max |Δ| 3.0–3.6 mm, 61k–71k moving rows per row); (iii)
`per_env.vf == ap2.vf` bitwise. **All seven rows PASS.** Loop order confirms the mechanism: `env.step` (line 1013) then
`LOG["vf"].append` (1035) — `vf` row k and the adapter's row k are the same post-step state; the contract's
`s_k = vf[k−1]` is the decision-index convention (decision k reads the observation returned by step k−1), not a log offset.

Nothing else in the document changes. The sha of the frozen document is unchanged (`24e69bc9…f9f3`).
