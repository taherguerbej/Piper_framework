# D2-2 amendment 1 — the right arm's search-phase hold under v5-R's action term (2026-09-16, before the build)

v5-R's action term (`J5ClippedNormalisedJointPositionActionCfg`, `clipped_joint_limit=0.7` on `right_joint5`) is part of its trained action
space and must stay. REST has `right_joint5 = 0.7642`, so with that term installed the right arm's hold during the search is **REST with joint 5
at 0.70 (0.064 rad below REST)** — a slightly different right-wrist pose than every D2 cell. Gate 6.1's right-arm clause becomes: **joints 1–4
and 6 within 0.01 rad of the D2-1c cell after settle; joint 5 = 0.70 by construction, stated.** The D2 − OFF axis is unaffected (both arms share
the hold); comparisons of D2-2's search to the frozen D2 cells are descriptive only. The adapter's own latch (10 consecutive claims + window
stability, no band) must NOT feed v5-R on its own: the estimator is masked until the D2 acceptance (search stop or verify fire) writes the
latch fields — §1's "the latch = the D2 acceptance", made explicit. Everything else unchanged (sha `6d21a8eb…`).
