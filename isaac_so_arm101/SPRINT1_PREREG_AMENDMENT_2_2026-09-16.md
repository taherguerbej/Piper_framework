# SPRINT1_PREREG amendment 2 — the Item 1 superset assertion is read relative to v1's own replay (2026-09-16, recorded before the winner was declared)

The offline replay reproduces v1's actual stop decision on 2676/2688 episodes and all seven frozen A counts exactly. The 12
residuals are one mechanism (`artifacts/sprint1_2026-09-16/item1_residual12.txt`): three scenes ((22345, env 50),
(22346, env 84), (22346, env 120)) whose `accept` predicate is hot from adapter row 0; the harness stopped them at decision
**9**, the replay at **10**. The harness's `vfh_run` counted the **reset-frame observation** (the adapter's "reset call is 0",
`v5s_student_adapter.py:700`), which is not in the stored arrays. The replay cannot see it; every candidate inherits the
same 12. Bucket labels are unaffected (A counts match).

**Rule as applied:** real superset violations = candidate's count − v1's replay count (12). The §1.6 win condition uses the
real count. Absolute counts are still reported for every candidate. The candidate family, the criterion, the veto and the
pools are unchanged. Frozen-document sha unchanged (`24e69bc9…f9f3`).
