# D2_PREREG amendment 3 — the return is a ramp, not a step (2026-09-16, recorded before the D2-1b rerun; D2-1a is kept and scored as run)

**What D2-1a's cells showed (`best_seed22345`, 400-decision return):** reached 33/60. Of the 27 not reached, **21 fail on joint 4** and the
residual GROWS during the return (env 29: 1.78 → 2.18 rad; env 44: 1.59 → 2.18), saturating at q ≈ 2.6 rad — a physical stop far beyond the
envelope's 1.57. A step command to a distant `q_best` asks the implicit PD for a large jump; on the wrist-pitch joint at stretched poses the
effort limit binds, the joint sags to its stop and cannot recover. The search never triggers this because the OSC issues incremental targets.
**Amendment:** `--d2-ramp-rad 0.005` — the return command starts at the pose of the last drive decision and moves toward `q_best` by at most
0.005 rad per joint per decision (the measured bridge rate); 400 decisions still cover the maximum travel (1.78 rad). Everything else
unchanged (sha `2e86529d…f3f8`, amendments 1–2). The amended rerun is **D2-1b**.
