# STEP110 — vel15 A/A floor: 0 flips in 768 scene-pairs; band ±0.50 pp pooled (±0.99 pp per driver); single-cell floor 0 / 128

**2026-09-16 23:19–23:27. `p3_results/vel15_aa_2026-09-16/` — exact repeats of the six registered vel15 comparator cells (circle + random ×
22345/6/7, args identical to `run_vel15_comparators.sh`, harness `a64e8b50…`, sweep no-op gate PASS). Pre-registered in
`VEL15_AA_PREREG_2026-09-16.md` (`bc5fa50c7`, sha `62480e9b…`) with the readout fixed before the cells. Runner/scorer in
`oscbf-piper-fork/artifacts/vel15_aa_2026-09-16/`.**

| driver | original A | repeat A | ΔA | Tango95 | band | discordant scenes | stop-timing shifts | per-cell ΔA |
|---|---:|---:|---:|---|---|---:|---:|---|
| circle | 168 | 168 | 0 | [−0.0099, +0.0099] | ±0.99 pp | 0 / 384 | 6 | [0, 0, 0] |
| random | 140 | 140 | 0 | [−0.0099, +0.0099] | ±0.99 pp | 0 / 384 | 2 | [0, 0, 0] |
| **pooled** | 308 | 308 | 0 | [−0.0050, +0.0050] | **±0.50 pp** | 0 / 768 | 8 | max \|ΔA\| per 128 = **0** |

- **The perception path did churn** (it is not a silent bit-repeat): `c_hat` differs on ~45 k frames per cell, `vf_hat` on ~10 % of finite
  frames (isolated frames up to 9.7 apart), trajectories differ on 0–4 envs per cell (max 0.066 rad), true vf up to 0.019 — and **stop
  timing shifted on 8 envs by 1–7 decisions without a single correct-stop flip in 768 scene-pairs.** On the vel15 plant the stop decision is
  not marginal at the gate the way it was on 0.15 (rule 7's ±1 / 128 came from hold-margin flips the faithful plant does not produce).
- **Numbers a criterion cites from here (vel15 line):** A/A band **±0.50 pp** pooled (the Tango floor at zero discordants on 768), **±0.99 pp**
  per driver on 384; single-cell floor **0** per 128. A per-driver Δ on 384 scenes needs |Δ| ≥ 4 for its interval to clear this band — the
  vel15-RL pre-registration and every later vel15 comparison use these. No drift (both intervals contain 0); the originals stay pinned.
- The frozen originals were read only; nothing re-scored. Standing rule 7 gets a vel15 annotation (project state).

Next (agreed order): the FK-mask sweep → decision → re-pin if adopted; `first_stop_v1` comparators on vel15 (= the replication and the RL
training comparators); the vel15-RL pre-registration.
