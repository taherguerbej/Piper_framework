# STEP112 — `first_stop_v1` comparators on the vel15 line: circle 145 / random 121 (vs 161 / 148 on 0.15). The Phase-D rule scores LOWER on the faithful plant; the driver gap widens to +6.3 pp

**2026-09-17 00:53–01:01. `p3_results/first_stop_v1_vel15_2026-09-17/` (six cells, validation pool 22345–7, the frozen Phase-D validation
rows' args with `--stop-vf-hat-max 1.036` + `--task …-vel15`; sweep no-op gate PASS; harness `a64e8b50…`). Pre-registered in
`FIRST_STOP_V1_VEL15_PREREG_2026-09-17.md` (`044d12e2f`, sha `33cf3da8…`). Runner/scorer in `oscbf-piper-fork/artifacts/first_stop_v1_vel15_2026-09-17/`.**

| row | plant | rule | A (correct stop @300) | B | C | ever-clear | paired vel15 − 0.15 (same scenes) |
|---|---|---|---:|---:|---:|---:|---|
| circle | 0.15 (frozen validation) | v1 | 161 | 32 | 191 | 224 | |
| **circle** | **vel15** | **v1** | **145** | 28 | 211 | 216 | Δ −16, Tango95 [−0.094, +0.010] |
| random | 0.15 (frozen) | v1 | 148 | 30 | 206 | 200 | |
| **random** | **vel15** | **v1** | **121** | 26 | 237 | 174 | **Δ −27, Tango95 [−0.116, −0.026]** |

- **The vel15 line's four registered comparator rows (validation pool, 384 scenes):** `first_stop_v1` circle **145** / random **121**;
  `acceptance_v2` circle 168 / random 140 (STEP107). **circle − random on vel15 under v1: +6.25 pp [+0.024, +0.103]** (0.15: +3.4 pp).
- **Pre-recorded readings:** neither fires cleanly — circle-on-vel15 under v1 is 16 below 161 (outside the ±0.99 pp band; the paired
  interval just reaches 0). The reading that stands: **the 0.15 negative result's comparator was not plant-limited upward. On the faithful
  plant the Phase-D rule scores lower, and the bar a vel15-trained policy must clear under v1 is 145, not 161.** Any replication is read
  against 145 / 121, never the old pair.
- **Where the 23 circle stops go (v2 168 → v1 145 on vel15; on 0.15 the same gate cost 11, 172 → 161):** the per-frame refusal rate of the
  1.036 upper bound is the same on both plants (13.8 % of claim ∧ vf_hat ≥ 0.90 frames on vel15, 13.5 % on 0.15) — the episode cost is larger
  on vel15 because the faithful plant's closer, steeper approaches put more 10-runs across the 1.036 boundary. Descriptive; the rule axis is
  the STEP96–99 result (acceptance_v2 adopted for the reason it was).

## Consequence for the vel15-RL pre-registration (decision for the operator)
`ap_rl_episode.py` pins 1.036. On vel15 that gate refuses 14 % of the circle's correct stops that the adopted contract accepts. Two designs:
- **(v1, replication-pure):** train under 1.036 as Phase D did; comparators 145 / 121; the deployment reading afterwards = the policy as
  `--driver policy` under `acceptance_v2` against 168 / 140 (the stop is applied by the harness, so a trained driver can be read under either
  rule). Cost: the policy optimises against a gate the line has superseded. Zero build.
- **(v2, deployment-faithful):** move the RL rule to 1.2 (`STOP_VF_HI`), re-run the Phase-C confirm chain (episode rule == scorer on 384/384,
  `run_phasec_confirm.sh` + `test_ap_rl_action.py`), comparators 168 / 140. Cost ≈ half a day; the replication is then of the question, not of
  the experiment.
Recommendation: (v1) for the seed-0 run — it answers the replication question the write-up owes and costs nothing — with the `acceptance_v2`
read pre-registered as the secondary; (v2) only if seed 0 lands above 145 and the deployment read disagrees with the v1 read.
