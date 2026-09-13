# STEP76 — Phase B frozen under E0; Phase C built and verified: the AP RL environment, the training and evaluation paths, F3 measured (I = 2000)

**2026-09-13, `dev/hw-mainset`, on `3781c0232` + uncommitted Phase A/B/C files.** Operator: "freeze Phase B with E0 and move on to
Phase C; no more coupled-arm work for now." **Nothing committed. No grid policy trained.** GPU used for: the no-op gate, two RL-env
smokes, one harness reference cell, F3 (100 iterations), three validation circle cells, one evaluation-path cell — 13 launches, one
process at a time.

---

## 0. What Phase C now has (the §9 build list of PHASE_B, item by item)

| §9 item | status | file | verification |
|---|---|---|---|
| 1 the task, PPO cfg, `--driver policy` | **built** — no gym registration; the task is an rsl_rl `VecEnv` (`APRecoverVecEnv`) driven by `OnPolicyRunner` directly, PPO = `DualPiperV5SStandardPPORunnerCfg` verbatim except `experiment_name`/`max_iterations`; `ap1_osc.py --driver policy --policy-ckpt` evaluates through the SAME harness as every comparator | `scripts/rsl_rl/ap_rl_env.py`, `train_ap.py`, `ap1_osc.py` (+~30 lines) | F3 ran 100 iterations, exit 0; evaluation cell exit 0; **path check: actor applied offline to the cell's logged observations == the executed directions on 27,699/27,699 driving rows (max 6.3e-6)** |
| 2 online observation, frame stack, contract test | **built** — `rl_ap_obs_spec_v1._row` is called per decision by both the env and the harness; stack of 4 filled with o_0 at reset; critic gets +6 privileged dims | `ap_rl_env.py` | `test_obs_v1_equivalence.py` PASS on the policy cell (live-loop, stop_run mismatches 0); per-field RL-env vs harness on 27,962 common first-episode rows: binary/derived fields 98.4–99.9 % exact, perception fields at renderer-churn level (§2) |
| 3 termination A/B/C, async resets, s_0 / s_300 tests | **built** — `ap_rl_episode.py` (numpy rule) + `test_ap_rl_episode.py` | | **online rule == frozen offline scorer on 384/384 envs** (first-stop decision AND bucket, 3 cells) + synthetic edges (stop at k = 300 eligible, 9 hot at the end = timeout, > 1.036 never fires, no claim never fires) |
| 4 three-namespace seeding + disjointness test | **built** — `test_ap_scene_disjoint.py` (fingerprint on vf / range / clearance / left_q) | | PASS: benchmark 384 unique, validation 384 unique, F3 training starts 1,485 unique, all pairwise intersections 0 |
| 5 E1 items | **void** (E0 frozen) | | |
| 6 F3, then I | **F3 measured**: 5.30 s/iter at N = 128, 0.94 GB VRAM → **I = 2000** by the §4 rule (2.94 h per policy-seed); grid 18 × 2.94 h = **53 h** | `logs/rsl_rl/ap_v1/f3_wd1_wt0_seed0/summary.json` | recorded as a PHASE_B §8 amendment; the grid is NOT launched (budget confirmation is the operator's, §5.3) |

Also delivered: the executor class extracted to `ap_osc.py` (no-op gate PASS after the move), the `RL_AP_OBS_SPEC_V1` reference
table on k1_mixed by regime (`p3_results/phaseC/obs_table_v1_k1_mixed.{md,json}`, 414,720 rows, the §6.1 shift reference), three
validation circle cells at 22345-7 (52/57/52 correct stops of 128; the first validation comparator), `run_phasec_chain.sh`.

## 1. The environment (`ap_rl_env.py`) — what it shares with the harness and what is new

Shared, by calling the same functions: env cfg edits (`v5s_regime.install` R-deploy + REST/COMP anchor, `sa.install` adapter,
`sa.add_render_scene` K = 1 ray-band leaves + pool starts), `RenderEnv`, `LeftChain`, V_MAX (same 2000-config median), the OSC
box, `OSC.step` (now `ap_osc.OSC` with `frozen_params()` = run_stage0b_mixed's flags), the direct-reset acceptance rules and the
0.15/0.15/0.70 strata by env index, the (p) stop constants, `_row`.

New: **asynchronous per-env resets** at A/B/C — the harness resets all 128 once; the env re-draws only the terminated envs, with
the adapter's per-env state (24 tensors + the two latch windows) snapshotted and restored on the untouched envs, because the
adapter term is stateful and runs for ALL envs on every `observation_manager.compute()` a partial reset needs. **Reward** per
transition `w_dense·(vf_true(s_{k+1}) − vf_true(s_k)) − w_time`, +1 at A on the last transition, 0 at B/C. **`time_outs`** = bucket C.
**Frame stack** 4 × 17 = 68-D actor, critic 68 + 6 (true vf, true bearing, r/2, true-CLEAR). `episodes.csv` (every termination),
`train_starts.npz` (every accepted start, for the disjointness test), `/ep/*` and `/reset/*` logged to the runner every 64 episodes.

**Trap found and fixed:** the harness resets the env TWICE before the strata redraw (once inside `RslRlVecEnvWrapper.__init__`,
once after seeding); with one reset the scene streams are one draw behind and 1/128 scenes matched. With two: **128/128 scenes
identical** (start vf to 3e-8, left_q exact).

## 2. Equivalence, RL env vs harness (circle heading, scene seed 12345, `p3_results/phaseC/smoke_circle`)

- Scenes 128/128 identical. First episode (before any async reset) stop decision AND bucket identical on **110/128**; 17 move by
  1–82 steps with the same bucket, 1 flips (env 52, 186 CORRECT vs 186 FALSE, a boundary case). More churn than a harness
  repeat (A2: 3–5 envs) because every async reset adds renders; renderer churn on `vf_hat` at the 1.036 gate is the mechanism
  (STEP74 §3.2). True-vf trace on the common prefix: median 3e-8, p90 4e-4.
- Per field on 27,962 common rows: claim 99.6 % exact, src one-hot 98.4–99.4 %, stop_hot 99.6 %, stop_run_norm 99.0 %, latched
  99.9 %, claim_run_norm 98.8 %, wall_pass_ratio max 8e-4, last_action max 3e-8; c_hat p95 0.019, vf_hat p95 0.035, bearing p95 0.022
  (LIVE keypoint churn). o_0 differs by ≤ 8e-3 on the perception fields only.
- The post-edit harness itself vs the frozen circle cell: 0 discordant scenes, 2 envs moved by ≤ 2 steps, max|Δvf| 0.021 — inside
  A2's churn.

## 3. F3 (`logs/rsl_rl/ap_v1/f3_wd1_wt0_seed0`, w_dense 1.0, w_time 0, training seed 0, 100 iterations)

| quantity | value |
|---|---|
| s / iteration (24 steps × 128 envs) | **5.30** (3.4–5.0 per iteration, no trend) |
| env-steps / s wall | 4.5 (1,485 resets over 2,400 steps; each reset renders and re-tries 1.5× on average) |
| VRAM peak | 0.94 GB |
| I by the §4 rule | **2000** (≤ 3 h → 2038 → floor to 100 → 2000) |
| buckets over training (1,357 episodes) | A 0.346 / B 0.085 / C 0.570, flat (last 300: 0.347 / 0.080 / 0.573); action std 1.0 → 0.74; no learning visible in 100 iterations — a timing run |
| evaluation-path check on benchmark seed 12345 | 42 correct stops of 128 vs circle 43 (Tango [−8.2, +6.6] pp, noise) — **not a result**; recorded as a benchmark exposure in PHASE_B §8 |

## 4. Deviations recorded in PHASE_B §8 (three)
1. `train_scene_seed` formula replaced by the sampler's actual mechanism; guarantee kept by the disjointness test.
2. The F3 policy was evaluated once on benchmark seed 12345 for the path check; from here every pre-confirmatory evaluation
   uses the validation scenes only.
3. I = 2000 from F3; grid 53 h; budget confirmation is the operator's before launch.

## 5. Files

New: `scripts/rsl_rl/{ap_osc, ap_rl_episode, test_ap_rl_episode, ap_rl_env, ap_rl_smoke, train_ap, test_ap_scene_disjoint,
phasec_obs_equivalence, phasec_policy_path_check, phasec_obs_table_v1}.py`, `run_phasec_chain.sh`; `p3_results/phaseC/{noop_check,
smoke_circle, circle_obsref_seed12345, validation/circle_seed2234{5,6,7}, policy_f3_seed12345, obs_table_v1_k1_mixed.*}`;
`logs/rsl_rl/ap_v1/f3_wd1_wt0_seed0/` (model_100.pt + runner_cfg.json + episodes.csv + train_starts.npz). Modified: `ap1_osc.py`
(OSC class moved out, `--driver policy`, `--policy-ckpt`; legacy paths untouched — no-op gate PASS), `PHASE_B_PREREG` (frozen stamp,
§3 decided, §8 amendments), STEP74 rev 2. Memory: `phase-c-rl-env-build`.

## 6. Not done / next
- **The grid is not launched.** Command per policy (I = 2000, ~2.9 h each, one at a time):
  `env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/train_ap.py --w-dense {0,1,5} --w-time {0,0.003333} --training-seed {0,1,2} --iters 2000 --outdir logs/rsl_rl/ap_v1/wd<d>_wt<t>_seed<s>`
  then validation: `ap1_osc.py ... --driver policy --policy-ckpt <model_2000.pt> --seed {22345,22346,22347}` and `phasea_score_cells.py`.
- A grid launcher + validation scorer script is not written (one evening's work; wanted before the 53 h burn).
- Validation memory/random/oracle rows at 22345-7 are not run (only circle); needed if validation is ever read against them.
- No re-tuning of anything frozen; E1 not built; the 5 unexplained creep envs untouched.

## 7. Retractions
None of my own this step. Rev 1 of the STEP74 G1 line stays retracted (STEP75 §1).
