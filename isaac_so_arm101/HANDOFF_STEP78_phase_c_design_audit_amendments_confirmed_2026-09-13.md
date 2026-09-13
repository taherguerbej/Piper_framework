# STEP78 — the Phase C design audit acted on: five §8 amendments (normalise-raw action mapper, C a true terminal, seed ownership, abort on exhausted resets, diagnostics), and the confirmation checks all PASS on validation seeds

**2026-09-13, `dev/hw-mainset`, on `3781c0232` + the uncommitted Phase A/B/C files (+ STEP77 gallery).** Operator: "Proceed with
normalize-raw, a shared finite-checked action mapper, and C as a true terminal without bootstrapping. Apply the seed and diagnostic
fixes. Abort explicitly on exhausted reset retries. Record the amendments before validation, then run the proposed confirmation checks.
Keep E0, observations, stop rule, reward grid and amplitude unchanged. Do not launch the training grid yet." **Nothing committed. No
grid policy trained. The grid is NOT launched.** Six Isaac launches (validation seeds only, one process at a time, 8–95 s each).

Source: `/mnt/data/oscbf-piper-fork/PHASE_C_ENV_DESIGN_AUDIT_2026-09-13.md` (a source-level review with CPU probes,
`artifacts/phase_c_design_review_2026-09-13/probe.json`). Every code citation in it was verified against the tree before acting.

---

## 0. The verdict table

| audit item | verified | resolution (PHASE_B §8 amendment 2026-09-13, items 1–5) | confirmation |
|---|---|---|---|
| 1 High — `clip_actions=1.0` never applied; training and eval normalise the raw sample | yes (`isaaclab_rl/.../vecenv_wrapper.py:154-155` is bypassed; no wrapper on this path) | **normalise-raw registered** (amendment 1): ONE function `ap_rl_action.direction_from_action` (unit a/‖a‖, ‖a‖ ≤ 0.05 keeps the previous direction, non-finite raises) called by `ap_rl_env.step`, `ap1_osc.py --driver policy` and `phasec_policy_path_check.py`; `clip_actions` stays in the cfg, recorded as inert | `test_ap_rl_action.py` 20 checks incl. source scans; path check on validation seed 22345: **25,370 driving rows, max |Δdir| 3.3e-6, p99 6.8e-7, 116 dead-zone rows, PASS** |
| 2 High — bucket C returned `time_outs=True` → PPO stored r + γ·V(s_299) | yes (`rsl_rl/algorithms/ppo.py:161-164`); my STEP76 choice | **A, B, C true terminals** (amendment 2): `time_outs` all-False; γ^300 = 0.049 noted for scale | CPU: the installed `PPO.process_env_step` stores 0 with the flag off and γ·V with it on; live: `time_outs` all-False on normal steps AND at the forced budget; C rows get exactly dense − time, no +1 |
| 3 Medium — actor init depended on the scene seed + reset workload | yes (`ap_rl_env.py:120` re-seeds torch; the runner never seeds) | `seed_policy_init(training_seed)` immediately before `OnPolicyRunner` (amendment 3) | CPU: identical initial weights across scene seeds/workloads, distinct across training seeds; order asserted by source |
| reset retry exhaustion "flag and admit" | yes (F3: 0 of 1,485) | **abort** with `RuntimeError` naming envs + reasons (amendment 4); `reset_flagged`/`n_flagged` removed | live: impossible band → `RuntimeError("reset retry budget (20) exhausted on envs [0] … vf_out_of_band")` after exactly 21 attempts |
| wall-trace lists grow without bound | yes (`ap_osc.py:84-88`, ~0.6 GB + 336k tensors over 48k steps) | `OSC(trace=False)` in training (amendment 5); harness default `trace=True` | no-op gate PASS (the harness path is untouched) |
| finite obs not asserted on the training path | yes | `_assemble_rows` raises naming env + field | live: injected NaN in `c_hat` → `RuntimeError(… envs [0] (fields ['c_hat']))` |
| outdir reuse | yes | `train_ap.py` refuses a non-empty outdir (`--overwrite` wipes) | source scan |
| reset-isolation evidence narrower than the claim | agreed | `ap_rl_isolation_smoke.py`: force a partial reset, assert the untouched envs' control state EXACTLY | **44 state arrays × 6 untouched envs exactly unchanged** (k, run, stop_run, vf_prev, start_vf, R0, dirs, stack, priv, obs_row, OSC q_cmd, joint_pos both arms, body_pos_w, p_cam, leaf discs, 22 adapter fields + the two latch windows); reset envs at a valid s_0 |
| throughput units | wording | "4.5 env-steps/s" = 4.5 VECTOR steps/s = 580 transitions/s; F3's 5.30 s/iter and I = 2000 stand | — |

Not changed, as instructed: E0, `RL_AP_OBS_SPEC_V1` × 4, the (p) stop, the reward grid, A = 0.30, the comparator rows, the seeds.

## 1. Code (all under `scripts/rsl_rl/`)

New: `ap_rl_action.py` (the mapper + `seed_policy_init`), `test_ap_rl_action.py` (CPU, 34 checks, ALL PASS), `ap_rl_isolation_smoke.py`
(live, 15 checks), `run_phasec_confirm.sh` (the chain). Modified: `ap_rl_env.py` (mapper; `time_outs` zeros; abort on exhaustion;
finite assert; `trace=False`; `/reset/tries_max` replaces `/reset/flagged_total`), `ap_osc.py` (`trace` flag), `ap1_osc.py` (policy
driver → mapper, ~4 lines; legacy paths untouched), `train_ap.py` (seed before runner; outdir guard; summary `reset_tries_max`),
`ap_rl_smoke.py` (no `n_flagged`), `phasec_policy_path_check.py` (mapper), `ap_rl_episode.py` (docstring). `PHASE_B_PREREG` §8: the
five amendments, recorded BEFORE the checks ran.

## 2. The confirmation chain (`p3_results/phaseC/confirm_2026-09-13/`, chain log alongside)

| check | seed | result |
|---|---|---|
| `test_ap_rl_action.py` (CPU) | — | **34/34 PASS** |
| `ap_rl_isolation_smoke.py` N = 8 | 22346 | **15/15 PASS** (8 s): normal-step contract; partial-reset isolation exact; s_0 validity; forced timeout (all C, `time_outs` False, no +1, all async-reset); finite assert; retry-exhaustion abort |
| no-op gate (sweep reference vs `ap31/radial/bitid_default_seed12345`) | 12345 (the frozen gate cell) | **PASS — every array and scalar identical** after the `ap1_osc.py` edit |
| `--driver policy` cell (F3's `model_100.pt`) + `phasec_policy_path_check.py` | 22345 | **PASS**, max 3.3e-6 on 25,370 rows; `test_obs_v1_equivalence.py` live-loop **PASS** |
| `ap_rl_smoke.py` N = 128 circle vs `validation/circle_seed22345` | 22345 | scenes **128/128 identical** (start vf to 3e-8, left_q exact); first-episode stop-and-bucket agree **102/128**, 26 moved (median 6 steps), **6 bucket flips**; correct-stop 54 vs 52 (inside ±3.7 envs); vf trace on the common prefix median 3e-8, p90 4e-4; 3.18 steps/s, 0.94 GB |

The 102/128 records a measured training/harness discrepancy, including six bucket flips. Renderer churn from additional
async-reset renders is the suspected mechanism, consistent with earlier observations; STEP76 used a different scene seed,
so these counts alone do not prove absence of a regression. The net 54 minus 52 can hide opposing flips. Exact control-state
isolation is established separately by the partial-reset check above.

For the record only (the F3 policy is discarded by §5.2): the 100-iteration policy scores 58/128 on validation seed 22345 vs the
circle's 52: +4.6875 pp, outside the stated ±2.914 pp A/A band. This remains a one-seed diagnostic, not a superiority result;
a paired interval and the registered multi-seed confirmation would be required.

## 3. Retractions
1. **STEP76 §1 "`time_outs` = bucket C" is replaced** (amendment 2); it was an unregistered continuing-task bootstrap on a finite-budget terminal.
2. **The first run of the isolation smoke reported a FAIL on `ada._last_range` / `ada.last_vf_hat` of the untouched envs. That was
   the smoke's own defect** — `torch.equal` reads NaN ≠ NaN and both fields hold NaN for envs without a range / stop signal. A probe
   traced both fields through every stage of the partial reset: the restore is exact on every untouched env. The smoke's equality is
   now NaN-aware; the FAIL is withdrawn.
3. The smoke's first crash ("Inplace update to inference tensor") was the smoke calling `_reset_envs` outside `torch.inference_mode`;
   in the env every call is inside `step()`'s inference block. Trap recorded: direct calls into the env's internals must be wrapped.

## 4. Not done / next
- **The grid is not launched** (operator's instruction). Per policy: `train_ap.py --w-dense {0,1,5} --w-time {0,0.003333} --training-seed
  {0,1,2} --iters 2000 --outdir logs/rsl_rl/ap_v1/wd<d>_wt<t>_seed<s>` (now refuses a non-empty outdir).
- The grid launcher + validation scorer are still unwritten (one evening).
- Validation memory/random/oracle rows at 22345–7 still only exist for the circle.
- Files: `p3_results/phaseC/confirm_2026-09-13/{isolation_smoke_seed22346, noop_check, noop_gate.txt, policy_f3_val22345,
  policy_path_check.json, obs_v1_equivalence.txt, smoke_circle_val22345}`, `..._chain.log`. The probe script lives in the session
  scratchpad only (its finding is §3.2).

## Follow-up correction, 2026-09-13

The production fixes above stand. Subsequent review found that the seed test reseeded twice, masking a broken helper,
and that the live budget test exercised eight C outcomes and no A/B stops. The duplicate seed call has been removed;
the revised smoke deliberately injects post-physics perception/visibility to exercise nonempty A/B/C groups at decision 300,
with exact terminal-reward checks. Original results above remain historical, not results of the revised test.
See the follow-up handoff for new execution evidence.
