# STEP 34 — regime R-deploy: reacher-side anchors, one target per episode, home pose. **D0 never-acquired drops 10 % → 1.0–1.4 %; D1 (home pose) frames every target from step 0 and leaves nothing unacquired.** These are the comparator spans for Phase 1a / Phase 2.

Read-only on the policy (`model_399.pt`). Privileged bearing throughout (`--variant none`).
Nine evals + one bit-identity verify, 8 min of sim. V3.1 (e) committed first.

---

## 0. COMMIT

`8561f636c` — `PERCEPTION_CONTROL_STRATEGY_V3` amendment (e), alone: FIND dissolved; PRIOR =
one bearing at the box centre; deployment home pose = the STEP33 k = 1 pose; deployment-shaped
evals filter exogenous anchors to the reacher's side; look-point tiling, teacher-trajectory
replay and §5 trigger 1 removed; anchor screening = retrain-time realism fix, not a trigger.

## 1. THE REGIME, as built (`scripts/rsl_rl/v5s_regime.py`, eval flags `--regime`, `--start-pose`)

| pin | implementation | verified |
|---|---|---|
| anchor filter: right link6 y at the anchor ≤ −0.05 (= `right_ee_pose.ranges.pos_y[1]`, read from the cfg, not retyped) | `FilteredExogenousRightArmAction._draw`: rejection from the SAME 16,384-anchor pool, redraw until valid; applies to EVERY pool draw (per-episode anchor and the moving condition's reach targets — the deployed reacher parks above the edge in neither role) | FK of every retained anchor ≤ −0.0506 on all 3 pools (0 / 1,536 anchors above the edge) |
| **pool retained** | — | **0.6624 / 0.6725 / 0.6688** (seeds 12345/6/7; each seed has its own pool); rejected draws 1,915 / 1,623 / 1,785 per eval |
| target once per episode | `resampling_time_range = (37, 37) s` > the 36 s episode; the reset draw is the only draw | 0 resample events in every R-deploy rollout (2 in every old-regime rollout, at steps 359 / 719) |
| start = home pose (D1) | left `init_state.joint_pos` := k = 1 pose, `reset_joints_by_scale` range (1, 1) — the event still draws from the global stream, so the target stream stays paired with D0 | `q_start` spread 0.000 rad across envs; θ at step 0 median 26.5°, max 43.3°, **512/512 in the frustum at step 0, all seeds** |
| default flags = strict no-op | no import, no cfg touch | **bit-identity ×2**: `_verify_none_regime_edit` and `D2_seed12345` both reproduce `find_none_seed12345` on 137/137 JSON fields and all 25 dump arrays |

Home pose (STEP33 §7): `left_joint1..6` = [−1.4639, 0.2013, −0.2473, −1.202, −0.7802, −0.342].

**Caveat on "at the anchor", stated because the numbers show it.** The filter is exact on the
COMMANDED posture. The sim-REALISED right wrist crosses −0.05 in 7–14 envs per seed
(1.4–2.7 %): at step 0 by PD gravity sag after the teleport (median −0.0002 m, q90 +0.0004,
max +0.03 m in 2 envs of seed 12345), later by arm–arm contact pushing the right arm off
its anchor (max +0.17 m in one D0 env; D1 max +0.03). Not a filter defect; a plant fact.

## 2. D0 / D1 / D2 — per condition, 3 seeds (12345 / 12346 / 12347), 512 envs × 1050 steps

Never-acquired = no frustum entry after the 30-step prior window (STEP33's injector-index
rule, applied to the geometry so all three variants are comparable). First-acquisition in
that index. in_view = the gate's 55° cone after the settle. tight<15 from the gate JSON.
Inter-arm = per-env minimum over the post-settle window of the SAME link-origin distance the
gate's sanity row reads; global = min over all envs.

### D0 — R-deploy, random start as trained (**the new comparator**)

| cond | never-acquired | first-acq med (steps) | p90 | in_view | tight<15 | inter-arm per-env min q10 / q50 / q90 (per seed) | global min |
|---|---|---|---|---|---|---|---|
| STATIC | **0.0117 / 0.0137 / 0.0098** | 145 / 140 / 147 (4.7–4.9 s) | 252 / 247 / 249 (8.2–8.4 s) | **0.9052 / 0.9146 / 0.9109** | **0.4991 / 0.5234 / 0.5033** | .201/.282/.446 · .201/.284/.444 · .204/.293/.464 | 0.102 / 0.085 / 0.093 |
| MOVING | 0.0000 / 0.0000 / 0.0000 | 165 / 159 / 156 | 258 / 272 / 262 | 0.9020 / 0.8971 / 0.9080 | 0.5204 / 0.5148 / 0.5225 | .153/.229/.284 · .135/.224/.284 · .148/.232/.291 | 0.080 / 0.060 / 0.058 |
| gate ratio | **0.9965 / 0.9808 / 0.9968** | | | | | | |

### D1 — R-deploy, start = home pose (axis: start pose)

| cond | never-acquired | first-acq | p90 | in_view | tight<15 | inter-arm per-env min q10 / q50 / q90 | global min |
|---|---|---|---|---|---|---|---|
| STATIC | **0 / 0 / 0** | in frustum at step 0, 512/512 (index reads 30 = the prior-window floor) | — | **0.9481 / 0.9501 / 0.9560** | **0.5451 / 0.5493 / 0.5682** | .183/.298/.473 · .195/.300/.463 · .200/.311/.481 | 0.106 / 0.105 / 0.115 |
| MOVING | 0 / 0 / 0 | in frustum at step 0, 512/512 | — | 0.9489 / 0.9433 / 0.9566 | 0.5297 / 0.5316 / 0.5466 | .136/.214/.278 · .135/.211/.275 · .134/.215/.278 | 0.059 / 0.061 / 0.061 |
| gate ratio | 1.0009 / 0.9928 / 1.0006 | | | | | | |

### D2 — old regime, random start (= the existing baseline, re-run under the same code)

| cond | never-acquired | first-acq med | p90 | in_view | tight<15 | inter-arm per-env min q10 / q50 / q90 | global min |
|---|---|---|---|---|---|---|---|
| STATIC | 0.0898 / 0.1094 / 0.0996 | 164 / 155 / 160 | 311 / 276 / 261 | 0.7786 / 0.7831 / 0.7973 | 0.3702 / 0.3948 / 0.3955 | .152/.245/.415 · .138/.251/.406 · .152/.256/.425 | 0.062 / 0.059 / 0.063 |
| MOVING | 0.0039 / 0.0176 / 0.0137 | 199 / 192 / 175 | 433 / 329 / 302 | 0.8081 / 0.8126 / 0.8334 | 0.3750 / 0.3931 / 0.3852 | .083/.173/.259 · .082/.176/.257 · .085/.175/.261 | 0.058 / 0.057 / 0.058 |
| gate ratio | 1.0379 / 1.0376 / 1.0453 | | | | | | |

**The gate ratio is for the record only.** The regime changes BOTH conditions — it removes
the static-side deficit (the across-midline anchors) that made the old ratio sit above 1 —
so D0's 0.98–1.00 and D1's 0.99–1.00 are not comparable to the old 1.038–1.045. All nine
are above the 0.95 bar. What IS comparable across the three variants, per condition:
static in_view 0.78 → **0.91** (D0) → **0.95** (D1); static tight<15 0.37–0.40 → **0.50–0.52**
→ **0.55–0.57**; static global inter-arm min 0.06 → 0.09–0.10 → 0.11 m (the filter also
lifts the near-contact regime); moving barely moves except the in_view floor (0.81 → 0.90).

## 3. THE PRE-REGISTERED READINGS

1. **"D0 never-acquired drops from ~10 % to ~1 %"** — **confirmed: [0.010, 0.014]**, 5–7
   envs per seed, against the 0.7–0.8 % the STEP33 y ≤ −0.05 bins predicted (the bins were
   a different draw; the span is 3 seeds). The residual is the near-contact tail on LEGAL
   anchors: the D0 static envs with in_view < 0.1 (6 per seed) have an inter-arm minimum
   median 0.186 m vs 0.287 for the rest; rate 14 % when the minimum is < 0.12 m (n = 7),
   0.5 % when ≥ 0.2 m.
2. **"D1 first-acq median drops under the settle window"** — **confirmed trivially: the
   home pose puts every target inside the frustum at step 0** (θ₀ median 26.5°, p95 38.0°,
   max 43.3°; 3,072 / 3,072 env-conditions). There is no first swing left to measure.
3. **"If D1's never-acquired is not ~0, report which envs and their anchors"** — it is
   exactly 0 on every seed and condition, so the clause does not fire. Reported anyway,
   because "acquired" by the frustum rule is not "tracked": **18 D1 STATIC envs (4 / 9 / 5
   per seed, 1.2 %; 0 moving) start in the frustum at θ₀ 29–43° — near its edge, never
   centred — drift OUT to 56–65° and stay** (θ never improves on θ₀; end-of-rollout θ 56–65°,
   in_view 0.00–0.10). Their anchors are all LEGAL (right link6 y −0.05 … −0.33) but CLOSE:
   inter-arm minimum median 0.131 m vs 0.305 for the other envs; rate 26 % when the minimum
   is < 0.12 m (n = 19), **0 % when ≥ 0.2 m**. Same mechanism as STEP33 §6 at a smaller
   scale — at short inter-arm distance the −10/s collision term beats the pointing terms.
   The 18 (seed · env · right-link6 y at step 0 · inter-arm min · θ₀ → θ_end):

   12345: 31 (−0.23, 0.125, 37→57), 36 (−0.14, 0.114, 30→60), 329 (−0.24, 0.123, 37→61), 400 (−0.07, 0.127, 37→60)
   12346: 203 (−0.28, 0.139, 33→56), 204 (−0.19, 0.136, 37→63), 210 (−0.30, 0.158, 41→57), 234 (−0.19, 0.109, 39→61), 300 (−0.24, 0.135, 42→62), 365 (−0.33, 0.156, 42→60), 439 (−0.24, 0.105, 37→60), 445 (−0.06, 0.128, 42→62), 490 (−0.18, 0.106, 43→65)
   12347: 282 (−0.10, 0.160, 41→58), 374 (−0.05, 0.142, 34→60), 423 (−0.29, 0.134, 29→59), 436 (−0.23, 0.115, 37→56), 500 (−0.11, 0.135, 41→63)

   Full anchor joint vectors: `regime_step34/per_env.csv` (`variant == D1`, `in_view < 0.1`).

Two things worth carrying that were not pre-registered:
- **The trained reset distribution faces away from the box.** D0/D2 start with the target in
  the frustum in only 3.5–4.9 % of envs (θ₀ median 97°), so D0's 4.7–4.9 s first acquisition
  is the swing from `default × U(0.5, 1.5)`, not an anchor effect. D1 removes it by
  construction; a deployment that starts at the home pose inherits D1's numbers.
- **D1's 5 % residual out-of-cone (in_view 0.95, not 1.0)** is not the 18 envs alone: the
  policy also wanders off-centre from a framed start (19 envs below 0.5 at seed 12345). A
  home pose is a start, not a hold.

## 4. WALL-CLOCK

| step | time |
|---|---|
| amendment + commit | 1 min |
| bit-identity verify (old regime, seed 12345) | 49 s |
| nine evals, sequential (`run_regime_step34.sh`) | **7 min 11 s** (15:37:40 → 15:44:51, ~48 s each) |
| aggregation | seconds |
| session | ~17 min |

MemAvailable 9.3 GB at launch, one Isaac process at a time.

## 5. ARTEFACTS (uncommitted — only the amendment was asked to be committed)

- `scripts/rsl_rl/v5s_regime.py` — `FilteredExogenousRightArmAction{,Cfg}`, `HOME_POSE_K1`, `install()`.
- `scripts/rsl_rl/eval_v5s.py` — `--regime {old,R-deploy}`, `--start-pose {trained,home}`; the
  dump gains `inter_arm_min_per_env` and `right_link6_pos_w_sub`; `regime` block in the JSON.
- `scripts/rsl_rl/run_regime_step34.sh`, `scripts/rsl_rl/aggregate_v5s_regime.py`.
- `p3_results/v5s_noise/{D0,D1,D2}_seed{12345,12346,12347}/` (gate JSON, dumps), `_verify_none_regime_edit/`,
  `regime_step34/{regime_summary.json, per_env.csv, log.txt}`, `phase7_regime.log`.

NOT done, per scope: policy change, anchor-pool rebuild, Phase 1 harness, injector.
