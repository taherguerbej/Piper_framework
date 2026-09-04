# STEP 40 — (j′)+(k) committed; B0 border-gated source overlaps; B1 reproduces v5-R's 0.9621 exactly; **Phase 1b: both policies live, the reacher behind the latched gate reaches 347 / 347 latched targets within 3 cm — but 9–17 envs per seed never latch, and 9 of 347 latches are 11–15 mm off (the student's error tail, not occlusion).**

Policies frozen: v5-S `model_399.pt`, v5-R `dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt`.
N = 128, 12 m spacing, 3 seeds, HOME/REST via the operator-home transition. Wall-clock ~40 min.

---

## 0. Commit

**`a8e7286d2`** — V3.1 (j′): border 20 px primary, FK mask secondary, `in_frustum` := image
rectangle, `T_range` not the lever (stays 0.90), sustained-10 abort; and (k): the main set must
contain edge-clipped and inside-cone-outside-image frames, re-validation on live moving frames.

## B0 — border mask on the SOURCE (LIVE requires the keypoint ≥ 20 px from the border, else BRIDGE/PRIOR), one axis vs P1a-student

| variant | cond | in_view (3 seeds) | vs D1r2n128 | tight<15 | vs D1r2n128 | LIVE / BRIDGE / PRIOR |
|---|---|---|---|---|---|---|
| P1a-student | static | 1.0000 ×3 | overlap | 0.9007 / 0.9087 / 0.8911 | overlap | 1.000 / 0 / 0 |
| P1a-student | moving | 0.9600 / 0.9592 / 0.9626 | ABOVE | 0.5499 / 0.5524 / 0.5694 | overlap | 0.900 / 0.051 / 0.049 |
| **B0 border-gated** | static | 1.0000 ×3 | overlap | 0.9014 / 0.9097 / 0.8913 | overlap | 1.000 / 0 / 0 |
| **B0 border-gated** | moving | **0.9534 / 0.9614 / 0.9612** | overlap | 0.5430 / 0.5487 / 0.5673 | overlap | **0.803 / 0.104 / 0.093** |

**Pre-registration "overlap or above": overlap** — the B0 span [0.9534, 0.9614] overlaps P1a-student's
[0.9592, 0.9626] (two seeds inside, one below). The border gate doubles the non-LIVE share
(10 → 20 % of moving steps) and gives back the "above" margin the ungated source had; static is
untouched. Nothing else moved.

## B1 — the reach baseline, reproduced

| | value |
|---|---|
| adopted checkpoint | `logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt` (the final of the Stage 1e 1500-iteration j5-clip run; every stage evaluated `model_1499.pt`; the Stage 1e acceptance ran at 17:29 on the 17:26 file) |
| eval | `eval_v5r.py --task Isaac-Dual-Piper-Reach-v5R-j5clip`, N = 512, seed 12345, 3 targets × 12 s, settled = last 25 % of each interval |
| **static_left `success_at_3cm`** | **0.9621** (documented 0.962; Stage 1e acceptance JSON 0.962128) — reproduced to 4 decimals |
| settled EE error | 0.0177 m (Stage 1e: 0.01773) |
| seed spread of the baseline | Stage 1g seed 777: 0.9602 → **bar for B3 = 0.9621 − 0.0019 = 0.960** |

Loader equivalence (both policies loaded as bare `ActorCritic`s for the two-policy env):
`max |runner − direct| = 0.000` over 30 steps × 64 envs, v5-S and v5-R. **IDENTICAL.**

## B2 — the wiring and its cross-check

`scripts/rsl_rl/v5s_phase1b.py`: one env, right arm on v5-R's standard j5-clipped D1/D2 term,
observation groups `policy` (v5-S 23-D, student adapter with claim = c_hat ≥ 0.90 ∧ border 20 px ∧
FK mask), `estimate` (`LatchedEstimator`: v5-R's estimator state machine with the detection
replaced by the latch — never acquired → box centre + staleness 30 + confidence 0; latched → the
latched point in base frame, fresh, with the trained 1-step delay), `reacher` (v5-R's 7 terms
verbatim, `dual_piper_v5r_env_cfg.py:159–185`). Latch at 10 consecutive claims with |ΔR| < 10 mm,
latched point = window mean lifted through the FK camera pose. Post-latch abort OFF; the (j′)
abort computed and logged.

**Cross-check (50 states × 3 seeds):** the TRUE camera-frame target lifted through the FK camera
pose, expressed in `right_base_link` through v5-R's own `adapter_estimate_to_rightbase`, vs the
privileged `true_target_pos_rightbase`: **max residual 1.07–1.11e-6 m = 0.14 float32 ulps** of the
world coordinate (7.6e-6 m). STEP33 floor.

## B3 — Phase 1b, 3 seeds (episode: operator home → transition → v5-S tracks → latch → v5-R reaches)

| seed | latched k/N | time to latch med/p90 (steps) | false latches (> 10 mm) | latch err med/p95 mm | **reach success given latch** | time to reach med/p90 (steps) | EE err at end med/p90 | inter-arm during reach q10/q50/min | contact events | (j′) would-be aborts | searcher post-latch in_view / tight | B2 max m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12345 | 117/128 | 13 / 57 | **5/117** | 1.20 / 7.20 | **117/117 = 1.0000** | 282 / 344 | 3.1 / 12.1 mm | 0.279 / 0.294 / 0.234 | 0 | 0/117 | 1.000 / 0.512 | 1.08e-6 |
| 12346 | 111/128 | 11 / 44 | 1/111 | 1.27 / 4.16 | **111/111 = 1.0000** | 284 / 356 | 3.6 / 56.5 mm | 0.278 / 0.294 / 0.220 | 0 | 2/111 | 1.000 / 0.516 | 1.11e-6 |
| 12347 | 119/128 | 17 / 67 | 3/119 | 1.24 / 8.46 | **119/119 = 1.0000** | 280 / 351 | 3.2 / 14.4 mm | 0.278 / 0.294 / 0.218 | 0 | 2/119 | 1.000 / 0.514 | 1.07e-6 |

Transition realised minimum clearance 0.272 m on every seed, 0 held steps. Joint-limit margin never
binding on the reacher. Success = right link6 origin within 3 cm of the TRUE target held 30
consecutive steps after the latch (v5-R's documented radius; its own metric is the fraction of
SETTLED steps, so the two are the same radius on different windows).

**Pre-registered readings:**
1. **False latches 0 / N — NOT met: 9 / 347 (2.6 %).** All nine are 10.8–14.6 mm off, c_hat ≈ 1.0,
   θ at latch 10–23°, inter-arm 0.29–0.45 m (no occlusion, masks clear), latched at steps 9–245. They
   are the student's 10–15 mm error tail (STEP38 §B.3's p95), not a gate failure; the reacher then
   lands exactly on the latched point (end EE error 11–17 mm), so the 3 cm success is unaffected.
   Latch error does not depend on θ at latch (medians 1.2–1.7 mm below 10°, 10–20°, above 20°).
2. **Reach success given latch ≥ 0.960 — met: 1.0000 / 1.0000 / 1.0000.** Time to reach 280–284
   steps median (9.4 s) after the latch, from REST at the 0.15 rad/s clamp.
3. **(j′) would-be aborts: 4 / 347** (0, 2, 2) — confident, mask-clear, sustained disagreement
   > 20 mm on a fixed target; all four would have been false. Logged, not applied.
4. **Any latch on a self-occluded frame = mask failure:** none — every latch had the FK mask clear
   and inter-arm ≥ 0.29 m.

**Not pre-registered, and the thing to fix next: 9–17 envs per seed (7–13 %) NEVER latch.** They
are not blind — c_hat ≥ 0.90 on 49–52 % of their steps, claim runs of 57–294 consecutive steps,
θ and per-step |Δθ| indistinguishable from the latched envs (0.30 vs 0.29 °/step). The failing
condition is the **|ΔR| < 10 mm range-stability window**, which never coincides with a 10-claim run
in those envs (the range trace is not in this run's dump, so the exact cause — student range
jitter vs radial camera motion — is the first thing to log). Consequence: their reacher sits on
the PRIOR (box centre) for the whole episode, 71–88 mm from the target at the end. The masked-claim
share in those envs is 30 % of confident frames (border + FK), vs 23 % in latched envs.

Two envs (seed 12346) that latched and reached drifted to 56 mm EE error at the end (seed 12347: 80
and 95 mm) — v5-R hovering after a 12 s "target interval" it was trained on; recorded, not chased.

## Wall-clock

| step | time |
|---|---|
| (j′)+(k) commit, adapter/eval edits | 4 min |
| B0 × 3 | 8 min 33 s |
| loader checks (re-run after a `load_state_dict` return-type fix) | 1 min |
| B1 `eval_v5r` | 1 min 50 s |
| B3 × 3 | 6 min (1 min 56 s each) |
| aggregation, breakdowns | 3 min |
| session | ~40 min |

## Artefacts (uncommitted except `a8e7286d2`)

`scripts/rsl_rl/v5s_student_adapter.py` (border-gated LIVE, (j′) claim, latch state),
`policy_loader.py`, `check_policy_loader.py`, `v5s_phase1b.py`, `aggregate_phase1b.py`,
`run_b0_step40.sh`, `run_b_step40.sh`; `p3_results/v5s_noise/{B0_border_seed*, B1_v5r_repro,
B3_phase1b_seed*, b0_step40, B_loader_*.log, phase14_b0.log, phase15_b.log}`.
