# Handoff — P0.2 frozen-teacher gate, 2026-08-19

**Status:** P0.2 complete, plus four follow-up experiments. **The architecture decision is open and
is yours to make.** Nothing in `TEACHER_STUDENT_STRATEGY_V2.md` has been changed.

**Scope:** simulation only. No hardware, ROS, CAN or ZED. Nothing trained. v3 weights, the 51-D
observation contract, camera geometry, runtime calibration (B), the PnP-vs-depth signal (A2),
LOO hand-eye (C1) and all deployment code are untouched.

---

## 1. Bottom line

The P0.2 exit criterion as written **fails**: under ORACLE_ESTIMATE, condition C (external scripted
left-arm sweep) reaches `success_at_3cm` 0.409 against condition A's 1.000, versus a 0.80·A bar.
By the letter of STRATEGY §20.4 that rejects Architecture B.

**Four follow-up experiments show that verdict does not mean what it appears to mean.**

1. The collapse is **not** caused by external ownership of the left arm. When an external owner
   drives the arm inside the state region v3 itself occupies, `success_at_3cm` is **0.997** — full
   recovery, with the external action still in the `left_last_action` slot.
2. The collapse is **not** caused by the `left_last_action` distribution mismatch. Fixing that slot
   perfectly recovers only 22% of the gap; fixing the *state* recovers 99.6%.
3. The collapse is **entirely observation-mediated**. Rewriting four left-arm observation groups to
   A's values while the arm physically executes C's sweep restores A's performance exactly
   (1.15 cm vs A's 1.16 cm, success 1.000). There is no physical or safety-coupling residual.
4. The binding constraint is **v3's own posture**. v3 parks left joints 2–6 against their hard
   stops, 0.09–0.17 rad outside the 0.9 soft envelope the OSCBF deployment filter enforces, leaving
   only `left_joint1` free. That posture is a consequence of the §4.4 action-magnitude defect
   (|a| ≈ 10–12), and it is what makes any clamp-legal search trajectory out-of-distribution.

**Reframed conclusion:** the frozen teacher tolerates an external left-arm owner completely — but
only inside a thin, near-degenerate, deployment-illegal slice of joint space. The obstacle to
Architecture B is the §4.4 defect, not the two-policy split. §4.4 has therefore stopped being a
deployment-only risk and is now on the critical path for the research architecture.

---

## 2. The experiment chain

Each experiment was authorised only after the previous one; each answers a question the previous
one raised. All runs: `Isaac-Dual-Piper-Teacher-Reach-Play-v0`, frozen v3 checkpoint
(`policy.pt`, md5 `70916f63a553ac437ddd281839e4846f`), 128 envs × 3 episodes × seeds {0,1,2},
matched seeds across conditions. **45 runs total.**

### 2.1 P0.2 main sweep — 9 runs

Conditions A (native) and C (scripted sweep, amplitudes 0.15 / 0.30 / 0.50 rad on `left_joint1`),
in three estimator modes.

| ORACLE_ESTIMATE | succ@3cm | succ@5cm | mean cm | p95 cm | min clearance |
|---|---|---|---|---|---|
| A | 1.000 ± 0.000 | 1.000 | 1.16 | 1.59 | 0.081 m |
| C amp 0.15 | 0.409 ± 0.024 | 0.898 | 3.40 | 5.36 | 0.076 m |
| C amp 0.30 | 0.375 ± 0.014 | 0.880 | 3.54 | 5.60 | 0.070 m |
| C amp 0.50 | 0.424 ± 0.030 | 0.927 | 3.34 | 5.18 | 0.076 m |

Fails on every seed and amplitude. Cohen's h ≈ 1.72–1.82 (large). **Degradation is flat across a
3.3× amplitude range** — the first hint that the mechanism is not "how much the arm moves".
Safety held everywhere: minimum inter-arm clearance never below 0.062 m against a 0.05 m floor.

**REAL_ESTIMATE (diagnostic, no gate):** C collapses to 0.000 with `acq_frac` 0.12 and stale runs
spanning entire 600-step episodes — the sweep never finds the target, so the right arm reaches the
fabricated box-centre prior at ~11 cm error. Exactly STRATEGY §2.4.

**REAL + bursty dropout (90/60 steps, 40% occluded)** — the first sustained-staleness measurement
in the project: condition A holds 0.674 ± 0.012 with a **max consecutive stale run of 387 steps
(12.9 s)**, mean error 2.99 cm, acquisition still 1.00. The old 24-cell CSV structurally could never
exceed ~1 stale step.

### 2.2 B1 / B2 / B3 — shadow-slot diagnostic — 9 runs

Does the `left_last_action` distribution mismatch explain the collapse? Physical trajectory fixed
(C, amp 0.15); only the content of observation dims 12–17 varies.

| variant | slot content | succ@3cm | mean cm | obs_l2 slot |
|---|---|---|---|---|
| B1 | external action (= C) | 0.409 ± 0.024 | 3.40 | 10.408 |
| B2 | v3's native action, same step | 0.539 ± 0.016 | 2.94 | 0.785 |
| B3 | native actions permuted across envs | 0.583 ± 0.012 | 2.90 | 1.560 |

B2 closes 22.0% of the gap, B3 29.5%. **B3 ≥ B2 on every seed**, so the little the slot contributes
comes from its *distribution*, not its causal correctness. ~70–78% of the collapse survives every
slot fix.

B3 was chosen because a multiplicative magnitude-match is impossible here: with `joints=(0,)` the
external action is identically zero in 5 of 6 dims, so no gain can give them native magnitude. A
cross-env permutation is an exact distributional match by construction.

### 2.3 Left-arm state instrumentation — 3 runs

Read-only. Reproduces the P0.2 oracle rows bit-identically, proving it did not perturb the runs.

| joint | cond | mean dist to hard limit | frac outside 0.9 envelope | max excursion |
|---|---|---|---|---|
| j1 | A | 0.410 | 0.000 | 0.000 |
| j2 | A | 0.004 | 0.978 | 0.158 rad |
| j3 | A | 0.008 | 0.966 | 0.151 rad |
| j4 | A | 0.045 | 0.636 | 0.175 rad |
| j5 | A | 0.017 | 0.905 | 0.122 rad |
| j6 | A | 0.017 | 0.938 | 0.209 rad |
| all | C | 0.258–0.499 | 0.000 | 0.000 |

A-vs-C normalised-position histogram overlap: **0.007–0.038** across all six joints — near-disjoint.

`soft_joint_pos_limits` in Isaac Lab is *already* the 0.9-scaled band (`mean ± 0.5·range·0.9`), so
"inside the 0.9 envelope" means inside that array, not a further scaling.

**Tautology to discount:** C's envelope compliance is largely by construction —
`_ClampLegalSource` clamps to the soft limits. The non-tautological content is all on the A side.

### 2.4 E — the causal discriminator — 3 runs

Completes a 2×2 over left-arm **state** and `left_last_action` **slot**:

| | slot = external | slot = native |
|---|---|---|
| **state OOD** | B1 **0.409** | B2 **0.539** |
| **state in-distribution** | E **0.997** | A **1.000** |

E holds joints 2–6 at condition A's own measured mean positions (captured per-seed in the same
process, nothing hardcoded) and sweeps j1 inside A's band at the same amplitude and period as C.

- Fix the **state**, leave the slot external: 0.409 → 0.997 = **99.6% of the gap**
- Fix the **slot**, leave the state OOD: 0.409 → 0.539 = **22.0% of the gap**

**Decisive ordering:** B2 has the best possible slot match (obs_l2 0.79 — v3's own action) and
scores 0.539; E has a *worse* slot match (4.45) and scores 0.997. No slot-driven mechanism produces
that ordering.

**Validity:** E-vs-A occupancy overlap is 0.709–0.992 per joint (C's is 0.007–0.038), so E did reach
A's distribution — j1 (0.790) and j4 (0.709) only partially.

**E is a diagnostic, not a deployable behaviour.** It needs no rate limit and hard-limit clamping to
reach A's posture: at the 0.15 rad/s deployment clamp, `left_joint6` alone would need ~14 s of a
20 s episode.

### 2.5 R — positive control on the intervention path — 3 runs

Replays A's own recorded left-action trace through the external override.

| quantity | pre-specified | measured | |
|---|---|---|---|
| success@3cm | exact | 0.00e+00 | PASS |
| mean error | ≤ 1e-4 m | 1.24e-09 | PASS |
| median / p95 | ≤ 1e-4 m | ~1e-08 | PASS |
| `left_last_action` | ≤ 1e-5 | 0.00e+00 (bit-exact) | PASS |
| left joint pos/vel | ≤ 1e-4 rad | 1.3e-3 L2 / 12 dims (~3.7e-4 per dim) | exceeded ~4× |
| right commanded action | ≤ 1e-4 | 1.6e-3 L2 / 6 dims (~6.7e-4 per dim) | exceeded ~7× |

**Judgement: PASS.** The exceedances are float-level nondeterminism compounding over 600 closed-loop
steps, not a path defect: injected actions are bit-identical, `right_deflection_max` matches
*exactly*, mean inter-arm distance differs by 2.6e-5 m, and every outcome metric matches to 1e-9.
`inter_arm_min` differs by 1.07e-2 m because it is an extremum over 230k samples — the statistic
most sensitive to such perturbation.

### 2.6 O — observation vs physical decomposition — 18 runs

C's physics unchanged; observation groups rewritten to A's step-aligned values.

| spoofed group | mean cm | p95 cm | succ@3cm | mean-error gap closed |
|---|---|---|---|---|
| none (= C) | 3.40 ± 0.03 | 5.36 | 0.409 ± 0.024 | — |
| **left_joint_pos_rel + vel_rel** | **1.86 ± 0.01** | 2.75 | **0.974 ± 0.020** | **68.5%** |
| left_camera_frame_pose | 2.97 ± 0.03 | 4.40 | 0.539 ± 0.031 | 18.9% |
| left_last_action | 3.04 ± 0.02 | 4.27 | 0.484 ± 0.021 | 16.1% |
| inter_arm_min_distance | 3.38 ± 0.03 | 5.33 | 0.414 ± 0.021 | 0.9% |
| **all four** | **1.15 ± 0.02** | 1.58 | **1.000 ± 0.000** | **100.0%** |

A reference: 1.16 cm, p95 1.59, success 1.000.

**The gap is 100% observation-mediated.** No residual remains for a physical or safety explanation.
Left proprioception dominates; camera pose and the action slot are minor and comparable; inter-arm
clearance contributes nothing.

Right-arm physical path (unspoofed A vs C) confirms it in the opposite direction from a coupling
hypothesis:

| quantity | A | C | C − A |
|---|---|---|---|
| right deflection mean (rad) | 0.751 | 0.276 | −0.475 |
| right deflection max (rad) | 6.727 | 6.239 | −0.488 |
| right joint speed mean (rad/s) | 0.439 | 0.454 | +0.016 |
| inter-arm min distance (m) | 0.0965 | 0.0901 | −0.006 |

The right arm tracks its target *better* under C.

---

## 3. What was built

All pure-torch modules live in `teacher_compat/` rather than `training/`, because `import isaaclab`
fails without a live `SimulationApp` — anything needing an offline unit test has to stay clear of it.

| path | lines | purpose |
|---|---|---|
| `src/isaac_so_arm101/teacher_compat/contract.py` | 304 | P0.1 left-arm authority contract: obs layout, action split, §16.4 inversion, `check_left_provenance` |
| `.../left_arm_sources.py` | 475 | Conditions A–E and R |
| `.../dropout.py` | 85 | Two-state Markov correlated dropout |
| `.../left_state_stats.py` | 113 | Read-only joint-limit/occupancy statistics |
| `.../tests/` (5 files) | 848 | 85 tests, all passing |
| `scripts/rsl_rl/eval_frozen_teacher_compat.py` | 787 | The P0.2 harness |
| `training/mdp/dual_piper_teacher_obs.py` | +53 | `force_visible` and bursty dropout, **both default-OFF** |

Results: `p02_results/` — 54 CSVs, 4 analysis scripts, 4 summary text files.

**Run tests with `env -u PYTHONPATH`** — ROS's PYTHONPATH breaks pytest.

`test_oracle_mode.py` enforces by AST scan that the evaluation-only controls default to OFF, appear
in no `training/` config, and that the oracle guard may only assign `visible`. All three guard
classes were mutation-tested.

---

## 4. Caveats and defects found

1. **No OSCBF in this loop.** The harness is Isaac Lab (`JointPositionAction` → PD → articulation).
   The dual-arm CBF QP lives in `oscbf/dual_arm/dual_policy_deploy.py` and is deployment code that
   does not execute here. "Filter intervention fraction" and "barrier activation fraction" have no
   referent in these runs and are **not** reported; right-arm position-tracking deflection is the
   sim analogue.
2. **Harness defect, found and fixed:** clearance was read from the *post-spoof* observation, so the
   archived `Eclear` and `Eall` rows report A's spoofed clearance rather than C's physical value.
   Error and success are computed from physics and are unaffected; the A-vs-C physical table comes
   from the unspoofed base run. Fixed; those two archived rows predate the fix.
3. **Control-guard scoping:** the harness's baseline sanity check was rejecting the bursty-dropout
   runs because condition A degrades *by design* there. Now strict only at training conditions, with
   an unconditional catastrophic floor (>10 cm) that still catches checkpoint and obs-ordering faults.
4. **B2/B3, the spoof conditions and E are diagnostics, never architectures.** All hand v3 an
   observation that contradicts reality; B2/B3 and the spoofs violate the P0.1 contract by
   construction.
5. **ORACLE_ESTIMATE is itself mildly off-distribution** in the staleness channel (pinned at 0). The
   bias runs toward the teacher looking good, so it cannot manufacture a false rejection, but it
   could mask a real one.
6. **Everything is uncommitted.** Repo git HEAD `4a6a3f96f` plus the files in §3.

---

## 5. Open decisions — yours, not mine

1. **Does the P0.2 gate pass or fail?** The stated criterion fails; the mechanism evidence says the
   criterion was measuring the wrong thing. STRATEGY §7.2 and §20.4 currently encode the literal
   reading. Neither has been edited.
2. **Does §4.4 move onto the critical path?** The evidence says v3's saturated-action posture is
   what makes clamp-legal search out-of-distribution. If so, retraining once — fixing the action
   space and the arm-authority split together — becomes more attractive than building around it
   (STRATEGY Architecture E).
3. **Is a constrained Architecture B worth specifying?** A search policy confined to v3's occupied
   region would work, but it has one usable DOF and lives outside the 0.9 deployment envelope. Not
   designed or implemented.
4. **Still unrun:** conditions B (bounded perturbation) and D (OU random search) at full scale; the
   fourth 2×2 cell (in-distribution state + native slot, uninformative because E saturates); P0.3
   through P0.7.

---

## 6. Reproducing any of it

```bash
cd /mnt/data/isaac_so_arm101
env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/eval_frozen_teacher_compat.py \
    --task Isaac-Dual-Piper-Teacher-Reach-Play-v0 --num_envs 128 --episodes 3 --seed 0 \
    --conditions A C --sweep_amp_list 0.15 --oracle_estimate --out results.csv
```

~95 s per run. Add `--log_left_state`, `--log_right_track`, `--shadow_left_last_action {native,
native_shuffled}`, `--spoof_obs_groups <groups>`, `--burst_visible_steps/--burst_occluded_steps`,
or `--conditions A E` / `A R` for the diagnostics. Omit `--oracle_estimate` for REAL_ESTIMATE.

Analysis: `p02_results/analyse.py`, `analyse_B_mechanism.py`, `analyse_leftstate.py`,
`analyse_E_discriminator.py`.
