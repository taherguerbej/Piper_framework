# STEP88 — State reload after Session 4; and: can the STEP85 research actually help us? Yes, in three tiers, the first of which costs two driver branches and ~10 min of GPU

**2026-09-15, `dev/hw-mainset`, HEAD `62c772abd`, nothing committed. Trigger: operator asked for "a hand-off for what happened, and
whether the research can help". No GPU cell run, no file under `p3_results/` touched, no launcher command beyond `status`.**

## 0. Verdict, one paragraph

Nothing has moved since STEP87: the machine is idle, the vfwindow root has `wd1_wt0` seeds 0 and 2 complete and seed 1 not started, and
`next` resolves to `wd1_wt0_seed1`. The research in STEP85 and the fork's review of it CAN help, but not by tuning PPO. Its one
transferable lesson is structural: every working learned viewpoint policy either observes the occluder directly, or starts from
demonstrations, or both. Our actor observes neither (17 target-centric numbers, 4 frames, no occluder field). That lesson turns into
work at three costs: (1) two scripted drivers on the validation pool that test whether the deployable occluder cue and the deployable
vf_hat history carry any recoverable direction at all (hours, CPU edits + minutes of GPU); (2) one privileged-actor training run that
tests whether the OBSERVATION is the bottleneck at all (one 3.5 h session); (3) Phase D′ with `occ_sector` in the observation, a
heading-native action distribution and longer memory — only if (1) passes. What the literature cannot help with is the contract ceiling
(26–37 % of scenes never reach a clear view in the 10 s / 14 cm budget) and the stop layer; those are budget and gate questions.

## 1. What happened (this session)

| check | result |
|---|---|
| processes | no Isaac / `train_ap` / launcher; only VS Code language servers in the venv |
| machine | MemAvailable 10.1 GB, GPU 0.6 / 8.2 GB |
| launcher `status` on `grid_e0_vfwindow_20260914` | plan pinned at `62c772abd`; `wd1_wt0 seed0 COMPLETE, seed1 NOT_STARTED, seed2 COMPLETE`; all other configs NOT_STARTED; **next = `wd1_wt0_seed1`** |
| `run.lock` (0 bytes, 20:47 yesterday) | harmless — it is an `fcntl.flock` file, presence does not block (`ap_phase_d_grid.py:273`) |
| `session_result.json` in the root | from Session 3's wrapper (finished 19:54 on 09-14); Session 4 used the plain launcher, so no result file for seed 0 — its record is STEP87 |
| git | untracked: STEP82–87 handoffs, the webview handoff, `phased_vfhat_gradient_readability.py`, `scripts/hw/fix_nvidia_uvm.sh`; modified: the project state file, fork `dual_config.py` (weighted P objective, from the shelved coupled executor v1 of 09-12) |
| fork untracked `ap_coupled.py`, `ap_isaac_bridge.py`, `ap_execution_v1.json`, `artifacts/` | the shelved Phase E coupled executor (`HANDOFF_AP_COUPLED_EXECUTION_v1_shelved_2026-09-12.md`); untouched, consistent with "Phase E deferred" |

Recap of the AP result to date (all descriptive, no validation number exists): four trained `wd1_wt0` policies, four unrelated heading
rules (claimed-mode headings +5° / +72° / +40° / +150°), correct-stop 0.354–0.373, all inside one ±2.9 pp A/A band, at the level of
the random-direction comparator (0.341) and below the blind circle (0.388). STEP85 measured why on the stored comparator cells: the
only direction-bearing signal in the actor's observation is the `vf_hat` history, whose per-step change is 7.4× the true-vf change,
and a 30-step gradient on it points within 45° of the truth on 0.27 of rows (random = 90° median).

## 2. What the research says, reduced to what is usable here

Two sources: HANDOFF_STEP85 §3 (nine works, Cheng 2018 read in full, others abstracts/summaries) and the fork's
`REVIEW_AP_plateau_diagnosis_and_related_work_2026-09-14.md` (six works, plus a checkpoint probe). Stripped of what does not transfer:

| lesson | where it comes from | what it means for us |
|---|---|---|
| **L1. The actor must see the occluder, not just the target.** | Cheng 2018 (eye actor on a 64-D CNN embedding of the full frame; learned 71.0 % vs random 55.7 %); Observe-Then-Act (16³ voxel grid, occluders in it, 76 % vs 4 %); Radmard 2018 (explicit occluder-boundary map for occlusion-clearing motions) | our 17-D observation has no occluder field. The project already computes one deployable candidate, `occ_sector` (8 sectors of occluding pixels around the estimate, logged by the adapter under `vf_hat_diag`). STEP53 excluded it from the obs with the clause "revisit if direction-starved". STEP81/85/87 are that showing. |
| **L2. A visibility reward on top of an occluder-blind observation does not produce the behaviour.** | Cheng 2018 Table 1, `cam-active-abstr-aux` 68.4 % (auxiliary visibility reward did NOT help) | this is our grid: w_dense ∈ {0,1,5} on the same blind observation. The remaining 15 policies are predicted to land in the same band. Halting is defensible on the literature as well as on §1a. |
| **L3. On-policy PPO with a short frame window is the configuration others could not make learn active perception.** | APPLE (could not get REINFORCE/PPO to learn; transformer over history + off-policy); Learning to Look Around (recurrent policy) | 4 frames = 133 ms = 1.9 mm of arc. The memory driver needs 30 steps (1 s) to read a gradient even on TRUE vf. Any D′ needs memory ≥ the driver's window (strided stack or `ActorCriticRecurrent`). |
| **L4. Exploration must live in heading space.** | GAC (ICLR 2026): unit direction + concentration | normalise-raw maps `a/‖a‖`; the entropy bonus acts on raw σ while ‖μ‖ grows to 1.5–3.5, so heading noise shrinks to 1–7° at zero entropy cost (STEP85 §1c, STEP87 §4). The fork review's probe shows seed 2 kept 24.5° spread and still plateaued — so this is NOT the primary cause, but it must be fixed before any D′ or the next grid is uninterpretable. |
| **L5. Qualify a teacher for learnability, not only for success.** | Student-Informed Teacher Training (ICLR 2025); AAWR's distillation failure (an expert that knows the target does not demonstrate scanning) | our privileged rows (D4 memory, oracle, planner) drive on TRUE vf. Before distilling any of them into the deployable observation, check that their heading is predictable from o⁻ history. STEP85's 0.27 figure says the memory driver's heading is not. A DAgger existence test is cheaper than a D′ grid. |
| **L6. Demonstrations + privileged advantage beat RL from scratch on real active perception.** | AAWR (NeurIPS 2025, code public); Privileged Sensing Scaffolds (ICLR 2024) | the route if D′ from scratch also fails: advantage-weighted regression from qualified driver trajectories, critic on privileged inputs. Larger build (weeks); not before tiers 1–2. |
| **L7. Occlusion avoidance can live in the executor instead of the policy.** | occlusion-responsive tracking (2311.03029); visibility + safety CBFs (2411.01321) | a scripted alternative on the OSC/CBF side. Same information problem: the CBF needs an occluder estimate too. Deferred with Phase E. |

Not transferable: the papers' success rates (different tasks, budgets, action spaces); AAWR's 6-D actions vs our 2-D tangent; Dreamer/
Scaffolder as a replacement stack (too large for this line).

## 3. How the help is realised, by cost

### Tier 1 — scripted controls, validation pool, paired Tango (hours of CPU work, ≈ 10–15 min GPU). Answers "is there ANY recoverable direction in the deployable signals?"

Both are new driver branches in `ap1_osc.py` (checked this session: `--driver` choices are circle/spiral/cue/cue_neg/memory/oracle/planner/random/policy; there is no `occmap` driver; the memory driver reads `LOG["vf"]`, i.e. TRUE vf, at line ~905). Each edit ⇒ the no-op gate (`stage0_noop_gate.py` vs `ap31/radial/bitid_default_seed12345`) per rule 4.2.

- **(i) `--driver occmap`** (L1, from Radmard / OTA): heading = the sector opposite the occluding mass in the adapter's `occ_sector`
  (8-D), emitted only when 5–20 occluding pixels are found (STEP53's gated map: 0.73 same-sector / 0.92 neighbour), else hold the
  circle heading. Deployable. Needs a `vf_hat_diag` student spec (it aborts without one, as `--log-obs-v1` does).
- **(ii) `--driver memory --mem-source vf_hat`** (L3/L5): the memory driver fed `ada.last_vf_hat` instead of `LOG["vf"]`. The
  deployable D4, never run (STEP58 qualification: every "deployable" row so far drove on privileged vf). STEP85 predicts it lands
  near circle/random.
- Cells: 2 drivers × 3 validation seeds (22345–7) × 128 envs, vs the existing validation circle rows (52/57/52). Paired per scene,
  ±2.9 pp band. **Decision rule (pre-register before running):** (i) beats circle by > one band on ≥ 2 of 3 seeds ⇒ the cue carries
  direction ⇒ Tier 3 is licensed. Neither beats circle ⇒ no function of the current adapter outputs will, and the lever moves to the
  image (small CNN on the student's red mask + depth) or the executor (L7).

### Tier 2 — the privileged-actor ablation (one 3.5 h training session; the fork review's item 3). Answers "is the OBSERVATION the bottleneck, or the action/reward/optimiser?"

Same PPO, same env, same action mapping, same reward, same 2000 iterations; the ACTOR additionally receives the true occluder geometry
(leaf centre bearing/range relative to the camera, or the true `occ_sector` from the label generator) and the true vf. If this actor
also plateaus at 0.37 the observation is not the (only) problem and Tier 3 would be wasted; if it clears the circle by more than a band,
§1a is confirmed by construction. This is a diagnostic policy, never a candidate (privileged). It needs an obs-spec variant + a
`train_ap.py` flag; the pinned grid root is not touched (new root, its own plan).

### Tier 3 — Phase D′ (pre-registered only if Tier 1 (i) passes; ≈ 3 seeds × 3.5 h)

`occ_sector / n_fp_hat` (8-D) + `occ_n / n_fp_hat` (1-D) into the actor observation (L1); memory ≥ 1 s (strided stack or recurrent, L3);
heading parametrised as angle + additive noise or GAC direction + concentration (L4); γ 0.995 or undiscounted terminal. Same comparators,
same statistic, same G1. Cheaper existence test first: DAgger from the `occmap` driver (the Tier 1 winner) into o⁻ (L5) — if imitation
cannot reproduce the driver's heading from the deployable observation, the information is not there and PPO will not find it.

### Tier 4 — AAWR-style advantage-weighted regression from qualified driver trajectories (L6). Weeks. Only after Tier 3 fails or stalls.

## 4. What the literature does NOT fix (keep separate, as STEP82 §6 has them)

- **The budget ceiling** (STEP82 §1b): 26–37 % of k1_mixed scenes never reach a true-clear view in 300 decisions even for the oracle;
  the best measured driver is +7.6 pp over circle. A perfect driver is bounded well below 0.65 on this contract. Contract v2 (horizon
  ×2 / amplitude ×2, paired) is a separate pre-registration.
- **The stop layer**: 15 % of scenes reach a clear view and the stop never fires (student claims on 30–40 % of clear decisions, the
  1.036 upper gate rejects 22–30 % of well-localised true-clear estimates). Needs a deployable discriminator; true CLEAR is privileged.
- **Fixation vs acquisition** (fork review §2): zero action is not a camera HOLD; a bounded left-camera HOLD is a new action contract.

## 5. Recommendation and the operator's decision

The frozen plan says `next` → `wd1_wt0_seed1` (3.5 h), then commit the §6.1 readout, then `validate wd1_wt0`. STEP85's recommendation
stands and this step sharpens it: the validation is worth having (it is the pre-registered, three-seed answer to the question Phase B
asked), the remaining 15 policies are not (L2). Proposed order after seed 1 + validate:

1. Record the halt in PHASE_B §8 as an adaptive decision on STEP85 §1a + L2 (optionally keep `wd0_wt0` as the sparse control, 9 h).
2. Tier 1 (both drivers), pre-registered decision rule, validation pool only.
3. Tier 2 in parallel with Tier 1 (one GPU session; independent of Tier 1's outcome).
4. Tier 3 only if Tier 1 (i) passes; DAgger existence test before the D′ grid.

Hand-back line for the next GPU session (unchanged from STEP87 §5; I will not launch it):
`cd /mnt/data/isaac_so_arm101 && env -u PYTHONPATH .venv/bin/python -u /mnt/data/oscbf-piper-fork/tools/ap_phase_d_grid.py next --root p3_results/phaseD/grid_e0_vfwindow_20260914 --execute`
then `ap_phase_d_health.py <root>/wd1_wt0_seed1 --out <root>/health_seed1.json` when the stage log ends `COMPLETE`.

What I can build on CPU while seed 1 trains, if the operator says so: the two Tier 1 driver branches + their no-op gate, the Tier 1
pre-registration, and the §6.1 readout commit. Nothing of that runs on the GPU.

## 6. Retractions / corrections

None of my own. One correction to a framing in STEP85 §1c, prompted by the fork review's probe: "exploration collapse" is NOT a
cause of the plateau (seed 2 kept a 24.5° 90th-percentile heading spread at model_1600 and plateaued identically); L4 is a
pre-condition for interpreting any FUTURE grid, not an explanation of this one.

## 7. Files

This handoff; `PROJECT_STATE_AP_2026-09-13.md` (STEP88 line + next action). No code, no results, no launcher state changed.
Evidence read: HANDOFF_STEP85, HANDOFF_STEP87, `oscbf-piper-fork/REVIEW_AP_plateau_diagnosis_and_related_work_2026-09-14.md`,
`ap1_osc.py` driver choices (line 144) and memory feed (~905), `rl_ap_obs_spec_v1.py` (OBS_DIM 17, FRAME_STACK 4),
`ap_phase_d_grid.py` lock (line 273).
