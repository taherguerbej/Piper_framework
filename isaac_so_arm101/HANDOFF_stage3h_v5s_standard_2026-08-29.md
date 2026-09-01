# STAGE 3h — v5-S standard checkpoint adopted; four open items filed

2026-08-29. **Bookkeeping only.** No training was run, no diagnosis was performed, no
reward, action space or env config was changed. This stage records a decision already
justified by Stage 3g and files what remains open so it is not silently re-discovered.

## 1. ADOPTED: the 400-iteration searcher is the standard v5-S

```
checkpoint : logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
task id    : Isaac-Dual-Piper-Search-v5S-standard
train      : --task Isaac-Dual-Piper-Search-v5S-standard --num_envs 4096 --seed 0 --headless
evaluate   : scripts/rsl_rl/eval_v5s.py --checkpoint <the above>      (defaults unchanged)
```

Three touchpoints, mirroring how Stage 1g adopted the v5-R reacher:

| where | what |
|---|---|
| `training/agents/rsl_rl_ppo_cfg.py` | `DualPiperV5SStandardPPORunnerCfg` — `max_iterations = 400`, everything else inherited verbatim |
| `training/__init__.py` | `Isaac-Dual-Piper-Search-v5S-standard` — the **unchanged** Stage 3 env cfg + the standard runner cfg |
| `training/dual_piper_v5s_env_cfg.py` | `V5S_STANDARD_CHECKPOINT`, `V5S_STANDARD_MAX_ITERATIONS`, and the evidence + open items in the `#:` block above them |

The stage-numbered id `Isaac-Dual-Piper-Search-v5S` keeps `max_iterations = 1500`, so
Stage 3e stays reproducible exactly as recorded. New work should use the standard id.

**The adoption is reproducible, not merely archived.** Training is bit-deterministic at
seed 0 on this rig (Stage 3g: all 400 overlapping `Metrics/v5s/in_view_frac` values
identical to the 1500-iteration run), so a fresh standard run reproduces `model_399.pt`.
That is why the checkpoint may be regenerated rather than treated as irreplaceable.

Evidence, unchanged from Stage 3g (held-out seed 12345, 512 envs x 1050 steps, 3.0 s settle):

```
gate = in_view_frac(moving) / in_view_frac(static)      bar >= 0.95
    @399    0.8081 / 0.7786 = 1.0379   PASS
    @1499   0.4135 / 0.4495 = 0.9199   FAIL     (Stage 3e, the collapsed checkpoint)
static in_view_frac   @399 0.7786   vs   @1499 0.4495
bearing error mean    @399 35.0 deg vs   @1499 72.3 deg
```

## 2. Where this analogy to v5-R is NOT exact — worth knowing before reusing the pattern

Two differences, both deliberate:

1. **v5-R's standard was a CONFIG; v5-S's is a TRAINING LENGTH.** Stage 1g adopted
   `|a_j5| <= 0.7`, a reward change, so its standard lived in an env-cfg alias
   (`DualPiperV5RStandardEnvCfg = DualPiperV5RJ5ClipEnvCfg`). v5-S's env cfg is the Stage 3
   baseline **unchanged** — what makes the standard standard is stopping at 400. That
   variable lives in the runner cfg, so the standard is pinned there instead. Pointing the
   standard id at the stage runner cfg (as v5-R did) would have re-introduced the 1500 that
   the adoption exists to avoid.
2. **This repo had no checkpoint registry, and this stage does not invent one.**
   `V5S_STANDARD_CHECKPOINT` is a documented constant beside the config that produced it,
   in the style of the existing checkpoint-path defaults in `scripts/analysis/` and
   `scripts/vision/`. Nothing imports it yet; it is a pointer for humans and for the next
   script that needs one.

Likewise, there is **no single file where v5-R's known open items were recorded** — this
project records open items as sections inside the relevant stage handoff
(`HANDOFF_stage1f...md` §"OPEN ITEM RAISED, NOT RESOLVED", `HANDOFF_stage2...md` §8) and
keeps adoption evidence in the `#:` block above the standard symbol. §3 below follows that
convention, with a short copy in the cfg block so a reader of the config sees the caveats
without a second file.

## 3. KNOWN OPEN ITEMS — all four DEFERRED, none blocking the adoption

### 3.1 `left_joint2` saturation — RMS |a| ~ 0.998
Same pathology class as v5-R's `j5`, which Stage 1g solved with an action clip rather than
by pricing it in the reward. Present in the standard checkpoint and in the collapsed one
alike, so it is not a symptom of the training length. **Not fixed, not blocking:** the gate
passes with it present, and the v5-R precedent shows the fix is cheap when it is wanted.
(Stage 3e's §5(4) named this joint `right_joint2`; the v5-S action term commands
`left_joint.*` — `dual_piper_v5s_env_cfg.py:116` — so the joint is `left_joint2`. Correction
of a label only; the measurement and the conclusion stand.)

### 3.2 Continuous near-contact operating regime — `min_inter_arm_dist` ~ 0.06 m
0.0577 m moving / 0.0621 m static, below the 0.12 m penalty threshold and near the 0.05 m
interpenetration point, essentially unchanged across every v5-S run measured. Contact is
the operating regime here, not a tail event. **The anchor-sampler inter-arm screening
remains the candidate fix and is still not done.** Stage 3f established that the actuator
limit does not substitute for it (`inter_arm_min_dist` 0.0584 vs 0.0585 — identical with
`velocity_limit_sim` at 0.15 and at 1.5).

### 3.3 The `frac_pinned_on_envelope` metric split — not applied to these numbers
Stage 3f's finding: under D1, `|a| = 1` puts `q_des` EXACTLY on the envelope wall by
construction, so a joint saturated at `|a| ~ 0.99` scores as "pinned" by definition rather
than by physical violation. `eval_v5r.py` documents the same conflation for its metric 7
and added a tolerance split. **That split has not been applied to the standard checkpoint.**
With `left_joint2` at 0.998 (§3.1) this checkpoint will score high on the unsplit metric
too, and that number should not be read — in either direction — until it is split. The
alarming Stage 3e comparison ("0.85 pinned, worse than `traj_v5`'s 0.777") is probably an
artefact of exactly this, since `traj_v5` was a recorded trajectory with no such artefact.

### 3.4 The training collapse — a STABILITY question, not a defect in what is being shipped
`Metrics/v5s/in_view_frac` peaked at **0.7613 at iteration 377** and fell to **0.3150 by
iteration 1499** (-58.6%); reward peaked at 52.6 @543 and finished at 13.7. Untouched
suspects, from Stage 3f: entropy coefficient, action-noise std decaying 1.00 -> 0.30, value
drift. Nothing here investigates it.

**This one is different in kind from §3.1-§3.3 and should be read differently.** It is
**not a property of the checkpoint being shipped** — `model_399.pt` is taken from before
the onset, and Stage 3g measured it competent on a held-out seed. It is a property of the
**training setup**, and it is therefore latent rather than resolved:

> **Understand the collapse before training any future policy this way.** Specifically:
> before the searcher is fine-tuned or resumed for any further iterations, and before this
> training setup is reused as the template for a later module. A setup that destroys half
> its performance if run to its own configured length is not yet understood, and adopting a
> checkpoint from before the onset manages the symptom without removing the risk.

Filed deliberately as the largest unexplained effect in Stage 3, and deliberately NOT
treated as a reason to withhold adoption: the gate question and the stability question are
separate, and Stage 3g answered the first.

## 4. Verification

`py_compile` clean on all three edited modules. The registration was then resolved under a
live `SimulationApp` (`scratchpad/verify_3h.py` — imports the package, resolves both entry
points, **trains nothing and steps nothing**):

```
[3h] registered ids containing v5S:
      Isaac-Dual-Piper-Search-Play-v5S
      Isaac-Dual-Piper-Search-v5S
      Isaac-Dual-Piper-Search-v5S-standard
      Isaac-Dual-Piper-Search-v5S-vel15
[3h] env cfg   : DualPiperV5SEnvCfg          <- the unchanged baseline
[3h] runner cfg: DualPiperV5SStandardPPORunnerCfg
[3h] max_iterations = 400   experiment_name = dual_piper_search_v5s   clip_actions = 1.0
[3h] historical id max_iterations = 1500  (unchanged)

  [PASS] standard max_iterations == 400
  [PASS] constant matches runner cfg          (V5S_STANDARD_MAX_ITERATIONS)
  [PASS] historical id still 1500             (Stage 3e stays reproducible)
  [PASS] env cfg class is the UNCHANGED baseline
  [PASS] checkpoint file exists               (V5S_STANDARD_CHECKPOINT)
  [PASS] optimiser inherited verbatim         (num_steps_per_env, clip_actions, experiment_name)
[3h] ALL CHECKS PASS
```

The registration is verified to RESOLVE. It has not been verified to TRAIN — that would be
a training run, which this stage's brief excludes. The risk is low (the env cfg is the one
Stage 3g trained, and only `max_iterations` differs) but it is not zero and is stated here
rather than implied.

## 5. Artifacts and scope

* Edited: `training/agents/rsl_rl_ppo_cfg.py`, `training/__init__.py`,
  `training/dual_piper_v5s_env_cfg.py` — **additive only**; no existing class, weight,
  reward, action space or registration was modified.
* The shipped checkpoint and its run directory are unchanged from Stage 3g.
* Nothing committed.
* **NOT done, by instruction:** any investigation of the collapse (§3.4), the metric split
  (§3.3), the anchor-sampler screening (§3.2), or the `left_joint2` clip (§3.1).
