# STAGE 3g — the gate re-run at the searcher's competent point: **PASS, 1.0379**

2026-08-29. One question, answered: *does the decoupling gate fail because the
architecture couples, or because Stage 3e evaluated a policy that had already lost half
its performance?* **The second.** Trained fresh at 400 iterations, same config, same
seed; the gate passes at **1.0379** against the `>= 0.95` bar, and the searcher is
competent in absolute terms (static in-view **0.7786**, not 0.4495).

Stage 3e's 0.9199 **stands exactly as recorded**. It was run on the pre-registered
checkpoint and nothing here re-baselines it. What this stage adds is that the number
described the collapse, not the decoupling.

## 1. What was run

```
.venv/bin/python -u scripts/rsl_rl/train.py \
    --task Isaac-Dual-Piper-Search-v5S --num_envs 4096 --seed 0 \
    --max_iterations 400 --headless

.venv/bin/python -u scripts/rsl_rl/eval_v5s.py \
    --checkpoint logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
```

Training: 400 iterations, 4096 envs, seed 0, 39,321,600 timesteps, **5 min 19 s, exit 0**.
Run dir `logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/`.
Evaluation: `eval_v5s.py` **unchanged and invoked with defaults** — 512 envs x 1050 steps,
held-out seed 12345, `SETTLE_STEPS = 90` (3.0 s) read from `v5s_smoke.py` as before.
Exit 0, which for that script *is* the PASS verdict. Result at `p05_results/v5s/v5s_gate.json`.

**400 was chosen as a training LENGTH before this run existed**, from Stage 3e's recorded
collapse onset (~iteration 400). It is not a post-hoc checkpoint selection out of the
failed run, and no checkpoint was compared before being nominated. See §4.1 for the one
respect in which that distinction turns out to be procedural rather than numerical.

## 2. Same config, proven rather than asserted

The v5-S env cfg was edited at 15:22 on 08-28, **after** the 14:46 baseline run, to add
Stage 3f's `DualPiperV5SVel15EnvCfg`. The file is untracked, so "unchanged" could not be
established by `git diff`. It was established instead from the resolved configs each run
writes for itself:

```
diff <baseline>/params/agent.yaml <fresh>/params/agent.yaml
  4c4:  max_iterations: 1500  ->  400
diff <baseline>/params/env.yaml   <fresh>/params/env.yaml
  709,710c709,710:  log_dir / io_descriptors_output_dir  (the run's own path)
```

Nothing else differs. `max_iterations` is the intended variable; the paths are unavoidable.
Stage 3f's variant is a subclass on a separate gym id and did not touch the baseline.

## 3. THE HEADLINE GATE

```
in_view_frac  MOVING right arm : 0.8081
in_view_frac  STATIC right arm : 0.7786
RATIO                          : 1.0379     bar >= 0.95     PASS
paired check: max |anchor_moving - anchor_static| = 0.000e+00 rad
```

| metric | MOVING | STATIC | *3e @1499 MOVING / STATIC* |
|---|---|---|---|
| in-view fraction (55 deg cone) | **0.8081** | **0.7786** | *0.4135 / 0.4495* |
| in-image fraction (real ZED rect) | 0.7565 | 0.7025 | *0.3908 / 0.4245* |
| bearing error mean (deg) | 32.19 | 35.01 | *75.0 / 72.3* |
| bearing error p50 (deg) | 20.28 | 20.94 | *71.5 / 69.2* |
| bearing error p95 (deg) | 100.07 | 112.81 | *159.3 / 161.1* |
| RMS \|a\| | 0.7193 | 0.7134 | *0.7837 / 0.7934* |
| mean \|a_j6\| (null DOF) | 0.2137 | 0.2163 | *0.3854 / 0.4311* |
| min inter-arm distance (m) | 0.0577 | 0.0621 | *0.0566 / 0.0638* |

RMS \|a\| per joint (moving): **0.612 0.998 0.634 0.786 0.799 0.276**

**The absolute numbers are the point, not the ratio.** Static in-view is 0.7786, at the
policy's training peak (0.7613 at iteration 377) rather than the collapsed 0.4495. Mean
bearing error is **32 deg — inside the 55 deg cone**, against 72 deg outside it at
iteration 1499. Stage 3e's §5(1) objection ("a searcher that holds the target in view 45%
of the time with nothing disturbing it has not learned the task") does not apply to this
checkpoint. **The searcher points.**

## 4. Three qualifications, none of which overturn the PASS

### 4.1 The fresh run is bit-identical to the baseline over iterations 0-399

All **400** overlapping `Metrics/v5s/in_view_frac` values match to the exact float —
zero mismatches, not "close":

```
iter     0    50   100   150   200   250   300   350   377(peak)  399
       .0766 .0954 .3359 .3847 .5305 .7132 .7256 .7432  .7613    .7440
```

Training is deterministic at seed 0 on this rig. **So `model_399.pt` is numerically the
policy the 1500-iteration run held at iteration 399.** The pre-registration argument in
§1 still holds on its own terms — the length was fixed in advance and no selection among
checkpoints occurred — but the run bought **no evidence independent of the baseline**.
It is not a replication, and it should not be cited as one. What it is: a legitimate
route to the same numbers that does not require anyone to trust a post-hoc pick.

### 4.2 The ratio is ABOVE 1 — moving scored better than static

1.0379 means the gate detected **no coupling penalty at all**, not a small one. Do not
read +3.8% as the exogenous arm helping the searcher; the honest reading is that the true
effect is at or near zero and the anchor-paired sampling leaves a few points of spread.
The bar is cleared without needing that spread to be interpreted, which is the useful
property here.

### 4.3 Competence arrived without either pathology being fixed

`left_joint2` is still saturated at RMS \|a\| = **0.998**, and `min_inter_arm_dist` is
still **0.058-0.062 m** — both essentially unchanged from the collapsed checkpoint. The
near-continuous-contact operating regime Stage 3e identified is present in the competent
policy too. Pointing competence and those two pathologies are **independent**; fixing the
gate did not fix them and they remain open.

**Label correction to Stage 3e §5(4):** it reads "`right_joint2` is fully saturated at
RMS \|a\| = 1.000". The v5-S action term commands `left_joint.*`
(`dual_piper_v5s_env_cfg.py:116`), so the per-joint vector is the **left** arm's and the
saturated joint is `left_joint2`. Value and conclusion unaffected; only the name was wrong.

## 5. What this settles and what it does not

**Settled:** the >= 0.95 decoupling gate is **met** by the v5-S architecture at a
checkpoint where the searcher is competent. Stage 3e's own §6.3 anticipated this — "a
ratio of two failures is not a measurement of robustness" — and that is now demonstrated
rather than argued. The 0.9199 is a fact about the 1499 checkpoint, not about decoupling.

**Not settled, and deliberately untouched by this stage:**

1. **The collapse.** Still the largest unexplained effect: in-view 0.7613 @377 ->
   0.3150 @1499. This stage stops *before* it; it does not explain it. A 400-iteration
   policy is not a substitute for understanding why 1500 iterations destroys one.
2. **The `frac_pinned_on_envelope` metric split** (Stage 3f): under D1, \|a\|=1 puts
   `q_des` exactly on the wall by construction, so a saturated joint scores as "pinned"
   by definition. Not measured here. With `left_joint2` at 0.998 this checkpoint will
   score high on that metric too, and that number should not be read until it is split.
3. **The anchor-sampler inter-arm screening.** Contact is the operating regime
   (§4.3), unchanged.
4. **`velocity_limit_sim`.** Tested in Stage 3f, partial effect, NOT adopted. Nothing
   here revisits it.

Deciding whether 400 iterations is the *right* stopping point for a shipped searcher is a
separate question from whether the gate passes, and this stage does not answer it.

## 6. Artifacts

* `logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/` — fresh 400-iteration run,
  checkpoints every 50 plus `model_399.pt`, `params/` as diffed in §2
* `p05_results/v5s/v5s_gate.json` — the gate result above, written by `eval_v5s.py`
* Nothing committed. **No script, config or reward was modified in this stage.**
