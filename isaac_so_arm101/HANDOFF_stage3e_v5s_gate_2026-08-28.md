# STAGE 3e — smoke PASS, full run COMPLETE, **GATE FAILS: 0.9199 vs the >= 0.95 bar**

2026-08-28. All five items executed. The gate has its first number and it does not pass.
**A second, larger problem sits behind it: the policy is weak in absolute terms and the run
collapsed after ~iteration 400.** The ratio understates how bad that is, because it is a
ratio — both of its conditions are equally poor.

## 1. Smoke test — PASS (item 1, 2)

`left a=0` retired as a criterion, kept as a labelled informational row. Reason recorded in
the script: under D1, `a = 0` is the CENTRE of the 0.9 envelope, not "hold", so it drives
the left arm across the envelope at 0.15 rad/s for the whole window — a collision
stress-test, not a static control — and the real gate never produces it (both rollouts are
driven by the trained searcher from matched random starts under `reseed()`).

The MOVING reference now also holds the left arm, so it differs from the pass/fail
condition in exactly one variable: `set_motion(True/False)`.

```
condition                                 settled med      p95   >10mrad   effort
PASS/FAIL  STATIC left a=q_norm (hold)       2.86e-04 4.72e-03     0.016   0.0078
reference  MOVING left a=q_norm (hold)       4.53e-01 5.89e-01     1.000   0.0345
[info]     STATIC left a=0 (sweep)           3.41e-03 1.76e-01     0.297   0.0132
```

`max |dq_cmd| = 0.000e+00` on both static rows. Static motion is **0.1% of the moving
arm's at the median, 0.8% at p95** — clean separation. **CHECK 1 unchanged and still PASS**
(theta recovered to <0.01 deg at all nine bearings, the two independent cone geometries
agree to 3.1e-06, in-view set is a superlevel set of the reward).

## 2. Full run — COMPLETE (item 3)

4096 envs, 1500 iterations, ONE seed (0), corrected 3 s window throughout. 21 minutes,
exit 0. `logs/rsl_rl/dual_piper_search_v5s/2026-08-28_14-46-16/model_1499.pt`.

## 3. `eval_v5s.py` — BUILT (item 4)

`SETTLE_STEPS` has ONE definition site, in `v5s_smoke.py`. `eval_v5s.py` reads it from that
file's **source with `ast`** rather than by `import`, because `v5s_smoke.py` launches Isaac
and parses argv at module level — importing it would re-launch the app and eat the
evaluator's arguments. The read is side-effect-free and **raises if the constant is renamed
or removed; there is deliberately no fallback default**, since a silent fallback is exactly
the failure mode the shared constant exists to prevent. Verified reading 90.

Both conditions are paired three ways: `reseed()` on the exogenous term, `torch.manual_seed`
on the env stream, and the same trained policy. **Paired check asserted in the output:
`max |anchor_moving - anchor_static| = 0.000e+00 rad`** — the two conditions started from
bit-identical right-arm anchors.

## 4. THE HEADLINE GATE (item 5)

```
in_view_frac  MOVING right arm : 0.4135
in_view_frac  STATIC right arm : 0.4495
RATIO                          : 0.9199      bar >= 0.95      **FAIL**
```

512 envs x 1050 steps, seed 12345 (held out from training), measured after the 3 s settle.

| metric | MOVING | STATIC |
|---|---|---|
| in-view fraction (55 deg cone) | 0.4135 | 0.4495 |
| in-image fraction (real ZED rectangle) | 0.3908 | 0.4245 |
| bearing error mean / p50 / p95 (deg) | 75.0 / 71.5 / 159.3 | 72.3 / 69.2 / 161.1 |
| RMS \|a\| | 0.7837 | 0.7934 |
| mean \|a_j6\| (null DOF) | 0.3854 | 0.4311 |
| min inter-arm distance (m) | 0.0566 | 0.0638 |

RMS \|a\| per joint (moving): **0.835 1.000 0.723 0.690 0.872 0.479**

## 5. The bigger problem the ratio hides

**The gate is a RATIO, so it cannot tell "robust to the disturbance" from "bad in both
conditions". This run is the second.** Four things, and none of them is the 0.92:

1. **The searcher barely points.** In-view is **0.4495 even with the right arm STATIC**,
   and the mean bearing error is **72 deg** — outside the 55 deg cone on average, with a
   p95 of 161 deg (i.e. a large population facing away from the target entirely). A
   searcher that holds the target in view 45% of the time with nothing disturbing it has
   not learned the task.
2. **The run collapsed after ~iteration 400.** `in_view_frac` peaked at **0.7613 at
   iteration 377** and finished at **0.3150 — a 58.6% fall**; reward peaked at 52.6 at
   iteration 543 and finished at 13.7. The evaluated checkpoint is the pre-registered one
   (1499) and is far past the policy's best. **I have not evaluated an earlier checkpoint:
   picking one post hoc is the goalpost-moving this project's protocol exists to prevent,
   and it is a decision to take deliberately, not silently.** `model_350.pt` and
   `model_550.pt` exist if that decision is taken.
3. **`frac_pinned_on_envelope` is 0.80-0.86 for the whole run**, and
   `envelope_margin_min_rad` is persistently **-1 to -6 rad** — the LEFT (trained) arm sits
   multiple radians OUTSIDE its 0.9 soft envelope. For scale: `traj_v5`, the recorded
   trajectory that CAUSED the v3 hardware failure, was 0.777, and Stage 1g rejected the
   unconstrained v5-R reacher at 0.895. **This policy is in that same rejected regime.**
   D1 clips `q_des` into the envelope by construction, so the COMMAND cannot do this — the
   arm is being pushed out physically and is not recovering.
4. **`right_joint2` is fully saturated at RMS \|a\| = 1.000**, the same per-joint pinning
   pathology v5-R hit on j5 and spent Stages 1b-1f on.

### Leading hypothesis for (3), UNTESTED

**I may have imported a known failure mode by mirroring v5-R by ROLE rather than by
mechanism.** `dual_piper_v5s_env_cfg.py` sets `velocity_limit_sim = 0.15` on the LEFT arm
because it is the trained one, mirroring v5-R's treatment of its trained (right) arm. But
v5-R's measured finding — quoted in that same file's comment — is that **a low
`velocity_limit_sim` on an implicit actuator cannot generate the corrective velocity a
joint-limit violation needs, so the limit stops being enforced**, and it was measured as
`left_joint4` creeping 1.58 rad through its HARD limit.

In v5-R the trained arm at 0.15 was safe because nothing pushed it — the exogenous arm
rarely entered its box. **In v5-S the trained arm sweeps the shared workspace by design and
sits in near-continuous contact (`min_inter_arm_dist` ~0.058 m all run, below the 0.12 m
penalty threshold and near the 0.05 m interpenetration point), so it IS pushed, and at 0.15
it cannot recover.** That is consistent with every symptom in (3), but it is a hypothesis
and it has not been tested. The obvious test is one short run with the left actuator at 1.5
and the D2 bridge unchanged — the bridge, not the actuator, is what enforces deployment
rate legality (Stage 1g §3).

## 6. Where this leaves the stage

The gate has been run as pre-registered and it FAILED at 0.9199. Nothing here should be
re-baselined to make it pass. In rough order of expected value:

1. **Test the `velocity_limit_sim` hypothesis** (§5). If it holds, it explains the envelope
   violations, plausibly the contact, and possibly the collapse — one variable, one short
   run.
2. **The anchor-sampler inter-arm screening** — no longer merely "a tidy improvement".
   `min_inter_arm_dist` never leaves ~0.058 m, so contact is not a tail event in this
   env, it is the operating regime.
3. **Only then re-train and re-run the gate.** The 0.92 is not meaningful evidence about
   decoupling while both conditions are this poor; a ratio of two failures is not a
   measurement of robustness.

Do NOT read the 0.9199 as "nearly passed".
