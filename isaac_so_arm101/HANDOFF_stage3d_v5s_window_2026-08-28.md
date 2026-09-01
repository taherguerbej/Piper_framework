# STAGE 3d — window fix APPLIED and CORRECT. Check 2 still FAILS, on a different condition.

2026-08-28. **Stopped before the full run, per the brief's item 2**: the numbers came back
meaningfully different from Stage 3c's prediction in the primary row. The difference is
identified and it is not a surprise about the plant — it is a defect in the smoke check's
own control condition, which I wrote in Stage 3b.

## 1. The change (item 1), and nothing else

`scripts/analysis/v5s_smoke.py`: `SETTLE_STEPS` **30 -> 90** (1 s -> 3 s = 5.1 tau) and
`--static-steps` default **60 -> 150** so the measurement window is [3 s, 5 s], exactly the
window Stage 3c measured. Comments updated to cite the tau arithmetic instead of
`eval_v5r.py`'s `after_1s`. **Nothing else touched** — not the anchor sampler, not the
actuator config, not the plant, not the env, not Check 1.

## 2. The window fix WORKS — on the condition Stage 3c actually tested

Stage 3c cell C predicted median **3.26e-04**, **2.7%** of envs over 10 mrad.

| smoke condition | settled median | vs prediction | >10 mrad | pearson(drift, d_min) | effort limit |
|---|---|---|---|---|---|
| STATIC, left **held** (`a = q_norm`) | **2.86e-04** | **0.9x** | **0.0%** | +0.126 | 0.52% |
| STATIC, left `a = 0` (envelope centre) | 3.62e-03 | **11.1x** | 29.7% | **-0.385** | 2.04% |

**The `left held` row reproduces Stage 3c to within 12%, with zero envs over the bar.**
Against Stage 3b's uncorrected 9.19e-03 that is a **32x** reduction, and it confirms the
diagnosis end to end: with the right arm's command frozen and the left arm not moving, the
right arm is static to 2.9e-04 rad over 2 s.

## 3. Why the primary row differs — the control is not a control

**Stage 3c had NO cell with a MOVING left arm.** Both its cells held the left arm still:
`left_PARKED` (a fixed posture) and `left_ANCHORED` (teleported to a random anchor and
held). The smoke check's primary static row does something neither of them did.

Under D1, `a = 0` is the **centre of the 0.9 envelope**, not "hold". So `left a=0` drives
the left arm from wherever `reset_joints_by_scale(0.5, 1.5)` put it all the way to the
envelope centre, at the plant's 0.15 rad/s, **for the entire measurement window**. It is
the most aggressive uncontrolled sweep the arm can make, straight through the workspace the
right arm occupies. That is not "the right arm with everything else held"; it is a
left-arm-collision test wearing a static-condition label.

The evidence that the excess is that sweep, and contact from it:

* close-approach rate **15.6%** with the sweep vs **6.2%** with the arm held;
* per-env drift correlates with closest approach at **-0.385** under the sweep and
  **+0.126** (i.e. no relationship) when held;
* close envs drift **5.7x** the clear ones under the sweep, **1.2x** when held;
* effort saturation **2.04%** vs **0.52%** — and Stage 3c established that contact is the
  only channel that reaches the 25 N·m limit at all.

The "clear" envs still drift 10x more under the sweep (2.79e-03 vs 2.83e-04), which is
consistent rather than contradictory: `d > 0.12 m` is measured between link **origins**,
and §6 of the Stage 3b handoff records that origins understate proximity badly — at 0.05 m
between origins the links already interpenetrate. A 0.12 m origin gap is not a clearance
guarantee.

## 4. Why I did not simply re-baseline the criterion

Two reasons, and the second is the load-bearing one.

1. **The brief said to stop if the numbers differ meaningfully.** They do, 11x, in the row
   the check reports first.
2. **Changing my own pass criterion after seeing a FAIL is the goalpost-moving this
   project's discipline exists to prevent.** The `left a=0` row is a bad control and I
   wrote it, but deciding that its failure does not count is a call about what the gate
   means, and that is not mine to make silently on the far side of a failed check.

## 5. What this means for the gate, stated so the decision can be made

The headline gate is `in_view(right moving) / in_view(right static)`. **In both conditions
the left arm is driven by the trained searcher**, so a moving left arm is present in the
numerator AND the denominator, with the same anchors under `reseed()` — the paired design
already cancels part of it. Nothing in the gate ever runs the `left a=0` sweep: an untrained
arm heading for the envelope centre is a training-time transient, not an evaluation
condition.

So the question the check should be asking is whether the RIGHT arm's own machinery is
static, and the answer is now unambiguous: **yes, 2.86e-04 rad, 0.0% of envs over 10 mrad.**
What remains is the left-arm contact channel, which is the anchor-sampler inter-arm
screening the brief explicitly scopes OUT of this task.

**Three options, for the user to pick:**

* **(a) Make `left held` the criterion** and keep `left a=0` as reported context. Defensible
  — it is the condition that isolates the variable Check 2 names — but it is a criterion
  change after a failure and should be an explicit decision, which is why it is here rather
  than applied.
* **(b) Land the anchor-sampler inter-arm screening first**, then re-run unchanged. Fixes
  the real modelling gap (an episode that spawns the arms interpenetrating is one no policy
  can act on) and would tighten both rows. Larger, and the brief calls it non-blocking.
* **(c) Proceed to the full run now**, on the grounds that §5 shows the gate's denominator
  is sound and the failing row does not correspond to anything the gate evaluates.

I have no way to choose (a) vs (c) that is not just re-deciding the criterion, and (b) is
out of scope here. **Stopped.**

## 6. State

* `v5s_smoke.py` — window fix applied, Check 1 unchanged and still **PASS**.
* **Full run NOT started.** `scripts/rsl_rl/eval_v5s.py` **NOT built** — items 3-5 are
  gated on item 2 and item 2 did not pass. When it is built it must import `SETTLE_STEPS`
  from the smoke script rather than copy it.
* Raw: `p05_results/v5s/v5s_smoke.json`.
