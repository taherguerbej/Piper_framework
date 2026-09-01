# STAGE 2b — QP or physics? **PHYSICS, for the accuracy gap. QP, for convergence speed.**

Analysis only, no training. Same three targets, same `ScriptedSweepLeftArm(0.30)`, same
parametric estimate noise, `--base-sep 0.30`, 12 s/target, as Stage 2.

## 1. There was no bypass; one was added, following the existing precedent

`dual_policy_deploy.py` had no pass-through mode. `run_dual_filtered.py` already
establishes the pattern -- `--no_filter`, "parity check only - refuses to run with
`--backend real`" (`:76-77`, `:100-103`) -- so `--qp-bypass` copies it exactly:

```
--qp-bypass    DIAGNOSTIC, --backend sim ONLY: pass qdot_des straight through as
               qdot_safe, skipping the CBF/QP entirely. Refused with --backend real.
```

Three lines at the call site, guarded at parse time. Verified refusing:

```
$ ... --backend real --qp-bypass
error: --qp-bypass is --backend sim ONLY: it removes the collision and joint-limit
filter, so on hardware it is an unfiltered dual-arm collision test. Use --backend sim.
```

`--policy-kind` still defaults to `v3` and v3's path is untouched.

## 2. QP-ON vs QP-OFF

| | QP ON | QP OFF | Isaac |
|---|---|---|---|
| settled EE error, mean | **2.646 cm** | **2.649 cm** | **1.773 cm** |
| settled EE error, p95 | 3.202 cm | 3.236 cm | — |
| success_at_3cm (settled) | **0.6611** | **0.8544** | **0.9620** |
| QP alters >10% of clamp | 0.4547 | 0.0000 | n/a |
| CBF pinned (<0.01 rad) | 0.0000 | 0.0000 | 0.0015 |
| measured \|qdot\| max | 0.1470 | 0.1530 | 6.89 |

```
total gap, PyBullet(QP on) - Isaac : +0.873 cm
closed by removing the QP          : -0.003 cm   (-0.3% of the gap)
REMAINING with the QP removed      : +0.876 cm
```

## 3. VERDICT — the second branch, with a real mixed component

**THE SETTLED-ERROR GAP IS NOT THE QP.** Removing the filter entirely moves settled
error by **0.003 cm** -- indistinguishable from zero, and in the wrong direction. The
full 0.876 cm gap survives with `qdot_safe = qdot_des` passed straight through and the
intervention rate at a verified 0.0000. **PyBullet's own physics is the dominant cause**,
and the 45.47% intervention figure was a symptom of a rough double, not a preview of
hardware -- exactly as the brief's second branch anticipated.

**BUT THE QP IS NOT INNOCENT: it costs convergence SPEED.** `success_at_3cm` goes
**0.6611 -> 0.8544** when the filter is removed, on identical targets and an identical
12 s budget. The filter deflects the command enough to cost ~19 points of within-window
success while changing the steady-state answer not at all.

Those two facts are consistent and together explain Stage 2's numbers:

* the QP slows the approach but does not bias the fixed point -- which is why Stage 2's
  60 s single-target run recovered `success_at_3cm = 0.9627`, matching Isaac's 0.962,
  while its settled error stayed at 2.46 cm;
* the residual ~0.88 cm is a plant difference that no amount of settle time removes.

**So the honest decomposition of Stage 2's original "49% worse" is:**

| component | size | cause |
|---|---|---|
| within-window success shortfall | 0.66 -> 0.85 | **the QP**, recoverable with more time |
| remaining success shortfall | 0.85 -> 0.96 | the accuracy gap below |
| steady-state accuracy gap | **+0.876 cm** | **PyBullet physics** (contact model, drive stiffness, timestep) |

**What this does NOT settle.** "PyBullet physics" is a residual, not a measurement --
it is what is left after the QP is excluded, and I have not isolated which part of the
double (contact model, drive stiffness, 100 Hz velocity control vs PhysX's implicit PD)
is responsible. The one thing that IS established is that it is not the filter.

**Escalation judgement:** the training/deployment mismatch the brief asked about --
"the policy never experienced filtered actions during training" -- is **real but
second-order**. It costs time-to-target, not accuracy. It does not warrant escalation as
a blocker on this evidence; it does warrant either a longer resample period at
deployment than the 12 s used in training, or measuring the reacher against a
deployment-realistic settle budget rather than Isaac's.

## 4. BASE SEPARATION — **neither value has been physically measured**

Where each is used:

| value | where | claim made |
|---|---|---|
| **0.30 m** (±0.15) | `dual_piper.urdf:13,383`; `right_base_joint xyz="0 -0.15 0"`. Every Isaac number in Stages 1-1g inherits this, and training's `target_pos_rightbase` is measured from `right_base_link` | none -- it is simply the URDF |
| **0.30 m** | `dual_policy_deploy.py:94-95` `OFFSET_LEFT/RIGHT = (0, ±0.15, 0)` -- module-level constants, **used for the obs frame** | "the TRAINING frame" |
| **0.32 m** | `dual_policy_deploy.py:377` `--base-sep` default; also `run_dual_filtered.py:85` | help text says **"MEASURED ... measured 2026-07-16"** |

**The "MEASURED" claim is contradicted inside this repository.**
`PLANNING_REQUEST_task_env_design.md:225-228` states plainly:

> **Real:** described elsewhere as **0.32 m** base separation. **Never measured against
> the rig.** The code comment at `dual_policy_deploy.py:89-90` says so explicitly.

And that code comment does say so:

> "The CBF's inter-arm barrier must use the PHYSICAL layout — set to match training
> here, **verify against the real rig before trusting the clearance numbers.**"

**Answer to the question as asked: NO. Neither 0.30 nor 0.32 has been physically
measured against the real rig.** 0.30 is the URDF's construction value; 0.32 is a figure
whose own help string calls it "MEASURED" while the design doc and the source comment
both say it never was. **This remains an open hardware-measurement task**, and I am not
adjudicating which is correct -- there is no measurement to point to.

Why it matters, from the same document: the inter-arm barrier margin is **0.03 m**, so a
0.02 m error in assumed separation is **two-thirds of the margin**. It also lands
directly in the reacher's observation term 4 (`target_pos_rightbase`). Stage 2 and 2b
were both run at `--base-sep 0.30` so the observation matched training.

Open sub-questions recorded there and still unanswered: are the bases coplanar in z?
Co-oriented in yaw? Rigidly coupled or independently clamped (and so able to drift
between sessions)? Is 0.30/0.32 centre-to-centre of the mounting flange, or of something
else?

**Recommended (not done):** the help strings on both `--base-sep` flags should stop
saying "MEASURED" until a measurement exists.

Suite green: oscbf dual_arm **16 passed**.
