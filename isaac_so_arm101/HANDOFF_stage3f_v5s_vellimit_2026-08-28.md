# STAGE 3f — `velocity_limit_sim` hypothesis: **PARTIALLY supported, NOT the explanation**

2026-08-28. Diagnosis only. One 300-iteration run, single variable. **Recommendation: do
NOT launch the full re-run at 1.5.** The change halves the depth of the envelope violations
but does not remove them, does not touch the contact regime, and does not unsaturate j2.

Config: `DualPiperV5SVel15EnvCfg` / `Isaac-Dual-Piper-Search-v5S-vel15`, a subclass whose
`__post_init__` changes exactly one field. Baseline untouched.

## 1. Item 2 — the change DOES reach PhysX

`root_physx_view.get_dof_max_velocities()` at runtime (Stage 1g's own discriminator):

| | left joints | right joints |
|---|---|---|
| baseline `DualPiperV5SEnvCfg` | **0.15** x6 | 1.5 x6 |
| variant `DualPiperV5SVel15EnvCfg` | **1.5** x6 | 1.5 x6 |

`effort_limit_sim` 25.0 on both arms in both; obs 23/6/1, action dim 6, all 7 reward terms
and weights identical. Single variable, verified at the solver rather than assumed.

Both runs completed cleanly: exit 0, 300/300 iterations logged, checkpoints written,
**zero genuine failure signatures** in either log (the 24 720 `_ReportErrors` lines are the
benign USD visual-prim warnings and the count is IDENTICAL in both runs).

## 2. Item 3 — matched iterations 0-299, seed 0, 4096 envs

| quantity | baseline 0.15 | variant 1.5 | verdict |
|---|---|---|---|
| `frac_pinned_on_envelope` (median) | 0.8034 | 0.7274 | −9.5% rel. **still in the rejected regime** |
| `envelope_margin_min_rad` (median) | −2.427 | −1.675 | 1.45x shallower, **still deeply negative** |
| `envelope_margin_min_rad` (worst) | −6.387 | −3.260 | 2.0x shallower, **still deeply negative** |
| **iterations with margin < 0** | **0.997** | **1.000** | **NOT FIXED** |
| `inter_arm_min_dist` (median) | 0.0584 | 0.0585 | **identical — contact regime unchanged** |
| collision penalty (median) | −0.584 | −0.420 | modest improvement |
| `command_lead_max` (median) | 3.281 | 2.311 | improved — the actuator tracks better |
| `in_view_frac` (max over range) | 0.7474 | 0.7149 | unchanged |
| reward (max over range) | 32.10 | 40.60 | variant better |

**j2 saturation, from the matched iteration-250 checkpoints** (per-joint RMS \|a\|, moving):

```
baseline 0.15 : 0.404  0.997  0.819  0.907  0.473  0.513
variant  1.5  : 0.563  0.991  0.524  0.379  0.771  0.397
                       ^^^^^ left_joint2 still pinned at the action limit
```

**j2 does NOT come off 1.000.** 0.997 -> 0.991 is no change.

### What this means

The Stage 1g mechanism **is present** — raising the limit makes violations about half as
deep and cuts command lead by 30%, which is what better corrective-velocity authority should
do. But it is **not the cause of the symptom**: the trained arm is still outside its 0.9 soft
envelope in **100% of iterations**, the pinned fraction is still above `traj_v5`'s 0.777, and
neither the contact regime nor the j2 saturation moves at all. This is item 5's branch, not
item 4's.

### A REFRAME that probably matters more than the actuator

`frac_pinned_on_envelope` counts `margin < 0.01`, and **under D1 `|a| = 1` puts `q_des`
EXACTLY on the envelope wall by construction.** With j2 at RMS \|a\| = 0.99, that joint is
commanded to the wall essentially every step, so it scores as "pinned" by definition rather
than by any physical violation. `eval_v5r.py` documents the identical conflation for its
metric 7 ("under D1 the commanded set is the CLOSED envelope ... the bar is not measurable
against a strict inequality here") and added a tolerance-based variant to separate them.

**So the headline "0.85 pinned, worse than the v3 hardware failure" is probably not
comparable to `traj_v5`'s 0.777, which was measured on a RECORDED trajectory with no such
action-space artefact.** The comparison that made this look alarming may be an artefact of
the metric, and the real signal is the j2 saturation underneath it — which is the v5-R
Stages 1b-1f pathology, on the action side, not the plant side.

## 3. Item 3, third bullet — the collapse question is UNANSWERABLE from this run

The baseline's `in_view_frac` peaks at **iteration 377**. A 300-iteration run stops **before
the onset**, so it cannot show whether the collapse pattern changes. Through the range that
was run the two are near-indistinguishable and both still rising (iter 299: baseline in_view
0.7327, variant 0.7149). **Nothing here supports or refutes an effect on the collapse.**
Stated rather than inferred; a 600-iteration run is the minimum that would bracket it.

**Separately, the collapse's magnitude is now measured.** The baseline's OWN iteration-250
checkpoint evaluates at in-view **0.832 moving / 0.819 static**, against the final iteration
1499 checkpoint's **0.414 / 0.449**. The run loses roughly half its performance after the
peak. **This is diagnostic evidence about the collapse ONLY — it is expressly NOT offered as
a substitute for the failed gate result, which stands at 0.9199 on the pre-registered
checkpoint.**

## 4. Recommendation

**Do NOT run the full 1500 iterations at `velocity_limit_sim = 1.5`.** It buys a shallower
violation and lower command lead, but it leaves every symptom it was proposed to explain
standing, and there is no evidence it touches the collapse. Adopting it now would spend 20
minutes and add an uncontrolled difference to every future comparison for a partial effect.

Next, in order of expected value:

1. **Fix the metric before chasing the symptom.** Split `frac_pinned_on_envelope` into
   commanded saturation (`|a| = 1`, benign by construction under D1) and genuine physical
   violation (`q` outside the soft limits while `|a| < 1`), the way `eval_v5r.py` splits its
   metric 7. Nearly free, and it likely dissolves the "worse than the hardware failure"
   comparison that motivated this whole stage.
2. **Diagnose the collapse — it is the largest effect by far** (in-view 0.83 -> 0.41, and
   the gate is evaluated on the collapsed policy). Nothing about it is explained yet.
   Entropy coefficient, the action-noise schedule (std fell 1.00 -> 0.30) and value-function
   drift are the obvious first suspects.
3. **`left_joint2` saturation** is the v5-R Stages 1b-1f pathology, which v5-R ultimately
   resolved with a per-joint action clip rather than with pricing. It is untouched by the
   actuator and is a candidate contributor to both (1) and (2).
4. **Anchor-sampler inter-arm screening** — still open, and this run confirms the actuator
   is not a substitute for it: `inter_arm_min_dist` was 0.0584 vs 0.0585, unchanged.

The `vel15` config is kept, registered separately, as evidence. The baseline is unchanged.
