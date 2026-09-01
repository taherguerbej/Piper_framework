# STAGE 1f-metrics — are metrics 8/9/spec-11 real? **VERDICT (c): PARTIALLY**

Analysis only. No training. Evaluation re-run on EXISTING checkpoints (Stage 1e
constrained, and the Stage 1 baseline for comparison) with added instrumentation.

Naming note: this is the second task labelled "Stage 1f". The first — the per-joint
posture term — is referred to here as **1f-posture** and is out of scope; its data exists
at `p05_results/v5r_1f_posture/seed0/` and is deliberately not analysed here.

---

## ITEM 1 — what the ARM does, versus what the POLICY commands (settled phase)

| quantity | 1e clip | baseline | bar |
|---|---|---|---|
| p95 `\|Δq_des\|/dt` — **what metric 8 measures** | **6.1156** | 5.5301 | 0.15 |
| p95 **measured** `\|q̇\|` — what 0.15 actually describes | **0.1493** | 0.1500 | 0.15 |
| p95 `qdot_cmd` **after the bridge clamp** (plant input) | **0.1500** | 0.1500 | 0.15 |

**F3 IS CONFIRMED, from source and from measurement.** `bridge_math.py:47` is

```
qdot_cmd = clamp(k_bridge * (q_des - q_meas), -qdot_max, +qdot_max)
```

so the velocity command reaching the plant is **hard-clamped at ±0.15 rad/s by
construction** and cannot violate the bar whatever the policy does. Measured p95 is
0.1493/0.1500 — at the clamp. Metric 8 measures `|Δq_des|/dt`, a variable **40x larger**
that sits *upstream* of that clamp.

**The plant is protected by structure, not by the policy's behaviour. Metric 8's bar is
borrowed from the wrong variable, exactly as F3 stated.**

**One genuine exception, and it is NOT the chatter.** Measured `|q̇|` has a severe tail:
max **3.38 rad/s** settled, **6.89 rad/s** over all steps after the first second, and the
minimum CBF margin reaches **−2.57 rad** (a joint 2.57 rad *outside* its soft envelope).
I hypothesised the spawn-contact transient of finding F4 and **tested it: excluding the
first second leaves the min margin unchanged at −2.57 rad**, so the hypothesis is refuted
— these are real, mid-episode, and rare (they fall inside the 0.22% of steps flagged
below). The likely cause is already documented in this repo for the *left* arm:
`velocity_limit_sim = 0.15` on an implicit actuator "cannot generate the corrective
velocity a joint-limit violation needs, so the limit stops being enforced"
(`dual_piper_v5r_env_cfg.py`). **This is a sim-plant fidelity issue, not a policy issue,
and it is a new open item — it is not what metrics 8/9 measure.**

## ITEM 2 — is the chatter absorbed by the bridge, or does it reach the arm?

| | 1e clip | baseline |
|---|---|---|
| settled steps with bridge **saturated** (`\|lead\| > 0.03`) | 0.5310 | 0.5812 |
| **action** sign-reversal rate — metric 9 | 0.5224 | 0.5296 |
| **`qdot_cmd`** sign-reversal rate — what the plant sees | **0.2264** | **0.1946** |
| fraction of metric-9 reversals that **flip `qdot_cmd`** | **0.3029** | **0.2608** |

**About 70–74% of the reversals metric 9 counts are absorbed by the bridge and are
invisible to the hardware.** While saturated, `qdot_cmd = ±qdot_max` exactly, so any
movement of `q_des` that keeps it on the same side of `q` produces identical arm motion.

**But 26–30% do reach the arm**, and the resulting post-bridge reversal rate is
0.19–0.23 — still **4–5x** metric 9's 0.05 bar. So metric 9 overstates the problem by
roughly 3–4x, and does not invent it.

Note the bridge is saturated only ~53–58% of settled steps, not the ~100% I expected from
the 0.31 rad p95 lead. The p95 is a tail; the median lead is well inside 0.03.

## ITEM 3 — what would the OSCBF QP see? **This is the decisive number.**

Measured with the SAME definition as `tools/check_traj_margin.py` — distance to the
nearer 0.9-envelope wall, "pinned" below `PINNED_RAD = 0.01` rad. The CBF's joint box and
D1's action box are the same box (§2.1's implementation invariant asserts agreement to
1e-9), so this is directly comparable to the recorded v3 figures.

| trajectory | fraction of steps PINNED on the CBF envelope |
|---|---|
| `traj_v3.npz` (recorded) | 0.441 |
| `traj_v5.npz` (recorded — **the hardware failure**) | 0.777 |
| **v5-R Stage 1 baseline (unconstrained)** | **0.8948** (0.9204 after 1 s) |
| **v5-R Stage 1e (`\|a_j5\| <= 0.7`)** | **0.0021** (0.0022 after 1 s) |

**The unconstrained reacher is WORSE than the trajectory that caused the v3 hardware
failure** — 89.5% vs 77.7% of steps sitting on the CBF barrier. The mechanism is exactly
the one Stage 1e identified: j5 at `|a| = 0.998` leaves a margin of
`s·(1−|a|) = 1.098 × 0.002 = 0.0022` rad, well inside `PINNED_RAD`.

**The j5 clip removes it entirely**: `1.098 × 0.3 = 0.329` rad of margin, 33x the pinned
threshold, and the pinning rate collapses to 0.2%.

## VERDICT — (c) PARTIALLY, and the parts split cleanly

**Metric 8: ARTIFACT.** Its bar is `qdot_max`, the plant's own clamp on a variable the
plant clamps by construction. It measures an upstream command rate 40x larger. It cannot
be failed in a way that endangers hardware and cannot be passed by any policy that uses
its action space. **Not a blocker.**

**Metric 9: PARTIALLY REAL.** 70–74% absorbed, but the residual post-bridge reversal rate
is 0.19–0.23 against a 0.05 bar. Overstated ~3–4x, not fabricated. **Keep as a blocker,
but against the corrected quantity.**

**spec-11 (`p95 |q_des − q|`): ARTIFACT AS A SAFETY BAR.** Lead beyond 0.03 rad buys no
extra speed and is invisible downstream; its only real cost is overshoot on arrival,
which metric 1 already measures directly and which currently PASSES at 1.77 cm.

**And the finding that reverses the Stage 1 table's emphasis: metric 4 is NOT a cosmetic
posture bar — it is the deployment-critical one.** `|a| <= 0.7` maps almost exactly onto
CBF margin, and it is the difference between 89.5% and 0.2% barrier pinning. Three stages
were spent treating metrics 8/9 as the blockers while metric 4, which actually predicts
the v3 failure mode, was ranked alongside them.

## PROPOSED CORRECTED BARS (proposal only — not implemented)

| metric | current | proposed | rationale |
|---|---|---|---|
| 8 | p95 `\|Δq_des\|/dt` <= 0.15 rad/s | **DROP as a gate**; report only | tautological — the plant clamps it. Replace its *role* with the row below |
| 8′ | — | **p95 measured `\|q̇\|` <= 0.15 rad/s**, plus **max measured `\|q̇\|` <= 0.30** | the variable the bar was always about. The max catches the limit-enforcement tail found in item 1 |
| 9 | action sign-reversal <= 0.05 | **`qdot_cmd` sign-reversal rate <= 0.05** | the reversals that survive the bridge are the ones the hardware executes. Currently 0.19–0.23, so still a real failure |
| spec-11 | p95 lead <= 0.10 rad | **report only** | no independent physical consequence; overshoot is already gated by metric 1 |
| **NEW** | — | **frac steps pinned on the CBF envelope <= 0.05** | directly comparable to `traj_v3` 0.441 / `traj_v5` 0.777, computed by an existing tool, and it is the actual v3 deployment failure signature |
| **NEW** | — | **max measured `\|q̇\|`**, and min CBF margin, reported per run | to keep the item-1 tail visible until the actuator issue is understood |

**A bar for metric 9′ needs deriving, not guessing.** 0.05 was chosen for an action-space
quantity; carrying it across to `qdot_cmd` is a placeholder. The principled source is a
hardware trace — what reversal rate the Piper's drives actually tolerate — and that
measurement does not exist yet.

## OPEN ITEM RAISED, NOT RESOLVED

Measured `|q̇|` reaches 6.89 rad/s and a joint reaches 2.57 rad outside its soft envelope,
in ~0.2% of steps, in BOTH policies, and **not at spawn**. Under a bridge that clamps
`qdot_cmd` at 0.15 by construction this should be impossible, so the sim plant is not
enforcing what it claims. The documented left-arm precedent points at
`velocity_limit_sim = 0.15` on an implicit actuator. **This is a D2 plant-fidelity
question and it outranks the metric re-specification**: if the training plant lets joints
leave the envelope at 45x the commanded velocity, every deployment-margin number measured
in sim is optimistic by an unknown amount.
