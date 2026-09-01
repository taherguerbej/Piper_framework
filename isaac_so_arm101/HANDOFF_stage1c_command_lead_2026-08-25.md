# STAGE 1c — `command_lead` sweep: **neither variant reaches the targets**

Seed 0, two variants, one field each. `action_l2` reverted to Stage 1's −0.01 (Stage 1b's
−0.05 falsified and not carried forward). Verified by config-tree diff — the same tool as
1b, extended to all three variants — that **exactly one field differs** in each:

```
a05       rewards.action_l2.weight            -0.01 -> -0.05   (1b, for reference)
c_weight  rewards.command_lead.weight          -1.0 -> -5.0
c_hinge   rewards.command_lead.params.hinge_rad 0.10 -> 0.04
```

## Both tables, side by side

| # | metric | Stage 1 | 1c-weight (−5.0) | 1c-hinge (0.04) | bar | s1 | wt | hg |
|---|---|---|---|---|---|---|---|---|
| 1 | settled EE err (static_left) | 1.9112 cm | **2.6749** | 1.7785 | <= 2.0 | PASS | **FAIL** | PASS |
| 2 | success_at_3cm (static_left) | 0.9597 | **0.8091** | 0.9603 | >= 0.85 | PASS | **FAIL** | PASS |
| **3** | **ratio vs static-left — GUARD** | 0.9972 | 1.0082 | 0.9982 | **>= 0.95** | PASS | **PASS** | **PASS** |
| 8 | settled p95 cmd rate — TARGET | 5.5301 | **2.0949** | 5.1521 | <= 0.15 | FAIL | FAIL | FAIL |
| 9 | sign reversal rate — TARGET | 0.5296 | 0.5687 | 0.5273 | <= 0.05 | FAIL | FAIL | FAIL |
| s11 | settled p95 \|q_des−q\| — TARGET | 0.3363 | **0.1562** | 0.2998 | <= 0.10 | FAIL | FAIL | FAIL |
| 4 | RMS \|a\| worst joint (reported) | 0.9981 | 0.9579 | 1.0000 | <= 0.7 | FAIL | FAIL | FAIL |
| 5 | mean \|a_j6\| (reported) | 0.2819 | 0.4743 | **0.2125** | <= 0.1 | FAIL | FAIL | FAIL |

Change vs Stage 1:

| metric | 1c-weight | 1c-hinge |
|---|---|---|
| 8 settled p95 cmd rate | **−62.1%** | −6.8% |
| s11 settled p95 lead | **−53.6%** | −10.8% |
| 9 sign reversal | +7.4% | −0.4% |
| 1 settled EE err | **+40.0%** | −6.9% |
| 2 success | **−15.7%** | +0.1% |
| 5 mean \|a_j6\| | +68.3% | −24.6% |

**GUARD HELD IN BOTH.** Metric 3 is 1.0082 and 0.9982 against a 0.95 bar. Nothing in
this task is a decoupling regression; the architectural result from Stage 1 is intact.

## Which moved what

**1c-weight is the first lever in three stages that moves lead at all.** Metric 8 −62%,
spec-11 −54%. Compare `action_l2` at 5x, which moved them 1-7%. The mechanism was
correctly identified: `command_lead` is coupled to `|q_des − q|` in a way `action_l2` is
not, and Stage 1's diagnosis that the two are independent is confirmed.

**But it does not reach the bars and it breaks the task.** Metric 8 is still **14x** its
bar and spec-11 **1.6x**. Meanwhile metrics 1 and 2 fell out of PASS — settled error
1.91 -> 2.67 cm, success 0.96 -> 0.81 — and the ultra tracking term dropped from 1.207 to
0.959. At −5.0 the term buys command smoothness by paying for it in tracking, which is
the trade §5.4 said the hinge design would avoid.

**1c-hinge moved almost nothing.** −6.8% and −10.8% on the targets, with metric 9 flat at
−0.4%. Task metrics were preserved (both still PASS) and metric 5 improved 24.6%, but
none of that is what the variant was for. Moving the hinge to the saturation point did
not make the term bind harder in any way that changed behaviour.

**Metric 9 is invariant across every lever tried: 0.5296 / 0.5687 / 0.5273.** Halving the
settled lead left the sign-reversal rate untouched. **Command chatter is not a lead
phenomenon**, so it will not be fixed by anything acting on `|q_des − q|`. That is a
distinct mechanism and it has now been separated from the lead question by measurement.

## THE LOCAL-OPTIMUM CALL — the evidence the brief pre-specified

`frac_steps_lead_over_hinge` at the final iteration:

| run | hinge | frac over hinge | mean lead |
|---|---|---|---|
| Stage 1 | 0.10 | **0.9959** | 0.1868 |
| 1c-weight (−5.0) | 0.10 | **0.9165** | 0.0923 |
| 1c-hinge | 0.04 | **0.9999** | 0.1577 |

*(the fraction is computed against each run's OWN hinge, so 1c-hinge's 0.9999 means
"exceeds 0.04 rad", not 0.10 — it is not comparable across the columns. The
hinge-independent quantity is the mean lead.)*

**It stays near 1.0 in both variants.** A 5x price leaves the hinge exceeded on 92% of
steps; moving the hinge to where saturation actually begins leaves it exceeded on 99.99%.
Per the brief's pre-registered reading, **this is evidence of a local optimum, not of
mispricing.**

The supporting fact is stronger than the fraction. **`right_joint5` never leaves
saturation under any lever:**

| run | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| Stage 1 | 0.105 | 0.167 | 0.422 | 0.369 | **0.998** | 0.338 |
| 1c-weight | 0.094 | 0.146 | 0.393 | 0.372 | **0.953** | 0.503 |
| 1c-hinge | 0.134 | 0.159 | 0.428 | 0.395 | **1.000** | 0.264 |
| Stage 1b (action_l2 −0.05) | 0.109 | 0.149 | 0.441 | 0.173 | **0.984** | 0.425 |

Four independent reward configurations — two different terms, two different mechanisms,
prices spanning 5x — and j5 sits at 0.95-1.00 in every one. **D1 measured that the entire
target box is reachable at |a| <= 0.636 (p99 0.595).** A basin exists that satisfies
metric 4 outright and would very likely carry 8/9/spec-11 with it. PPO never enters it.

Price changes move how much the policy PAYS. They do not move which basin it is IN.

**No third `command_lead` value is proposed.** The brief asked for that judgement and the
evidence supports it: this is an exploration / initialisation problem, not a
reward-sizing problem, and further sweeps of this term are not a good use of a run.

## What is now ruled out

* `action_l2` across its whole pre-registered range (Stage 1b, by measured elasticity).
* `command_lead` weight: −5.0 is already outside §5.4's −0.5…−2.0 range and buys a 62%
  lead reduction at the cost of both task metrics, still 14x from metric 8's bar.
  Extrapolating the trade, a weight that reached the bar would destroy the reach.
* `command_lead` hinge at the saturation point: no effect.
* Metric 9 is untouched by any of them and needs its own mechanism.

## What the evidence points at (stated, not attempted)

The j5 saturation is reached early and never left, under every pricing. That profile —
insensitive to reward shape, sensitive to nothing tried — is what an exploration failure
looks like rather than an objective failure. The candidates a next task might separate,
in the order the evidence supports them:

1. **Initialisation / exploration:** `init_noise_std = 1.0` on a `|a| <= 1` action space
   is a very wide start; the entropy trace collapses from 0.40 to 0.10 by iteration 150
   in every run. The policy may be committing to the saturated branch before it has
   sampled the interior basin. `entropy_coef` and `init_noise_std` are the levers, and
   §5.6 fixed both without ablation.
2. **The redundancy is genuinely unresolved by the reward:** position-only tracking of the
   `right_link6` ORIGIN leaves 3 DOF free and nothing in §5.4 selects among them. A
   posture regulariser with per-joint identity (not `Σa²`) would.

Both are outside this task. **STOP.**
