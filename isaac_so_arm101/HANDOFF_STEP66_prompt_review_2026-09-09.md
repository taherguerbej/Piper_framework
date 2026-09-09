# STEP66 — review of the two proposed task prompts, with the edits folded in

**2026-09-09, `dev/hw-mainset`, on `cc7318c04`.** No cells, no GPU. This reviews two operator prompts —
(A) the Stage-1 pre-registration + standing yardstick, and (B) the main-set dataset track — and records
the edited versions committed alongside it:

* `PROMPT_A_stage1_prereg_task_2026-09-09.md`
* `PROMPT_B_mainset_dataset_task_2026-09-09.md`

Two of the findings below were VERIFIED against data or the tree; the rest are read from the prompts.
Each is marked.

---

## 1. Verdict

Both prompts are sound in structure and several of their clauses are load-bearing insights I would not
want changed: A4's loophole clause (privileged vf may shape the reward and may enter the privileged
control's observation, but may NEVER terminate — (p) stays the stop in every row) is the exact trap
AP-3 fell into; A11's launch precondition correctly identifies that D4 is largely student-insensitive
while **(p) is not**, so the comparator moves when the student is swapped; A6's retrain-not-mask
reasoning is right; A8 drops STALL for the right reason; B0 checks the power cap first; B2 runs the gate
on the PILOT design because the STEP15 bands assume it; and B3's requirement (k) is the direct fix for
STEP39's failure.

**Four material problems, two of them verified.** They are corrected in the edited prompts.

## 2. VERIFIED — the privileged control changes 1 of 12 perception-derived dimensions

`RL_AP_OBS_SPEC_V0` is 15 dims. Perception-derived: `bearing_cam` (3, from the student's keypoint),
`range_norm`, `c_hat`, `claim`, `vf_hat`, `claim_run_norm`, `latched`, `src_live/bridge/prior` (3) —
**12**. Only `exec_over_cmd` (1) and `last_action` (2) are not.

Prompt A item 3 defines the privileged control as "IDENTICAL in every respect except vf_hat is replaced
by true_vf", then reads it as: *"Only the privileged one [reaches D4] -> the gap IS the observation."*
**That inference does not follow from that control.** If the deficit comes from a noisy BEARING — the
student's keypoint, 3 of the 12 dims and the only thing that actually steers — the vf_hat swap cannot
see it, and the row would read "the observation is fine" while the observation was the problem.

**Edit applied:** the headline control becomes the FULL privileged information set (true bearing from
`p_cam_true`, true range, true vf, perfect claim) — a genuine information upper bound — with the
vf_hat-only swap retained as a named secondary row read narrowly. The interpretation clause is rewritten
to match.

## 3. VERIFIED — "so the launch is mechanical" is not true; no Stage-1 training infrastructure exists

Checked in the tree: **no AP/RECOVER task is registered** (`training/__init__.py` has only the
`Search-v5S` family), **no AP PPO cfg** exists (`rsl_rl_ppo_cfg.py` stops at
`DualPiperV5SStandardPPORunnerCfg`), and `ap1_osc.py --driver` has no `policy` option.

What Stage-1 needs and does not have: the observation computed ONLINE as an ObsTerm (today
`RL_AP_OBS_SPEC_V0.assemble_from_cell` is an offline reader of saved cells); real episode termination on
buckets A/B/C; a reward manager reading privileged vf; a policy action term emitting the 2-D tangent
command; a registered task and PPO cfg.

The prompt's stated purpose is that "everything that can be fixed before that runs is fixed here, so the
launch is mechanical." As written the held launch would discover a substantial env build at the moment
it is meant to be mechanical.

**Edit applied:** a new item **A0 — INFRASTRUCTURE INVENTORY** requires the gap to be written down
(exists / must be built / who), and the build is named as its own scoped task rather than assumed.

## 4. "Non-inferiority is answerable at 3 [seeds]" is conditional on an unmeasured quantity

The paired CI half-width is ≈ `1.96*sqrt(d*N)` envs, i.e. `1.96*sqrt(d/N)` in percentage points, for a
discordance rate `d` per env. Excluding −MARGIN when the true effect is zero needs

```
N > 1.96^2 * d / MARGIN^2      =  1536 * d   at MARGIN = 0.05
```

* `d = 0.096` (the observed oracle-vs-memory rate): N > 148 envs — 3 seeds is ample.
* `d = 0.25`: N > 384 — **3 seeds sits exactly on the boundary**.
* above that, the design cannot return a conclusive answer even if the policy is genuinely equal to D4.

A LEARNED policy will plausibly be more discordant with D4 than the oracle is — the oracle and D4 are
both gradient followers on the same signal, a policy need not be. So the claim is true at the observed
rate and unproven at the rate that will actually obtain.

**Edit applied:** the seed count is replaced by an ESCALATION RULE pinned in advance — run 3 seeds,
measure `d`, and if the CI half-width exceeds MARGIN, escalate to `ceil(1536*d/128)` seeds. Pinning it
now keeps it from becoming a post-hoc choice.

## 5. A fifth pre-registered reading is missing: NEITHER policy reaches D4

A3/A5 cover both-match, deployable-only-fails, inconclusive, and beats-D4. They do not cover the
privileged control ALSO failing. Given AP-3's history that is arguably the most likely single outcome,
and it means something entirely different from the other four: **the limiter would be RL on this task,
not the observation** — the strongest available stop signal, and one that should be pre-registered
rather than discovered.

**Edit applied:** added as the fifth reading, with its consequence (stop; do not proceed to the main-set
case on an observation argument the data does not support).

## 6. VERIFIED — prompt B's deploy envelope does not cover where AP operates

Measured over the 9 mixed-pool cells (the distribution Stage-1 trains on), 1,152 envs:

| | p1 | p10 | p50 | p90 | max | below 0.30 m | above 1.00 m |
|---|---|---|---|---|---|---|---|
| AP START range | 0.157 | 0.213 | 0.340 | 0.468 | 0.649 | **0.359** | 0.000 |
| all driving frames | 0.160 | 0.215 | 0.337 | 0.464 | 0.695 | **0.349** | **0.0000** |

Prompt B pins the deploy envelope as dense **[0.30, 1.00] m** with a sparse tail to 1.20 m. So **~36 % of
AP frames fall below the dense band** (20 % below 0.25 m), and **not one AP frame exceeds 1.00 m** — the
sparse tail to 1.20 m serves nothing AP does. Since A11 makes this student the one Stage-1 trains
against, the set would be thin exactly where AP lives and dense where it does not.

**Edit applied:** prompt B now requires the dense band to extend down to **0.20 m** OR an explicit
recorded decision that sub-0.30 m AP frames are out-of-distribution for the main-set student, with the
consequence measured before Stage-1 launches. A second question is raised rather than answered: if the
0.30 m floor is really the ZED's near limit, then the SIM AP task is operating below what the real
sensor can see, which is a larger problem than dataset coverage and belongs to HW-0.

## 7. Smaller edits, all cheap

* **A9's shift reference is the wrong pool.** STEP64's per-field table was computed on the UNSTRATIFIED
  pool; Stage-1 trains on the mixed pool. Regenerate it from `p3_results/stage0b/k1_mixed` — free, the
  tool exists and those cells carry `b_fed`/`r_fed`.
* **The yardstick's leaf-identity assert cannot run.** Disc geometry is not saved; `start_state.npz`
  carries only `leaf_vf_at_plan`. Save centre/normal/radius so item 12's ASSERT is real rather than
  aspirational.
* **Online vs offline observation equivalence.** Training needs an online assembler; add a test that it
  agrees with `assemble_from_cell` on a fixed cell, or the pre-registered field table describes a
  different vector from the one the policy reads.
* **The run matrix is unbounded.** Reward sweep x 3 ablations x 3 seeds, with no training-cost number
  anywhere in the record. Measure one policy-seed first and pin a small ordered sweep.
* **MARGIN = 5 pp is 2.8x the entire privileged headroom** (1.8 pp). A policy 4 pp worse than D4 would
  pass while the perfect-information oracle is only 1.8 pp better. Defensible as an OPERATIONAL margin,
  but the document should say it out loud so no one reads a pass as "as good as the oracle".
* **Prompt B has a rule for INVESTIGATE but none for FAIL.** Stated.
* **Assert the LD-1 label version in the manifest** rather than inferring it from the pilot path.

## 8. On running the two together

Concurrency is right: prompt A is CPU-only and prompt B is a long GPU job, so the one-Isaac-process rule
is not violated. But they are independent only in EXECUTION — the dependency is real and
one-directional, since A11's launch precondition consumes B's output. Both edited prompts now say so, so
that nobody schedules the Stage-1 launch off prompt A's completion.

## 9. Relationship to `STAGE1_PROMPT_2026-09-09.md`

That file (committed `cc7318c04`) was my draft of the Stage-1 prompt. The operator's prompt A is a
stricter instrument for the same purpose and supersedes it: A pins the margin, adds the privileged
control and the loophole clause, and holds the launch behind the main-set student. `STAGE1_PROMPT` is
retained as the input that `STAGE1_PREREG` is written FROM, not as a parallel authority. Where the two
disagree, A wins.
