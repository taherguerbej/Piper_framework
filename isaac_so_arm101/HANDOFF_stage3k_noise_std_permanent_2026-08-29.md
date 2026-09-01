# STAGE 3k — the action-noise defect made permanent and visible; the collapse deferred

Stage 3j left two edits inside `.venv/lib/python3.11/site-packages/rsl_rl/`: the
per-dimension noise-std logging that made the defect visible at all, and the opt-in std
ceiling that bounded it. Both were untracked and both would have died silently at the next
venv rebuild. This stage moved them into the repo, restored the venv to pristine, and wrote
the defect down where the next module will hit it.

**No training was run. Nothing about the shipped `model_399.pt` or its Stage 3h adoption
changed.** The collapse itself was NOT investigated — §3 records why it stays open.

## 1. Where the two rsl_rl changes now live

    src/isaac_so_arm101/rsl_rl_patches/__init__.py          importing the package applies them
    src/isaac_so_arm101/rsl_rl_patches/noise_std.py         both patches + the full defect writeup
    src/isaac_so_arm101/rsl_rl_patches/tests/test_noise_std.py   12 tests, 1.5 s, no GPU

Installed by one import line in `training/agents/rsl_rl_ppo_cfg.py`:

    from isaac_so_arm101.rsl_rl_patches import noise_std  # noqa: F401

so every dual-Piper task registered through `training/` carries them — v5-R, v5-S, v3, v4a.
`tasks/reach/agents/` does NOT (see §1.4); one identical line opts it in.

**They survive a venv rebuild because they are no longer in the venv.** There is nothing to
reapply and no post-install step to remember. `tools/v5s_collapse/rsl_rl_3j.patch` is kept
only as the record of what Stage 3j ran and **must not be reapplied** — doing so would
double the logging and hard-code the ceiling back into site-packages.

### 1.1 Why this mechanism and not a patch-at-setup step

**There is no existing precedent in this project for patching an installed dependency.**
`isaac_so_arm101_local_fixes.patch` at the workspace root is a git diff of *this repo's*
`pyproject.toml`/`uv.lock`, not of a dependency; `pyproject.toml` has no post-install hook;
the only `*.patch` file inside the repo was Stage 3j's own, i.e. the thing being fixed.

There *is* a precedent for changing `rsl_rl`'s behaviour from inside the repo:
`tasks/reach/agents/rgbd_actor_critic.py` injects a class into
`rsl_rl.runners.on_policy_runner`'s namespace at import time, and the agent cfg imports it
for the side effect (`# noqa: F401`). Stage 3k follows exactly that mechanism, so the
project gains no new concept — the same "import it and rsl_rl behaves differently" pattern,
one directory over.

Its own package rather than a module under `training/`, for the reason `bridge/__init__.py`
and `teacher_compat/__init__.py` both state: everything under `training/` transitively
imports `isaaclab`, which needs a live `SimulationApp`, so nothing there is reachable from
an ordinary `pytest` run. `rsl_rl` is pure torch. Putting the patches beside the cfgs would
have made them untestable — which for a change whose whole purpose is to outlive a venv
rebuild is the wrong trade.

### 1.2 What is on by default, and what is not

| | default | effect |
|---|---|---|
| `Policy/noise_std_dim{0..5}` logging | **always on** | additive TensorBoard scalars only |
| `RSL_RL_STD_CEILING` clamp | **off** (env var unset) | bit-identical upstream behaviour |

The logging reads `policy.std` / `exp(policy.log_std)` under `detach()` and writes scalars.
It touches no tensor that training reads, consumes no RNG, and changes no weight — so a
re-run of `Isaac-Dual-Piper-Search-v5S-standard` still reproduces `model_399.pt` bit-exactly
(Stage 3g established that determinism; nothing here perturbs it).

The ceiling is read once at import (`RSL_RL_STD_CEILING`), as in Stage 3j: set it in the
environment before launching. Stage 3j's value was `0.5`, chosen because std @399 is
`[0.081, 0.501, 0.129, 0.178, 0.195, 0.098]` — it pins d1 at its resume value with 2.5x
headroom over every other dimension.

### 1.3 Verified equivalent to what Stage 3j actually ran

Same probe, same inputs (`std = [0.081, 1.498, 0.129, 0.178, 0.195, 0.098]`, one `act()`),
run against the site-packages patch **before** the revert and the repo module **after**:

| | ceiling | `std` after | `action_std` max |
|---|---|---|---|
| A site-packages (3j) | `0.5` | `[0.081, **0.5**, 0.129, 0.178, 0.195, 0.098]` | 0.5 |
| C repo module | `0.5` | `[0.081, **0.5**, 0.129, 0.178, 0.195, 0.098]` | 0.5 |
| B site-packages (3j) | unset | `[0.081, **1.498**, ...]` | 1.498 |
| D repo module | unset | `[0.081, **1.498**, ...]` | 1.498 |
| E pristine venv, module not imported | `0.5` | `[0.081, **1.498**, ...]` | 1.498 |

A == C and B == D to the last float32 digit. E is the control: with the venv restored and
the repo module absent, the env var does nothing — the behaviour now travels with the repo
and only with the repo.

### 1.4 Limits, stated

* The ceiling patches `ActorCritic` only. `ActorCriticRecurrent`, `StudentTeacher` and
  `StudentTeacherRecurrent` define their own `update_distribution` and are **not** covered;
  neither is this repo's `RGBDActorCritic`, which is not an `ActorCritic` subclass. Stage 3j
  had the same coverage — this is a faithful move, not a widening. The logging covers any
  policy exposing `std` or `log_std` and silently skips one exposing neither.
* The clamp runs per forward, so a logged value can sit ~1.2e-03 above the ceiling between
  the last optimiser step and the next forward (measured max 0.50120 at ceiling 0.50). Not
  a leak.
* An `rsl_rl` **upgrade** (not a rebuild) could move `update_distribution` or rename `std`
  and silently disarm both patches. That is what the test file is for; it fails in 1.5 s.

### 1.5 The end-of-training runaway check

`rsl_rl_patches/noise_check.py`, printed automatically when `OnPolicyRunner.learn` returns,
and runnable by hand on any run directory that has `model_*.pt` — including runs that
predate the logging:

    python -m isaac_so_arm101.rsl_rl_patches.noise_check logs/rsl_rl/<experiment>/<run>

**Warning only.** It prints, always exits 0, and everything it does at the end of `learn`
sits inside a `try/except Exception` that degrades to a one-line note — a defect in the
check cannot damage a finished run.

**The statistic is NOT the cross-dimension spread**, and the runs on disk say why:

| run | final spread | rise | has the runaway? |
|---|---|---|---|
| `3j_entropy0` (`entropy_coef=0`) | **173.51** | 1.01 | **NO** — sigma collapsed to 0.001-0.016 |
| `3j_ceiling` (the ceiling working) | 9.46 | 1.31 | **NO** — d1 held flat |
| v5-S standard @399 (**shipped**) | 6.22 | 1.47 | not yet |
| v5-R probe @299 | 4.93 | 1.47 | not yet |
| v5-R baseline (harmless) | 6.91 | 3.55 | yes (d4) |
| `3j_control` | 22.72 | 3.24 | yes (d1) |
| v5-S collapse run @1499 | 19.38 | 4.41 | yes (d1) |
| v5-R j5clip | 27.32 | 8.31 | yes (d4) |
| v5-R posture | 37.90 | 9.10 | yes (d4) |

The **highest** spread on disk belongs to the run with the **least** noise; a 5-10x spread
threshold would fire on the shipped checkpoint and on the arm where the fix worked, and
stay quiet on the collapse run until ~iteration 800. Spread measures anisotropy, and an
anisotropic policy is normal.

What is not normal is a dimension whose sigma **grows while the policy converges**. So the
criterion is per-dimension `rise = final_std / min_std_over_the_run`: **1.00-1.47 on every
quiet run above, 3.24-9.10 on every run with the runaway**, an empty gap between. The
threshold is **2.0**, near the middle of it. Two guards, from the same table: a dimension
whose final std is below `MIN_FINAL_STD = 0.05` is ignored (0.002 -> 0.006 is noise — this
is what keeps `3j_entropy0` quiet), and fewer than three points gives *no verdict* rather
than a wrong one. Spread is still printed, as context.

Note what the table says in passing: v5-R **posture** carries the runaway too (9.10, d4),
which nobody had looked at, and the check gives `3j_ceiling` a pass — it confirms the
intervention worked.

## 2. THE DEFECT — read this before building the next module on this template

This is a property of the **`rsl_rl` + IsaacLab + clipped-action template**, not of the
searcher. It reproduced identically in the reacher, on a different joint
(`HANDOFF_stage3i_v5s_collapse_2026-08-29.md` §3, §7).

**Mechanism.** `rsl_rl/algorithms/ppo.py` scores the RAW Gaussian sample, while
`isaaclab_rl/rsl_rl/vecenv_wrapper.py` `torch.clamp`s before `env.step`. On a dimension
whose mean sits outside the clip, the sampled noise cannot change the outcome: the advantage
is independent of that action, the policy-gradient term for its sigma is **zero in
expectation**, and the entropy bonus is the only one-signed force left. Sigma grows
**linearly and without bound**. Adam normalises by gradient RMS, so a small `entropy_coef`
(0.005) is **not** protective and there is no equilibrium — the runaway dimension takes
+7.1% / +7.2% of the full Adam-step budget in two independent runs while every other
dimension takes <= 0.2%.

**It is invisible in `Policy/mean_noise_std`.** The aggregate moved 0.195 -> 0.357 while one
dimension went 0.50 -> 1.50. Per-dimension logging is now available and always on
(`Policy/noise_std_dim{i}`, §1); on an older run, read
`torch.load(ckpt)['model_state_dict']['std']` instead.

**A bound exists and is opt-in.** `RSL_RL_STD_CEILING=<value>` clamps the parameter in
place. Stage 3j held d1 at 0.494-0.500 for 1101 iterations with the other five dimensions
untouched — surgical. **`entropy_coef=0` is not the alternative**: it reversed the drift
(0.50 -> 0.18) but dropped five of six dimensions to sigma 0.001-0.016, leaving no
exploration at all.

**Do NOT reach for a tighter action clip.** A clip supplies no gradient; clipping tighter
enlarges the dead zone and the runaway gets *faster* (Stage 3i §3.3, dose-response):

    v5-R j5 unclipped (clip 1.0)   d4: 0.205 -> 0.434    7.4x spread
    v5-R j5clip       (clip 0.7)   d4: 0.246 -> 1.816   24.9x spread, +0.140 std/100 iters
    v5-S              (clip 1.0)   d1: 0.502 -> 1.498   19.4x spread, +0.090 std/100 iters

So **v5-R's Stage 1e/1g `|a_j5| <= 0.7` fix must not be applied blind to a saturated joint
elsewhere** — Stage 3h §3.1 proposes reusing it on `left_joint2`, which is precisely the
dimension already running away in v5-S. The targeted fix is to penalise the **RAW pre-clip**
action: `action_l2` is `sum(square(action_manager.action))`, which is the POST-clamp value
and therefore blind exactly where the blindness matters. Stage 3i §6 ranks the candidates.

**Harm is not automatic.** v5-R has the runaway faster (sigma 1.82) and never collapses;
`success_at_3cm` is flat 0.62-0.69 from iteration 400 to 1499. The runaway alone does not
destroy a policy (§3).

**Two checks worth running on any policy trained on this template:** per-dimension `std` at
the final checkpoint, and whether any joint's RMS `|a|` approaches 1.

## 3. DEFERRED and non-blocking: the collapse's cause is still unresolved

Explicitly **not** pursued in this stage, and nothing here changes its status.

* **What is settled:** the runaway mechanism (§2), confirmed causally by `entropy_coef=0`
  reversing the drift, and replicated by a do-nothing control (+0.102 std/100 iters).
* **What is not:** whether the runaway *causes* the performance collapse. Stage 3j's control
  ended static `in_view` 0.6763 against the original run's 0.4495 — **the collapse did not
  reproduce at all**, so neither pre-registered outcome fired and there was no collapse to
  prevent. The three-arm ranking was monotone in final sigma (1.62 / 0.49 / 0.18 -> 0.676 /
  0.738 / 0.794), which is suggestive and is not proof at n=1 per arm.
* **The resume design cannot answer it** (Stage 3j §5): `learn(init_at_random_ep_len=True)`
  re-randomises every environment's episode phase at the resume point — `in_view` drops to
  0.082 and recovers by ~450 — a shock every arm takes equally, so it cannot be removed by
  adding arms. Nothing distinguishes "the collapse is RNG-dependent" from "the resume shock
  prevents it".
* **What would answer it:** fresh from-scratch 1500-iteration runs at 4-5 seeds with no
  intervention, ~21 min each, to establish whether the collapse reproduces at all and at
  what base rate; only then is there an effect to attribute, and only then is it worth
  repeating with the ceiling on. Tooling and the pre-registration are ready in
  `tools/v5s_collapse/` (`NEXT_SESSION_PROMPT.md`, `README.md`).
* **It does not affect what is shipped.** At iteration 399 sigma_1 is 0.50 and the gate
  measurement stands: static in-view 0.7786, ratio 1.0379 PASS. The collapse is a question
  about **reusing this training setup for longer runs or a later module**, not a defect in
  `model_399.pt`.

Stage 3h §3.2 (anchor-sampler screening), §3.3 (the `frac_pinned_on_envelope` split) and
§3.1 (`left_joint2` saturation, which no Stage 3j intervention touched — RMS `|a|` ~ 1.000
in every arm) are equally untouched and equally non-blocking.

## 4. Verification

    env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/rsl_rl_patches/tests/ -q
    12 passed in 1.50s

What the tests actually assert, beyond the two mechanisms: that importing the package is the
whole installation; that `install()` is idempotent; that the wrapper **delegates** to
upstream (`__wrapped__`), so `Policy/mean_noise_std` still lands; that a real
`OnPolicyRunner.log(...)` call emits the aggregate *and* the six per-dimension tags in one
call, on a CPU stub with no SimulationApp; that a policy with no noise parameter is skipped
rather than crashing the runner; and that with the ceiling unset the parameter is untouched.

Venv restored and proven pristine: `rsl_rl/runners/on_policy_runner.py` and
`rsl_rl/modules/actor_critic.py` were restored from their `*.pre3j` backups and their
sha256 now **matches the `rsl_rl_lib-3.0.1.dist-info/RECORD` wheel hash**. No `STAGE 3j`,
`RSL_RL_STD_CEILING` or `noise_std_dim` marker remains anywhere in site-packages. The
`*.pre3j` backups are left in place, now byte-identical to the live files; they are inert
(not importable as modules) and can be deleted at any time.

### 4.1 Confirmed in a real training run (added after the fact)

    .venv/bin/python -u scripts/rsl_rl/train.py --task Isaac-Dual-Piper-Search-v5S-standard \
        --num_envs 4096 --seed 0 --headless --max_iterations 60 --run_name 3k_smoke

`logs/rsl_rl/dual_piper_search_v5s/2026-08-29_18-45-23_3k_smoke`, 60 iterations, 1 min 09 s,
`RSL_RL_STD_CEILING` unset. The full path is exercised: gym registration -> the agent cfg's
import -> `rsl_rl_patches` -> a live `OnPolicyRunner`.

* **The six tags are there.** 42 scalar tags against the standard run's 36; the difference
  is exactly `Policy/noise_std_dim{0..5}`, 60 points each, and no other tag changed.
* **Values are sane.** `@it0 = [0.9867, 0.9867, 0.9955, 0.9899, 0.9955, 0.9872]` — all six
  finite, non-zero, at `init_noise_std = 1.0` minus one update, i.e. *uniform*; the
  0.08-0.99 spread is an iteration-399 property, not a starting one. By `@it59` they have
  separated to `[0.2368, 0.4273, 0.3803, 0.3173, 0.5378, 0.2320]`.
* **They are the real parameter.** TB value vs `model_state_dict['std']` at every checkpoint
  this run wrote (`model_0`, `model_50`, `model_59`): **max|diff| = 0.00e+00**. And
  `Policy/mean_noise_std` @it59 = 0.3553 is exactly the arithmetic mean of the six.
* **Training itself is unchanged.** Against the standard run's own first 60 iterations,
  **31 of 36 shared tags are bit-identical**, `Train/mean_reward` and every `Loss/*`,
  `Episode_Reward/*` and `Metrics/*` among them. The five that differ are wall-clock only:
  `Perf/total_fps`, `Perf/collection time`, `Perf/learning_time` and the two `*/time`
  series that are indexed by elapsed seconds. The logging consumes no RNG and moves no
  weight, as §1.2 claimed.
* **Checkpointing is normal:** `model_0.pt`, `model_50.pt` (`save_interval = 50`) and the
  final `model_59.pt`, plus the usual `params/` and `git/`. Resolved `params/agent.yaml`:
  `seed 0`, `max_iterations 60`, `resume false`, `entropy_coef 0.005`.

This run was a smoke test, not an experiment. **Its directory was deleted after the numbers
above were recorded**, together with the 15-iteration `_3k_check` run of S4.2 — neither is
needed to reproduce anything (the commands are here, and training is deterministic at seed
0), and leaving throwaways in the searcher's log lineage invites someone to read them as
results. The searcher's directory therefore holds only real runs: the Stage 3e baseline, the
adopted standard, the three 3j arms and the aborted 14-02-18.

### 4.2 The check, confirmed live

30 tests (`... -q`, 1.7 s): synthetic healthy / runaway / anisotropy-only / tiny-dimension
/ too-few-points cases pin the statistic and both guards; a monkeypatched failure inside
the check proves `learn` still returns its value and the run still ends; and **eight
real-data regressions** assert the classification of the runs in the §1.5 table, so a
future change to `RISE_THRESHOLD` that would reclassify a known run fails the suite. They
skip when `logs/` is absent (logs are machine-local). The healthy regression case is the
300-iteration `v5s_vel15` run, not either of the deleted throwaways.

Live: a 15-iteration run
(`logs/rsl_rl/dual_piper_search_v5s/2026-08-29_19-04-52_3k_check`, exit 0) ended with

    [noise-std check] .../2026-08-29_19-04-52_3k_check
      15 checkpoints over iterations 0-14; cross-dim spread 1.56 (context only, ...)
        dim     final     floor    rise
         d0    0.5887    0.5887    1.00
        ...
      OK: no dimension grew back off its floor.

printed from the in-memory per-iteration history, with normal checkpointing. On the known
bad case the CLI prints the same table with `d1 ... 4.41  <-- RUNAWAY` and the WARNING
block, and still exits 0.

## 5. Scope

* **The shipped checkpoint and its adoption are untouched.** No change to
  `logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt`, to
  `DualPiperV5SStandardPPORunnerCfg`, to `V5S_STANDARD_CHECKPOINT` /
  `V5S_STANDARD_MAX_ITERATIONS` in `dual_piper_v5s_env_cfg.py`, to any env cfg, reward,
  action space or task registration. The only edit to an existing file is the one import
  line at the top of `training/agents/rsl_rl_ppo_cfg.py`.
* Files added: the `rsl_rl_patches/` package (`__init__.py`, `noise_std.py`,
  `noise_check.py`, two test modules) and this handoff. Files edited: `training/agents/rsl_rl_ppo_cfg.py` (+6 lines),
  `tools/v5s_collapse/README.md` and `tools/v5s_collapse/NEXT_SESSION_PROMPT.md` (both said
  "reapply the site-packages patch first", which is now wrong and would be harmful).
* No training run. No collapse investigation. Nothing committed.
* **Stage numbering:** `NEXT_SESSION_PROMPT.md` had reserved "Stage 3k" for the collapse
  base-rate study. That study is now unscheduled and unnumbered; this stage took the 3k
  label. The prompt file is otherwise unchanged and still valid as a brief.
