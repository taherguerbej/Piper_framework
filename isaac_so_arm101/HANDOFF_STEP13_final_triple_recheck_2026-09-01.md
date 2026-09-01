# STEP 13 — the final triple re-confirmed: bit-identical to Step 11, nothing drifted

**Read this line first:** the Step 11 result **still stands, exactly**. The analytic smoke and
the Isaac replication both reproduce Step 11's `report.json` **byte-for-byte**, all eight gates
land on the same values to four decimal places, the offline suite is green at 353, and the
`v5-S` / `v5-R` config trees show **ZERO** substantive differences. Step 12's commit and
roll-measurement work touched nothing in the generation path.

**Roll policy: UNCHANGED and confirmed OFF before the run.** The roll-sampling decision
(tight / full / weighted mix) remains out of scope and pending.

**Scope:** one CPU run, one GPU run, one config dump. No constant changed, no flag changed,
no dataset generated for P4.

---

## 1. NO DRIFT — the working tree against the commit

`HEAD = 113277443` ("Perception P1-P4: adopt the final camera triple...").

`git status`, excluding `tmp/` and `AIOS/`, shows **only**:

```
 M isaac_so_arm101/scripts/rsl_rl/eval_v5s.py     <- Step 12's read-only roll diagnostic
?? isaac_so_arm101/HANDOFF_STEP12_commit_roll_gate_2026-09-01.md
?? isaac_so_arm101/p05_results/v5s_gate_final/    <- Step 12's gate output
?? isaac_so_arm101/p05_results/.gate_exit.txt
```

**`eval_v5s.py` is not on the generation path** — it is the v5-S evaluation harness. The
generation path itself is bit-identical to the commit:

```
$ git diff --stat HEAD -- isaac_so_arm101/scripts/vision/ \
      isaac_so_arm101/src/isaac_so_arm101/perception/ \
      isaac_so_arm101/src/isaac_so_arm101/training/dual_piper_vision_env_cfg.py
(empty)
```

An empty diff over exactly the files that produce the dataset is a stronger statement than
reading the constants back, but both were checked:

| constant | site | value |
|---|---|---|
| `IMAGE_WIDTH` / `IMAGE_HEIGHT` | `labels.py:71-72` | **224 / 126** |
| `HALF_FOV_DEG` (camera) | `labels.py:87` | **52.640** |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | `dual_piper_vision_env_cfg.py:103-104` | **224 / 126** |
| `CAMERA_HALF_FOV_DEG` | `dual_piper_vision_env_cfg.py:111` | **52.640** |
| `HALF_FOV_DEG` (sweep) | `p05_resolution_sweep.py:241` | **52.640** |
| `method` default | `depth_reduce.py:139` | **`METHOD_CORE_PERCENTILE`** |
| `method` default | `baseline_estimate.py:107` | **`METHOD_CORE_PERCENTILE`** |
| **`POINTING_CONE_HALF_FOV_DEG`** | `dual_piper_teacher_obs.py:49` | **55.0 — the reward cone, untouched** |

---

## 2. ROLL SETTING — checked before the run, as required

| check | result |
|---|---|
| `--max-roll-dev-deg` default | `default=None` (`p3_isaac_replication.py:92`) — **OFF** |
| the screen is gated | `if args_cli.max_roll_dev_deg is not None:` (`:617`) — inert when unset |
| any roll flag in the smoke generator | **none** — the only two `roll` matches are the word "rollout" in a comment (`:329-330`) |
| what the run itself reported | `HORIZON ROLL of the settled HOME posture: +45.6 deg (posture screen OFF -- full +-180 deg draw)` and `roll screen: OFF (full +-180 deg draw)` |
| achieved distribution | dev from home med **72.0**, p95 172.5, max 179.8 deg; **62 % of frames beyond +-45 deg** — identical to Step 11 |

**Nothing from Step 12 leaked.** Step 12's roll work was a read-only diagnostic inside
`eval_v5s.py`; it never touched the generator, and `--max-roll-dev-deg` was last used in
Step 9 as an explicit CLI argument, never as a default.

Neither run was given `--resolution` or `--half-fov-deg` either: the pinned constants **are**
the final triple, so the defaults are the thing under test.

---

## 3. THE GATE COMPARISON — bit-identical

Same commands as Step 11, same seed conventions (the pinned `20260830`), 500 frames, housing
hidden.

| # | gate | Step 11 | **Step 13** | delta | bar |
|---|---|---|---|---|---|
| G1 | 3-D p95 (mm) | 2.2522 | **2.2522** | **0** | <= 6.690 |
| G2 | 3-D med (mm) | 1.0485 | **1.0485** | **0** | <= 4.739 |
| G3 | bearing p95 (deg) | 0.1972 | **0.1972** | **0** | <= 0.3721 |
| G4 | range p95 (mm) | 1.6072 | **1.6072** | **0** | <= 6.444 |
| G5 | mean du (px) | 0.0023 | **0.0023** | **0** | <= 0.15 |
| G5 | mean dv (px) | 0.0097 | **0.0097** | **0** | <= 0.15 |
| G6 | cam pose residual (mm) | 0.7510 | **0.7510** | **0** | <= 1.000 |
| — | early abort (mm) | 1.0485 | **1.0485** | **0** | <= 9.5 |

**8/8 PASS, zero drift.** And beyond the gates:

| | Step 11 | Step 13 |
|---|---|---|
| regime mix CLEAR / PARTIAL / HIDDEN | 0.606 / 0.144 / 0.250 | **0.606 / 0.144 / 0.250** |
| detected | 375/500, 303/303 CLEAR | **375/500, 303/303 CLEAR** |
| live `fx` vs expected, `max\|dK\|` | 85.5066 / 85.5066, 0.00000 | **85.5066 / 85.5066, 0.00000** |
| estimator table (`core_percentile`) | 1.049 / 2.252 / 0.548 | **1.049 / 2.252 / 0.548** |

### Byte-identity, not just agreement

```
smoke  report.json  vs Step 11: BYTE-IDENTICAL
Isaac  report.json  vs Step 11: BYTE-IDENTICAL
```

Both compared key-by-key across the full report objects, not just the headline gates. The
analytic path being identical was expected — it is deterministic given the seed. **The Isaac
path being identical is the stronger result**, because it also exercises the RTX renderer,
PhysX settling and the annotator; reproducing to the last decimal means the whole chain is
deterministic at fixed seed and that nothing in the environment drifted between sessions.

`core_percentile` wins the estimator table again — the fifth independent real-renderer
confirmation, though this one is a re-run rather than new evidence.

---

## 4. OFFLINE SUITE AND CONFIG TREES

**Offline suite: 353 passed** (`pytest src/isaac_so_arm101 --ignore=.../live_detect_test.py`;
that module is the live ROS diagnostic, collected only for its `_test` suffix and needing
`rclpy` — pre-existing, unrelated).

**Config-tree diff, current tree against Step 11's post-change dump**, with per-process
identity noise filtered (`repr`s containing a memory address):

| tree | leaves | raw diffs | substantive |
|---|---|---|---|
| **`v5s`** | 679 | 26 | **ZERO** |
| **`v5r`** | 726 | 29 | **ZERO** |
| `vision` | 832 | 29 | **ZERO** |

`vision` is zero here too — unlike Step 11, where it legitimately showed the three intended
camera changes. Nothing has moved since.

Reward cone still resolved out of the instantiated trees at **55.0**:
`v5s.rewards.left_camera_pointing_cone.params.half_fov_deg`,
`v5r.observations.estimate.estimated_target_position.params.half_fov_deg`.

---

## 5. Harness note

The Isaac launch was wrapped in `timeout -k 10 1800` and **chained on the output file
appearing, not on process exit**, per the standing precedent from the P0.5 sweep's 9-minute
`simulation_app.close()` hang. `report.json` appeared at ~295 s; the process then exited
cleanly on its own at 320 s (`exit_code=0`) — `p3_isaac_replication.py` carries the `os._exit`
fix, so unlike `p05_resolution_sweep.py` it does not hang. No orphaned processes, GPU
compute-apps list empty afterwards.

---

## 6. State and what is next

* **Artefacts added:** `p3_results/smoke_step13/`, `p3_results/isaac_housing_hidden_step13/`,
  `p3_results/p3_step13_hidden.log`, and this handoff. Step 11's `*_final/` artefacts are
  untouched and remain the reference.
* **Changed:** nothing. No source file was edited in this step.
* **Nothing committed** (the Step 12 handoff and the `eval_v5s.py` diagnostic are still
  uncommitted from last session).

**Explicitly still pending, and deliberately not touched here:**

1. **The roll-sampling decision** — tight / full / weighted mix. Step 12 measured that
   `model_399` commands **88.3 %** of samples beyond +-45 deg from home against the
   generator's **62 %**, so the unconstrained draw is the closer of the two and the `roll30`
   variant is the off-distribution one. That is evidence for a decision, not the decision.
2. **P4 main-set generation** — still the one real blocker on the perception student, and
   still with no generator written.
3. `p3_isaac_replication.py`'s **flag-off path** is now, incidentally, verified — this run
   *was* the flag-off path, and it reproduced Step 11 byte-for-byte. The item raised in
   `HANDOFF_STEP11` §6 is closed.
