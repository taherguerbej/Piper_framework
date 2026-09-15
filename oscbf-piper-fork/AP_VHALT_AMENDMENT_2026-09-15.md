# Phase B §8 supplemental amendment — V-HALT

Effective 2026-09-15, before random validation support or any corrected wd1_wt0 policy validation. Authorized by the operator's “ok start then” following the seven-step plan. This standalone supplement avoids modifying the Phase-B document pinned by the running seed-1 session. Its freeze manifest records the exact training plan and analysis sources; the original document and training plan remain historical evidence.

## Exact replacement and scope

Replaces the 2026-09-13 Phase-D EXECUTION amendment §8 items 4–5 ONLY where they prohibit validation-dependent continuation and require all 18 policies. Also conditionally suspends item 6's full-grid selection when V-HALT fails. This is an outcome-dependent, prospectively specified adaptive amendment, motivated by repeated training stagnation and unresolved representation/control questions. It is not a claim that the readability audit proves a mechanism.

Root: `/mnt/data/isaac_so_arm101/p3_results/phaseD/grid_e0_vfwindow_20260914`. Configuration: `wd1_wt0`, final iteration 2000, corrected training seeds 0, 1, 2, none dropped or imported from the old root. Each policy is evaluated once on scene seeds 22345, 22346, 22347 (128 each), using the existing deterministic policy harness and frozen first_stop_v1 scorer. Scene is the paired unit within each policy; training seeds are separate replicates, never pooled into 1152 independent scenes.

Circle and random-direction are the two comparisons. Random uses the frozen SeedSequence([scene_seed, 5151, env_id]) convention; no comparator tuning. New random cells are comparator support, not candidate policies. Verify existing circle's executor/scorer compatibility after the evaluator correction before reading the decision. A/A remains a reported repeatability check, not a replacement for paired intervals.

## Decision, evaluated once

* **PASS:** for every training seed, both policy-minus-circle and policy-minus-random paired Tango 95% lower bounds on correct_stop_at_300 are strictly greater than zero. Continue the original six-configuration grid in its frozen order. No new model/observation/executor changes enter that grid.
* **FAIL:** any of the six valid comparisons has lower bound at or below zero. Stop the other five configurations; do not launch wd0_wt0 automatically. Record their 15 policies as NOT RUN — ADAPTIVE HALT. The reward-weight question remains unanswered. Enter the separately registered diagnostic program.
* **INVALID / INCOMPLETE:** missing/duplicate scenes, incorrect policy/comparator identity or seeds, changed source pins, incompatible executor/evaluator, absent required confirmation, corrupt artifacts or incomplete cells. Do not turn implementation failure into a scientific FAIL. Preserve evidence and resolve the defect before a decision.

Validation is for continuation/selection. **G1 remains the benchmark-only superiority claim on the eventual selected configuration**, even though V-HALT reuses its numerical two-comparator criterion. PASS is not G1 acceptance; FAIL is neither proof of inferiority nor evidence that observations caused failure. On FAIL there is no winner under the original complete-grid selection procedure and no automatic benchmark run. Any revised selection/confirmation requires a new prospective amendment. Previously viewed benchmark comparator trajectories remain historical diagnostic data; no policy is selected using benchmark policy outcomes.

## Boundaries and readiness

Keep reward, PPO, action mapper, horizon, stop, right-arm executor and CLEAR unchanged. Heading-space exploration is a possible later ablation, not a prerequisite repair that silently changes this experiment. Before validation: all three COMPLETE markers and source/output hashes verified, health checks reviewed, analysis sources committed and frozen, validation random support complete, evaluator/comparator confirmation resolved, and pairing verified. The missing corrected seed-1 training is the only GPU session launched during preparation; its supervisor ends after health. Subsequent GPU steps stay serial.

The launcher itself is a pinned historical file and is not edited. Operators must consult the frozen supplemental decision before invoking `next` after validation; the old launcher does not enforce this amendment. Analysis CLI refuses incomplete decision inputs. Do not imply an enforcement mechanism exists in the old launcher.
