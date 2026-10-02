# START HERE — dual-arm Piper: active perception and reaching (internship record, 2026)

**Author:** Mohamed Taher Guerbej (SIGMA Clermont). **Branch to read:** `main` (the latest state; `dev/hw-mainset` is the working branch and points to the same commit at hand-over).
**Status:** closed in simulation, wrap-up in progress. Everything reported here is **Isaac Sim only**. Nothing was measured on the physical rig.

## What the project is
Two AgileX Piper arms share a workspace. One arm carries a ZED camera on its wrist and must find a target hidden behind leaves. The other arm then reaches it.
The pieces are a perception student (`isaac_so_arm101/`, Isaac Lab), a search policy and a reach policy (RL, rsl_rl), and a certified dual-arm
operational-space controller with control-barrier functions (`oscbf-piper-fork/`, OSC/CBF) that executes every motion. The headline result is a closed
find → remember → return → verify → reach pipeline. The negative result is that RL on deployable observations did not beat undirected exploration.

## Read in this order (about 30 minutes)
1. [`isaac_so_arm101/CONTRIBUTIONS.md`](isaac_so_arm101/CONTRIBUTIONS.md) — the six claims the evidence supports, each with the limitation that bounds it.
2. [`isaac_so_arm101/LIMITATIONS.md`](isaac_so_arm101/LIMITATIONS.md) — what the record does not support.
3. [`isaac_so_arm101/RESULTS_REGISTER.md`](isaac_so_arm101/RESULTS_REGISTER.md) — one row per number, with its pool, plant, owning step and provenance.
   §G lists every retracted or corrected claim.
4. [`isaac_so_arm101/PROJECT_STATE_FINAL_2026-09-30.md`](isaac_so_arm101/PROJECT_STATE_FINAL_2026-09-30.md) — audited state of the code, runs and dependencies.

Every number in the register points to a `HANDOFF_STEP*.md` file in `isaac_so_arm101/`, which describes how it was produced.
Every comparison has a pre-registration (`*_PREREG_*.md`) committed before its runs.

## Map of the repository
| folder | what is in it |
|---|---|
| `isaac_so_arm101/` | Isaac Lab tasks, training scripts, perception (student, labels, spec), project documents, handoffs and preregistrations |
| `isaac_so_arm101/p3_results/` | result readouts: logs, JSON, CSV, overlays. Raw video frames and `*.npz` arrays are not in git |
| `oscbf-piper-fork/` | the OSC/CBF controller, `oscbf/dual_arm/` (dual-arm executor and active-perception code), `oscbf/robot_ops/` (hardware operator package) |
| `oscbf-piper-fork/artifacts/` | run scripts, manifests and readouts per experiment, and the D2 demo videos (two runs, wrist and third-person views) under `d2_2026-09-16/video/` |
| `Dual_arm_deployment/`, `environments/` | sim-to-real deployment notes; conda environment files |
| `RUN_DEMO.md`, `run_demo.sh` | how to run the frozen sim-v1 demo (needs the checkpoints below) |

## Frozen points
| tag or branch | what it freezes |
|---|---|
| `sim-v1-phase1b-closed-2026-09-05` | search, latch and reach end to end (the RUN_DEMO result) |
| `d2-usable-view-v2-closed-2026-09-16` | the D2 pipeline on the original plant |
| `pipeline-closed-vel15-2026-09-16` | the D2-2 pipeline closed on the corrected plant (the headline pipeline result) |
| `wrapup-manifest-2026-09-30` | the wrap-up record: final state, register, contributions, limitations and the freeze manifest |

## What is not in this repository
Model checkpoints and datasets are kept out of git. A copy is held by the author, in an off-disk backup verified by sha256 on 2026-09-30.
Ask the author for them. Check any copy you receive against these hashes:

| artefact | path in the tree | sha256 |
|---|---|---|
| search policy v5-S | `isaac_so_arm101/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt` | `fce2dd83491e714a6f299b63c2eb62c512e18eb75abb5948b19d223a4ab5113a` |
| reach policy v5-R | `isaac_so_arm101/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt` | `cd57bc428e1db8177c6f3e98b70d388328d30096cf9ce21064c518b5100cb346` |
| sim-v1 perception student | `isaac_so_arm101/p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt` | `b729da9e9f6636ec53afe526bf0186fa9e623aa50cce14fea3ab16b99b564a08` |
| active-perception student | `isaac_so_arm101/p3_results/ap0/student_retrain/phasec_seed20260901/phaseC_seed20260901_selected.pt` | `c6dec4dc81217bfe017eb50b84e55e39fac80dbbd36df2ee3638b01d18b81de5` |
| training datasets | `datasets/p4/pilot_5k_ld1` (72 MB), `datasets/p4/ap0b_leafmix_5k` (49 MB), outside the repo folders | per-file hashes in `isaac_so_arm101/PROJECT_STATE_FINAL_2026-09-30.md` §5 |

Reading the results needs none of these. Re-running any experiment needs them.

## Open at hand-over
- The single-seed RL replication on the corrected plant (vel15-RL seed 0) was pre-registered, built and gated, but never completed.
  It was launched twice, and the second run stopped at iteration 194 of 2000 when the machine was powered off. No validation cell was run.
  Whether the negative RL result holds on the corrected plant is therefore untested. See `isaac_so_arm101/LIMITATIONS.md` item 3.
- The hardware path has an open fault: joint feedback reads all zeros after a reset from standby. See `LIMITATIONS.md` item 1.
