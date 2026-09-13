# HANDOFF — AP coupled execution v1/v1.1 shelved: what the uncommitted code is, what it proved, and how to pick it up again

**2026-09-12, `dev/hw-mainset`, HEAD `ebc642330`.** Executes item A0 of
`/mnt/data/isaac_so_arm101/AP_PLAN_SHARPENED_2026-09-12.md` §2 Phase A ("write a handoff for the
uncommitted coupled-execution code in `oscbf-piper-fork` and shelve it"). The code stays
**uncommitted on purpose**; this document is the record that lets it be shelved without loss.

**CPU only.** No Isaac, renderer, CUDA, hardware, PyBullet replay, training or dataset step was run.
No existing file was edited; this is the only new file. Everything below was re-verified today from
the working tree, not copied from the earlier handoffs.

Scope note: the brief that commissioned this document described a 2026-09-10 snapshot (325/189/191
lines, "16 passed", simulation "not started"). The tree on disk is the **2026-09-12 v1.1 revision**
(415/219/248 lines, 21 passed, six PyBullet fixtures run). §1 records the differences so nobody
resumes from the stale description.

---

## 0. The verdict in one table

| question | answer | where |
|---|---|---|
| does the CPU half of the contract pass on the tree as it stands? | **yes** — `test_ap_coupled.py` **21 passed in 2.80 s**; the full command trial06 recorded gives **88 passed** (21 + 6 + 8 + 8 + 29 + 16) | §3, §4.1 |
| is the simulation half "not started"? | **no.** The contract's declared smoke backend is PyBullet DIRECT, and all six fixtures (five + the 1:1 vs 10:1 pair) ran to 120/120 ticks in trial06 with zero modelled-margin violations. What has **not** started is the live **Isaac** integration | §4.2, §4.3 |
| is the code on disk the code trial06 validated? | **yes** — 154/154 source hashes in `artifacts/ap_coupled_v1_1_2026-09-12_trial06/manifest.json` match the working tree; trial03 differs on exactly the five v1.1-revised files | §4.2 |
| is the `dual_config.py` diff safe to leave in the tree? | **yes** — defaults reproduce the legacy objective bit-exactly (snippet run today, §7); `relax_cbf=True, solver_tol=1e-3` are CBFpy 0.0.1's own defaults, so passing them explicitly is a no-op; no existing caller passes the new kwargs | §7 |
| relationship to the plan | integrated plan §12.3 (weighted QP) + §12.4 (HOLD after yield) + §13 items 1–2, started early, with an *unqualified* first pass at §13 items 6, 8, 9 in fixture form; the sharpened plan defers all of it until **A3/F2** shows the inter-arm constraint is ever active in AP episodes | §5 |
| what blocks the Isaac half | **the dependency gap, not CUDA**: the Isaac `.venv` has no `jax`, `cbfpy`, `qpax` or `pybullet`; but `torch.cuda.is_available()` is **True** there and `nvidia-smi` lists the RTX 5070 — the prior handoffs' "no accessible CUDA device" was a property of that session's process | §4.3, §10 |
| what is qualified by trial06 | only that the command path retains ≈21 µm of modelled margin on three constrained fixtures; **no** operational weight, **no** tracking-invariant, **no** stop-response qualification, **no** AP recovery score | §4.2 |

---

## 1. What the brief assumed vs what is on disk

| item | brief said | on disk (verified 2026-09-12) |
|---|---|---|
| dates | 2026-09-10 13:31–13:38 | `dual_config.py` 09-10 13:26; the other five **09-12 16:23–16:35** (v1.1 revision) |
| `ap_coupled.py` | 325 lines | **415** |
| `ap_isaac_bridge.py` | 189 lines | **219** |
| `test_ap_coupled.py` | 191 lines, 16 passed | **248 lines, 21 passed** (17 functions; two are parametrised ×4 and ×2) |
| contract | "v1" | `AP_EXECUTION_CONTRACT_v1.md` carries v1.1 revisions dated 09-12 (lines 19–28, 101–141); `ap_execution_v1.json:2` says `"ap_coupled_v1.1"` |
| files in the work | six | **nine** uncommitted code/contract files plus 141 MB of trial artifacts (§8) — `ap_coupled_smoke.py`, `tests/test_ap_isaac_bridge.py` and `artifacts/` were not in the brief |
| simulation scope | not started | six PyBullet fixtures ran (trial01 → trial06); Isaac live path not started |
| "§12.3 / §13" | attributed to `AP_PLAN_SHARPENED` | those sections are in `/mnt/data/isaac_so_arm101/HANDOFF_AP_INTEGRATED_PLAN_2026-09-12.md:444-525`; the sharpened plan's relevant lines are 51 (A0), 53 (A3/F2) and 104 |

No record of a "16 passed" run exists on disk (`grep -rn "16 passed"` over `artifacts/` and the repo
`*.md` returns nothing); the earlier full-suite logs say 86 (trial03) and 88 (trial06).

## 2. What the code implements, module by module

All paths under `/mnt/data/oscbf-piper-fork/`. Joint order everywhere is left J1–J6 then right J1–J6,
rad and rad/s (`ap_execution_v1.json:7-8`).

### 2.1 `oscbf/dual_arm/ap_execution_v1.json` — the machine contract
41 lines. Fixed numbers the executor reads at runtime through `contract()`: physics dt 1/60, nominal
policy dt 1/30, bridge gain K=5, velocity cap 0.15 rad/s, `hold_gain` 2.0, command age ≤ 0.05 s,
state age ≤ one tick, HOLD-yield enter/exit thresholds 1e-5 / 2e-6 rad/s with 2 quiet ticks, solver
tol 1e-7 on the QPax **implicit** backend, residual tolerance 1e-6, `relax_cbf: false`, margins
0.03 m inter-arm / 0.05 m table, alpha gain 15, joint-limit factor 0.9, weights tested [1,1] and
[10,1], default [1,1]; smoke = PyBullet DIRECT, N=1, ≤120 ticks, five named fixtures (`:39`).

### 2.2 `oscbf/dual_arm/ap_coupled.py` — the executor (415 lines, no hardware or Isaac imports)
Public entry points:
* `contract()` `:20` — loads the JSON above.
* `vector(value, name, size=12)` `:24` — the only input validator; raises `ValueError` on shape/non-finite.
* `Rows(G, h, names)` `:32` frozen dataclass of inequality rows `G u <= h`, `Rows.empty()` `:44`,
  `stack_rows(*rows)` `:48`.
* `Nominal(velocity, timestamp, source)` `:54`; `Phase` `:60` = ACQUIRE/HIDDEN/PARTIAL/VERIFY/REACH/PAUSED;
  `FilterFailure(RuntimeError)` `:69`.
* `_qp_solver(tolerance)` `:73` — `lru_cache`d `jax.jit` of `qpax.solve_qp(..., backend="i", max_iter=100)`.
* `StrictCoupledFilter(cfg, names=None)` `:81` — refuses `relax_cbf=True`, refuses non-x64 JAX,
  requires n=m=12. Methods: `position_rows(measured, base, dt)` `:105` (the v1.1 accumulated-target
  rows `G u <= alpha(h) − G(base−q)/dt`), `check_state(q)` `:117` (nonlinear barrier ≥ −1e-9),
  `warmup(q)` `:123` (compiles 32/64/128-row shapes), `__call__(q, nominal, extra=Rows.empty()) → (u, info)`
  `:131`: asserts the last 24 CBFpy rows are the velocity box, takes the analytic unconstrained
  minimiser when feasible (`:147-151`, zero duals, before iteration), otherwise drops only rows
  provably redundant over the velocity box (`:157-159`), pads to a power of two, solves, then
  re-checks **all** original rows, KKT ≤ 1e-6, duals ≥ −1e-7 (`:169-176`). `info` carries G, h,
  residual, active names, duals, iterations, `analytic_minimizer`, `solver_rows`, latency.
* `PositionBridge(writer, lo, hi, dt=1/60, gain=5., velocity_max=.15, max_lead=.05, target_representation=None)`
  `:187` — imports the **training** `bridge_position_target` by inserting
  `/mnt/data/isaac_so_arm101/src` into `sys.path` (`:204-207`, hard-coded). `reset(measured)` `:210`,
  `bounds(measured) → Rows` `:213` (24 rows: inverse-target envelope ∩ integrated-target joint
  envelope ∩ 0.05 rad lead leash ∩ velocity cap), `prepare(measured, velocity) → (desired, target, realized)`
  `:227` (fails if D2 clipped, if outside the envelope, re-derives the velocity from the represented
  target), `apply(target)` `:247` (fails unless the sink echoes the target to 1e-9), `stop(measured)` `:255`.
* `CoupledExecutor(safety_filter, bridge)` `:260` — one per environment. `reset(measured, phase=ACQUIRE)`
  `:273` (cannot reset into REACH); `tick(measured, state_time, now, *, left=None, right=None, phase=None,
  accepted=False, view_valid=True, extra=Rows.empty(), target_validator=None) → dict` `:283`:
  monotonic/age checks `:293-297`, handover/pause state machine `:299-308`, held-arm anchor update
  only from the **next measured** state `:311-318`, HOLD nominal `= clip(2·(anchor−q))` `:323`, source
  checks `:327-334`, row assembly (bridge bounds + caller `extra` + v1.1 position rows + lead-corrected
  `range_*` rows) `:335-344`, filter → bridge → final residual check → nonlinear target check →
  caller validator → write `:345-352`, yield bookkeeping `:353-361`. Any exception latches `self.fault`,
  commands the measured position through the sink once (`:366-372`), and re-raises as `FilterFailure`.
* `isaac_base_offsets(urdf) → [xyz_left, xyz_right]` `:375` — parses `left_base_joint`/`right_base_joint`,
  rejects rotated or non-zero-height bases (`:383-384`).
* `piper_filter(weights=(1.,1.)) → (filt, lows, highs, offsets)` `:389` — builds `DualPiperFullConfig`
  from the Isaac URDF offsets (hard-coded path `:395`), non-mirrored `load_piper(with_collision=True)`
  for **both** arms, contract margins, `relax_cbf=False`, and labels barrier rows via
  `filter_diag.barrier_layout` `:403-408`; returns the 0.9-factor joint envelope.

### 2.3 `oscbf/dual_arm/ap_isaac_bridge.py` — the opt-in Isaac seam (219 lines, no Isaac import at module scope)
* `validate_range_target(rows)` `:16` — nonlinear target must stay inside the range band.
* `range_rows(position, target, Jv, initial_range, fraction=.05, alpha=4.) → Rows` `:22` — two signed
  range barriers on the left arm (`dR/dt = −dir·Jv·q̇_left`).
* `IsaacCoupledAdapter(env, safety_filter, lo, hi, *, range_provider, reacher=None, osc=None,
  left_term="left_arm_action", gain=None, velocity_max=None, max_lead=.05)` `:45` — refuses a missing
  range provider or a second owner, checks articulation joint order and that the action term's bridge
  period equals `env.physics_dt`, builds one `PositionBridge` per env whose writer calls
  `set_joint_position_target` and **reads back** `joint_pos_target` (`:68-79`), warms the filter and the
  range provider, then monkey-patches `env.action_manager.process_action / apply_action / reset`
  (`:100-102`). `now()` `:104` = `_sim_step_counter · physics_dt`; `apply_action()` `:123` runs every
  executor each physics tick, derives the left nominal from the legacy term's `processed_actions`
  (`:131`), calls the reacher only after acceptance, and on any exception stops **all** envs (`:154-159`);
  `uninstall()` `:161`.
* `FrozenV5RSource(robot, offset_right, policy_path, estimate_provider, gain=5., velocity_max=.15)` `:166`
  — CPU TorchScript inference through the existing `V5RObsBuilder`/`to_q_des_right`, JIT-compiled
  link6-origin FK, warmed on zeros; `__call__(env_id, q, now) → Nominal` `:194` caches the target for
  one 1/30 s policy period; `reset(env_id)` `:216`.

### 2.4 `oscbf/dual_arm/ap_coupled_smoke.py` — the PyBullet fixture runner (284 lines; not in the brief)
`prepare(out)` `:70` writes `manifest.json` (SHA-256 of ~150 sources), `fixtures.json`,
`geometry_audit.json`; `run(out)` `:172` replays the six fixtures on `BulletPlant` `:132` (PyBullet
DIRECT, position motors, Isaac URDF) and refuses changed hashes or an existing results dir. CLI
`--prepare|--run <out_dir>` `:281`.

### 2.5 `oscbf/dual_arm/dual_config.py` — the modified tracked file
See §7.

## 3. The tests, one line each

`oscbf/dual_arm/tests/test_ap_coupled.py` — 17 functions, 21 collected items, a `LinearConfig`
CBFConfig double (`:16`) with one barrier `q[6] − q[0] + sep ≥ 0`, and a module fixture of filters at
weights 1:1 and 10:1 (`:31`).

| # | test | asserts |
|---|---|---|
| 1 | `test_analytic_coupled_priority` `:49` | with the separation row active, both arms move `w·0.1/(w+1)`: 0.05 at 1:1, 0.0909 at 10:1; `inter_arm` reported active |
| 2 | `test_unconstrained_weighted_nominal_and_hold` `:57` | far from the barrier, filtered == nominal and the held right arm stays at 0, both weights |
| 3 | `test_right_limit_forces_left_change` `:66` | a ±0.001 rad/s right cap in `extra` forces the left below 0.001 too at 10:1; `right_limit` active |
| 4 | `test_joint_wall_does_not_move_right` `:74` | a left-only wall row leaves the right arm at |u| < 1e-6; `inter_arm` not active |
| 5 | `test_yielding_hold_retains_measured_posture` `:84` | the anchor updates only from the next **measured** state, never from the prediction; unrelated 0.001 rad tracking error does not move the anchor; yielding clears after quiet ticks |
| 6 | `test_phase_handover_and_view_loss_keep_filter` `:103` | ACQUIRE→HIDDEN→PARTIAL→VERIFY keep right HOLD; `accepted=True` gives `["HOLD","v5-R"]`; `view_valid=False` gives PAUSED with both HOLD; the filter was called all 6 ticks |
| 7 | `test_reach_cannot_bypass_acceptance` `:118` | `phase=REACH` without acceptance raises |
| 8 | `test_bridge_shared_and_no_postfilter_clamp` `:124` | `bridge.shared_bridge is bridge_position_target` (training function identity); a 0.2 rad/s command is rejected as clipped; realised velocity == filtered and target == filtered/60 |
| 9–12 | `test_failure_stops_and_latches[state,nominal,infeasible,solver]` `:135` | each fault writes exactly the measured position, sets `fault`, and the next tick raises "Latched fault" |
| 13 | `test_sink_cannot_silently_change_filtered_command` `:154` | a writer echoing 0.5× the target latches a fault |
| 14 | `test_reset_isolation` `:165` | resetting executor A does not touch executor B's phase/anchor |
| 15 | `test_isaac_offsets_are_not_deployment_defaults` `:173` | the Isaac URDF gives left (0,+0.15,0), right (0,−0.15,0) |
| 16 | `test_real_config_weights_and_legacy_defaults` `:178` | real `DualPiperFullConfig` defaults: P == I, q == −u_des, `relax_cbf is True`; 10:1 scales q; (0,1), (nan,1), (−1,1), (1,) raise on `arm_weights` |
| 17 | `test_target_representation_rechecked_before_write` `:194` | a representation that shifts the target 0.01 rad is caught by the final residual check; only the stop was written |
| 18–19 | `test_invalid_measurement_cannot_fabricate_stop_state[nan,inf]` `:208` | a non-finite measurement faults **without** writing any stop target (backend watchdog required) |
| 20 | `test_accumulated_target_cannot_cross_barrier_even_with_feasible_velocity` `:218` | the trial03 regression: velocity rows pass but the D2-integrated target crosses separation → v1.1 faults, writes only the stop |
| 21 | `test_box_reduction_matches_unreduced_qp` `:235` | 200 provably-redundant rows are dropped (solver sees 32 rows), the solution matches the unreduced QP to 1e-6, and all 200 rows are still in the logged residual |

`oscbf/dual_arm/tests/test_ap_isaac_bridge.py` — 5 functions, 6 items, an `Articulation` double
(`:11`): `test_physics_owner_readback_and_async_reset[float32,float64]` `:39`,
`test_adapter_rejects_duplicate_owner_and_missing_range` `:63`, `test_range_derivative_signs` `:75`,
`test_frozen_v5r_inference_and_policy_cadence` `:84`,
`test_adapter_handover_and_view_loss_do_not_call_inactive_policy` `:107`. **6 passed in 2.91 s** today.

## 4. The contract's two scopes and where each stands

### 4.1 CPU scope (`AP_EXECUTION_CONTRACT_v1.md:82-84`) — DONE
"analytic weighted separation, unconstrained nominal identity, equal-weight defaults, right limits,
non-inter-arm blockage, yielding anchor timing, handover/pause, bridge identity and clipping checks,
source/state faults, infeasibility and reset isolation" map onto tests 1–14 above; v1.1 added 17–21.

Result lines, run today from `/mnt/data/oscbf-piper-fork`:
```
env -u PYTHONPATH /mnt/data/miniconda3/envs/oscbf/bin/python -m pytest oscbf/dual_arm/tests/test_ap_coupled.py -q -p no:cacheprovider
→ 21 passed in 2.80s

env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m pytest oscbf/dual_arm/tests \
  /mnt/data/isaac_so_arm101/src/isaac_so_arm101/bridge/tests -q --tb=short -p no:cacheprovider
→ 88 passed, 1 warning in 5.34s
```
(`env -u PYTHONPATH` is required: ROS on `PYTHONPATH` breaks pytest with a missing `lark`.)

### 4.2 Simulation scope (`:86-95`) — DONE on the declared backend (PyBullet), with the claims bounded
The contract fixes "N=1, ≤120 ticks: free, inter-arm blocked with room to yield, right-limited, left
joint wall, handover/view loss; compare only 1:1 and 10:1 on the inter-arm fixture" — six runs. Trial
history under `artifacts/` (all 2026-09-12, manifests timestamped UTC):

| trial | code | outcome |
|---|---|---|
| `ap_coupled_v1_2026-09-12_trial01` | v1, QPax **explicit** backend | all six rejected before any physics tick: `converged=False` with small residuals (internal slack/dual floor) |
| `…_trial02` | v1, 1e-9 implicit tol | static preparation only, no `results/` — a CPU case failed the tighter tolerance |
| `…_trial03` | v1, implicit 1e-7 | free, joint_wall, handover complete; **inter_arm_equal, inter_arm_left10, right_limited stop at tick 101** — measured barrier −1.59/−1.59/−1.70 µm, target −17.8 µm; median filter 41–51 ms; `REPORT.md` |
| `ap_coupled_v1_1_2026-09-12_trial04` | v1.1 lead-aware rows | 6/6 × 120 ticks, no fault |
| `…_trial05` | + row labels + policy/FK warmup | 6/6; exposed 164–176 ms first-tick camera-Jacobian compile |
| `…_trial06` | + range/Jacobian warmup | **6/6 × 120 = 720 ticks, 0 margin violations**; min barrier 21.5 / 21.5 / 21.3 µm on the three constrained cases, 1.2e-8 rad on joint_wall's tightest joint row; median solve ≈1 ms; handover **4/120 callbacks over 16.67 ms, max 23.68 ms**; `REPORT.md`, `verification.json` |

`fixtures.json` is byte-identical across trial03/04/06 (SHA-256 `f108ce85…`), so trial06 is a replay
of the exact starts, commands, bands and weights that failed in trial03. All 154 source hashes in
trial06's `manifest.json` match today's tree; trial03's manifest differs on exactly `ap_coupled.py`,
`ap_isaac_bridge.py`, `ap_coupled_smoke.py`, `ap_execution_v1.json`, `AP_EXECUTION_CONTRACT_v1.md`.

What trial06 does **not** establish (its own REPORT says so and I found nothing to add): no
operational weight — the inter-arm rows are active on 31 ticks in each constrained case and the range
rows dominate, so 1:1 vs 10:1 differ only slightly (v1 measured mean right correction 1.0755e-4 vs
1.0804e-4 rad/s); the ≈21 µm retained margin is a regression-fix, not a buffer; the handover fixture
still peaks at **0.150602 rad/s measured against a 0.15 rad/s command cap** with 6.19 mrad
max tracking error; the 20-tick stop-observation branch never activated; the modelled proxy and
PyBullet geometry are different models (simulator surface distance stayed ≈87.8 mm while the proxy
crossed its margin in trial03).

### 4.3 The Isaac live integration — NOT STARTED, and the blocker is misrecorded upstream
`IsaacCoupledAdapter` has only ever run against the `Articulation` double. The two earlier handoffs
and both REPORTs say the Isaac venv "has no accessible CUDA device and lacks JAX/CBFpy". Checked today
from this shell without launching Isaac:

* `/mnt/data/isaac_so_arm101/.venv/bin/python`: `jax`, `cbfpy`, `qpax`, `pybullet` **missing**;
  `torch 2.7.0+cu128`, **`torch.cuda.is_available() == True`**; `nvidia-smi -L` lists the RTX 5070.
* `/mnt/data/miniconda3/envs/oscbf`: `cbfpy 0.0.1`, `qpax 0.1.3`, `jax/jaxlib 0.4.30`, `pybullet 202010061`,
  `torch 2.12.0+cu130` with CUDA.

So the real gate is: the filter's JAX/CBFpy/QPax stack does not exist inside the Isaac process. Either
install those three into the Isaac `.venv` (untested; JAX 0.4.30 alongside torch cu128 is the risk) or
run the filter out-of-process. Nothing in the code chooses.

## 5. Where this sits in the plan, why it is shelved, how to resume

**Integrated plan** (`/mnt/data/isaac_so_arm101/HANDOFF_AP_INTEGRATED_PLAN_2026-09-12.md`):
§12.3 (`:444-469`) is the weighted objective this code implements, with "1:1 versus 10:1 … a hypothesis,
not a validated setting"; §12.4 (`:471-477`) "latch HOLD to the yielded posture" is the yielding HOLD
of `ap_coupled.py:311-318`; §12.5 (`:479-495`) is the reconciliation list v1.1 partly addressed
(position-vs-velocity semantics, timestep, tracking error, final executed command) and partly did not
(latency deadline, velocity-limit enforcement, collision-geometry coverage). §13 (`:497-525`): items
**1** (coupled filter with right HOLD) and **2** (left-only avoidance with right HOLD) are what the CPU
tests + free/joint_wall fixtures exercise; the inter-arm fixtures touch items 6 (equal vs left-priority
weights), 8 (HOLD relatch after yield) and 9 (handover from yielded posture) but none is *validated* in
§13's sense — no recovery success, no "useful left-camera feasibility" measure, no matched right-fixed
control. Phase E items 24–28 (`:577-585`) are therefore "started, not passed".

**Sharpened plan** (`AP_PLAN_SHARPENED_2026-09-12.md`): A0 (`:51`) is this document; A3 (`:53`) defines
**F2** = `inter_arm_min`, `inter_all_min`, `cbf_env` activity across all AP cells; and `:104` fixes the
condition: "coupled OSCBF + right-arm yielding only if F2 shows the constraint is ever active". Until F2
returns a positive verdict this code has no consumer.

**Shelving decision.** Left uncommitted on purpose: committing would put a 12-DOF executor, an
action-manager monkey-patch and 141 MB of trial artifacts onto `dev/hw-mainset` ahead of the
measurement that decides whether they are needed. The `dual_config.py` diff is the one piece that could
be committed independently (§7); that is a call for Taher, not made here.

**Resume recipe** (in this order):
1. Read `AP_EXECUTION_CONTRACT_v1.md` (v1 + v1.1 sections), then
   `artifacts/ap_coupled_v1_1_2026-09-12_trial06/REPORT.md`, then this file's §6.
2. Run the two test commands in §4.1; expect 21 and 88.
3. To replay the fixtures (CPU, ~minutes), from `/mnt/data/oscbf-piper-fork` into a **fresh** directory:
   `env -u PYTHONPATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 /mnt/data/miniconda3/envs/oscbf/bin/python -m oscbf.dual_arm.ap_coupled_smoke --prepare artifacts/<new>` then the same with `--run`. The runner
   refuses changed source/fixture hashes and an existing `results/`; read `results/summary.json`
   `fault` fields, not the exit code.
4. Fixture list: `free`, `inter_arm_equal` [1,1], `inter_arm_left10` [10,1], `right_limited` [10,1],
   `joint_wall` [10,1], `handover_and_view_loss` [10,1] (weights from `results/summary.json`).
5. Only after F2 is positive: the Isaac gate of §4.3, a real state-aligned `range_provider`, supervisor
   wiring for `accepted`/`view_valid`, per-joint lead/effort bounds, float32 targets near the real Piper
   barriers, and the §13 measurements.

## 6. Geometry and numerical traps the contract records (so nobody rediscovers them)

1. **Base-transform sign convention is opposite between Isaac and deployment.** Isaac URDF
   `dual_piper.urdf:13` left `xyz="0 0.15 0"`, `:393` right `xyz="0 -0.15 0"`. Deployment defaults
   `dual_config.py:36-37` are `OFFSET_LEFT=(0,-0.15,0)`, `OFFSET_RIGHT=(0,+0.15,0)`. Per-arm barriers are
   offset-independent, so building `DualPiperFullConfig` with defaults for an Isaac scene fails
   **silently except in the inter-arm rows** (the arms are swapped in world frame). `isaac_base_offsets`
   reads the URDF; test 15 pins it. The factory also rejects `rpy≠0` or `z≠0` bases (`ap_coupled.py:383`)
   because the table barrier assumes local z == world z (`dual_config.py:19-21, :114-117`).
2. **17 dense spheres per arm, not 12.** Measured today: `load_piper(with_collision=True).link_collision_data`
   → (17, 4); `link_self_collision_data` → (12, 4). The "12-sphere" comments at `dual_config.py:7`,
   `manipulator.py:941` and the `sim_to_real/run_filtered_random*.py` headers describe the dense model
   and are stale. Inter-arm pairs are 17×17 = 289. The dense set includes a hand-fit **camera proxy on
   both arms** although the Isaac asset carries one camera (left). Mount/mesh/carried-object coverage is
   **not** established by any test here (`AP_EXECUTION_CONTRACT_v1.md:67-69`).
3. **The mirrored right camera is not imported.** Deployment's right bracket is flipped 180°
   (`zed_mirrored=True` in the deploy stack); the contract (`:70-71`) requires the non-mirrored
   single-arm model for both arms in the Isaac audit and `piper_filter` does exactly that
   (`ap_coupled.py:397`). Do not swap in the deployment right-arm model without re-auditing.
4. **QPax backend and tolerance.** The explicit backend (`"e"`) returns `converged=False` on the full
   matrix even with small residuals (trial01); `1e-9` on the implicit backend also fails at degenerate
   zero-motion boundaries (trial02); the working point is implicit, 1e-7, with independent KKT/primal
   checks at 1e-6 (`ap_coupled.py:77-78, :174-176`). CBFpy 0.0.1's kwarg is `relax_cbf`, not the newer
   `relax_qp` (`contract:14`). `JAX_ENABLE_X64=1` must be set **before** the filter is constructed (`:90`).
5. **Velocity rows alone are not enough with a position actuator.** The D2 bridge integrates the target
   from the *previous applied target*, so `G u <= h` at the measured q does not bound the measured→target
   displacement; trial03 crossed the margin on every constrained fixture with every velocity row
   satisfied. v1.1's `position_rows` and the pre-write nonlinear check are the fix; test 20 is the
   regression. Endpoint admissibility still says nothing about the intervening plant trajectory.
6. **Hard-coded absolute paths**: `ap_coupled.py:204` (`/mnt/data/isaac_so_arm101/src` inserted into
   `sys.path`), `:395` (URDF), and `test_ap_coupled.py:174`. The module is not relocatable as is.
7. **HOLD is nominal, not mechanical**: the free fixture shows ≈9.6e-6 rad right displacement with zero
   optimiser correction (trial03 REPORT). And the nominal 0.15 rad/s cap is not a measured-speed cap
   (0.150602 rad/s in the handover fixture).

## 7. The `dual_config.py` diff — why it is safe in the working tree

`git diff` (HEAD `ebc642330`, last commit touching the file `e23ebbe15` 2026-08-04): three kwargs added
to `DualPiperFullConfig.__init__` `:50` — `arm_weights=(1.0, 1.0)`, `relax_cbf=True`, `solver_tol=1e-3`
— validated at `:51-55` (two finite positive values, repeated per DOF into `self._weights`), forwarded
to `CBFConfig.__init__` `:80-81`, and used in `P` `:93-94` (`diag(weights)`) and `q` `:96-97`
(`−weights·u_des`). Nothing else in the file changed.

Why legacy behaviour is unchanged:
* `CBFConfig.__init__` in the installed cbfpy 0.0.1 has signature
  `(n, m, u_min=None, u_max=None, relax_cbf=True, cbf_relaxation_penalty=1000.0, solver_tol=0.001, init_args=())`
  (read via `inspect.signature` today) — the diff passes those two defaults explicitly, a no-op.
* With `arm_weights=(1,1)`, `diag(ones)` is `eye(12)` and `−ones·u_des` is `−u_des`, exactly.
* No existing caller passes the new kwargs: `visual_track_task.py:122`, `dual_policy_deploy.py:496`,
  `run_dual_cam.py:68`, `run_dual_filtered.py:115`, `dual_policy_record_replay.py:92`,
  `tests/test_joint_limit_override.py:83-84`. Only `ap_coupled.py:398` and test 16 use them.

The one-line check, **run today** with the oscbf env (no ROS or hardware import needed —
`load_piper` is pure JAX/numpy):
```
cd /mnt/data/oscbf-piper-fork && env -u PYTHONPATH /mnt/data/miniconda3/envs/oscbf/bin/python -c "
import numpy as np, jax.numpy as jnp
from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_config import DualPiperFullConfig
r=load_piper(); c=DualPiperFullConfig(r,r); g=np.random.default_rng(0); u=g.standard_normal(12); z=g.standard_normal(12)
assert np.array_equal(np.asarray(c.P(jnp.asarray(z),jnp.asarray(u))), np.eye(12))
assert np.array_equal(np.asarray(c.q(jnp.asarray(z),jnp.asarray(u))), -u)
print('LEGACY OBJECTIVE UNCHANGED', c.relax_cbf, c.solver_tol, c.arm_weights)"
```
Result: `LEGACY OBJECTIVE UNCHANGED True 0.001 (1.0, 1.0)` — both `np.array_equal` assertions pass
(bit-exact, not `allclose`), `u_max` still 0.3 rad/s.

Two cosmetic things the diff did **not** touch and that are now stale: the docstring lines `:7`
("dense 12-sphere model") and `:24` ("Identity objective (P = I)" — true only at default weights).
The pre-existing `objective="identity"` kwarg `:47, :69` is stored and never read; unchanged.

## 8. Files

Uncommitted, all under `/mnt/data/oscbf-piper-fork/` (git root `/mnt/data`, branch `dev/hw-mainset`):

| file | status | role |
|---|---|---|
| `AP_EXECUTION_CONTRACT_v1.md` | untracked, 142 lines | human contract, v1 + v1.1 revisions |
| `oscbf/dual_arm/ap_execution_v1.json` | untracked | machine contract, `"ap_coupled_v1.1"` |
| `oscbf/dual_arm/ap_coupled.py` | untracked, 415 lines | filter / bridge / executor / factory |
| `oscbf/dual_arm/ap_isaac_bridge.py` | untracked, 219 lines | range rows, Isaac adapter, frozen v5-R source |
| `oscbf/dual_arm/ap_coupled_smoke.py` | untracked, 284 lines | PyBullet fixture preparer/runner |
| `oscbf/dual_arm/tests/test_ap_coupled.py` | untracked, 248 lines | 21 items |
| `oscbf/dual_arm/tests/test_ap_isaac_bridge.py` | untracked, 128 lines | 6 items |
| `oscbf/dual_arm/dual_config.py` | **modified** tracked | per-arm weights, `relax_cbf`, `solver_tol` |
| `artifacts/ap_coupled_v1_2026-09-12_trial0{1,2,3}/`, `artifacts/ap_coupled_v1_1_2026-09-12_trial0{4,5,6}/` | untracked, **141 MB, NOT gitignored** (`git check-ignore` exit 1) | manifests, fixtures, NPZ traces, REPORTs |
| `HANDOFF_AP_coupled_executor_2026-09-12.md`, `HANDOFF_AP_coupled_executor_v1_1_2026-09-12.md`, `PROMPT_NEXT_AP_position_actuator_contract_2026-09-12.md`, `PROMPT_NEXT_AP_coupled_executor_and_nominal_hold_2026-09-10.md`, `AP_IMPLEMENTATION_STEPS_2026-09-10.md` | untracked | the earlier session's own record; the two handoffs are superseded by this one on the CUDA point (§10) but remain the source for trial-level detail |
| `HANDOFF_AP_COUPLED_EXECUTION_v1_shelved_2026-09-12.md` | this file | |

Dependencies outside the repo that the code and fixtures pin by hash: the Isaac URDF
`/mnt/data/isaac_so_arm101/src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf`, the training bridge
`…/bridge/bridge_math.py` (`bridge_position_target`) and `…/bridge/action_space.py` (`training_envelope`),
and the frozen v5-R export `/mnt/data/isaac_so_arm101/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/exported/policy.pt`
(present, 172,914 bytes). Any of those changing will make the smoke runner refuse a replay.

Before any `git add -A` on this branch: decide what to do with `artifacts/` (141 MB of NPZ) — it is
not ignored.

## 9. Not done

* **F2** (`inter_arm_min`, `inter_all_min`, `cbf_env` activity across the AP cells) — the measurement
  that decides whether this code is ever needed. Belongs to A3, not started here.
* **Isaac live integration** of `IsaacCoupledAdapter`: never run against a real articulation; the
  dependency gap of §4.3 is unresolved and no route (install vs out-of-process) was chosen.
* **Weight qualification** (§13 item 6): 1:1 vs 10:1 differ negligibly on the one fixture where
  either is active; no operational weight selected; contract default stays 1:1.
* **Tracking / intersample / stop guarantees**: no tracking-error bound, the 20-tick stop-observation
  branch has never fired, the 0.150602 rad/s overshoot is unexplained.
* **Timing**: handover fixture 4/120 callbacks over the 16.67 ms tick after warmup; no deadline watchdog.
* **Collision-proxy coverage** (mount, mesh, carried object; two camera proxies vs one real camera).
* **The PyBullet replay was not re-run today** — not required, and the trial06 hash match makes trial06
  the validation of the tree as it stands.
* The stale docstring lines in `dual_config.py` (§7) were not edited, per the brief.

## 10. Retractions and uncertainties

* **Brief premises corrected** (§1): dates, line counts, "16 passed", "simulation not started", and the
  attribution of §12.3/§13 to the sharpened plan. None of these are my earlier claims; they are the
  commissioning brief's, recorded so the shelf label is accurate.
* **"No accessible CUDA device" in both earlier handoffs and both REPORTs — RETRACTED as a machine
  property.** From this shell `torch.cuda.is_available()` is True in the Isaac `.venv` and `nvidia-smi`
  lists the GPU. The missing pieces are JAX/CBFpy/QPax/PyBullet in that venv. I did **not** launch
  Isaac to confirm a SimulationApp starts; that is outside this task's CPU-only scope.
* **"16 passed earlier today" — unverifiable.** No log records it. Today's count for the same file is 21.
* I did not independently re-derive the trial06 numbers from the NPZ traces; §4.2 quotes
  `results/summary.json` and `verification.json` (read directly) and `REPORT.md` (the earlier session's
  interpretation) and says which is which.
* I did not verify the sphere-proxy *coverage* claim in either direction — only the count (17/12).
* The v1 mean-right-correction figures (1.0755e-4 vs 1.0804e-4 rad/s) come from the trial03 REPORT; the
  v1.1 REPORT gives only the qualitative "slightly more right correction" for trial06.
* Whether JAX 0.4.30 + cbfpy 0.0.1 + qpax 0.1.3 can be installed beside `torch 2.7.0+cu128` in the
  Isaac `.venv` without breaking Isaac Lab is untested and is the first thing the resume would hit.
