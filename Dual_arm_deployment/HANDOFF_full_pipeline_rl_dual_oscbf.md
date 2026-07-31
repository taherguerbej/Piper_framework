# End-to-End Pipeline Handoff — Dual Real Pipers + RL + OSCBF

> Scope: everything THIS conversation (and its session transcripts) knows about
> the full target pipeline: **connect two real Piper arms → deploy an RL policy
> trained in Isaac Lab → sim-to-real transfer → OSCBF filters every action into
> a safe one.** Written for a fresh Claude session. Where this conversation has
> gaps (mainly the RL-training internals), they are flagged explicitly — the
> user is collecting complementary handoffs from other conversations.
>
> Companion documents (same outputs folder / same project):
> - `HANDOFF_dual_arm_oscbf.md` — dual-arm sim, objective/tuning study, camera model
> - `HANDOFF_real_robot_control.md` — single-arm hardware control stack in depth

---

## 1. The Target Pipeline (what we are building toward)

```
                    ISAAC LAB (training, separate conda env)
                    trains the policy on Piper reach/pick tasks
                                   │  (checkpoint export)
                                   ▼
 ┌──────────────────────── DEPLOYMENT LOOP (100–200 Hz) ────────────────────────┐
 │                                                                              │
 │   two real Pipers ──q (12,) rad──► RL POLICY (the "brain")                   │
 │        ▲                              │ qdot_des (12,) rad/s                 │
 │        │                              ▼                                      │
 │        │                    OSCBF SAFETY FILTER (one 12-DOF QP)              │
 │        │                    per-arm: limits+table+self-coll+base             │
 │        │                    shared: 144 inter-arm sphere barriers            │
 │        │                              │ qdot_safe (12,) rad/s                │
 │        │                              ▼                                      │
 │        └──── q_setpoint (12,) ── DualPiperRealEnv (setpoint bridge ×2,       │
 │              position cmds          two CAN buses)                           │
 └──────────────────────────────────────────────────────────────────────────────┘

 SIM VALIDATION: the identical loop with DualSimPiperEnv (PyBullet) as the body.
 Only the body plug swaps between sim and real — brain and filter are unchanged.
```

Three invariants that everything else hangs on:
1. **The plug pattern.** Brain and filter never know whether the body is sim or
   real. `get_joint_state() -> (12,)`, `apply_control((12,))`. Sim-to-real =
   swapping one object.
2. **The filter is brain-agnostic.** Random brain, sinusoid, or RL policy all
   plug into the same `compute_nominal(q) -> qdot_des` slot. Everything
   validated with the random brain transfers directly to the RL policy.
3. **Two engines only.** Isaac Lab trains; PyBullet (`sim_to_real` framework)
   validates the safety stack and bridges to hardware. Genesis is RETIRED (was
   demo-only; nothing in it reaches hardware).

---

## 2. Stage-by-Stage: What EXISTS vs What's MISSING

### Stage A — Connect the dual arms (hardware)
**Exists (single-arm, fully validated):**
- CAN bring-up: `canup` = `sudo ip link set can0 up type can bitrate 1000000`
  (once per power-cycle). Kill switch: `sudo ip link set can0 down`.
- `piper_control` (Reimagine Robotics, `/mnt/data/piper_control/src/piper_control/`)
  as the ONLY reliable init path (raw `piper_sdk` leaves joints torqueless).
  `piper_init.reset_arm()` = disable→enable loop until CAN_COMMAND. Reset
  DEPOWERS the arm (gravity sag) — must always be gated behind a user prompt.
- `PiperRealEnv` (single-arm plug): conditional enable, hold-on-exit (never
  drops), setpoint bridge (velocity→position integration on a persistent
  `_q_setpoint` with a 0.05 rad leash), `reset_setpoint()`, collision
  protection level 3. Validated tracking: ~4 mrad RMS.

**Missing (the Stage-A work item):**
- **`DualPiperRealEnv`** — the 12-DOF real plug. Currently stubbed:
  `make_dual_env(backend="real")` raises NotImplementedError
  (`oscbf/dual_arm/dual_env.py`).
- **OPEN DESIGN QUESTION — CAN topology for two arms.** Undecided: one bus with
  two node IDs vs two USB-CAN adapters (can0 + can1). Needs checking whether
  Piper node IDs are configurable; `piper_connect.find_ports()` already returns
  a ports list, suggesting multi-port support. Two separate adapters is the
  likely-safe answer.
- Per-arm replication of every single-arm safety pattern: independent setpoint
  bridges, gated reset PER ARM (both sag on reset!), hold-on-exit for both,
  per-arm `is_ready()`.

### Stage B — The dual-arm safety filter (OSCBF)
**Exists (fully working in sim, validated this session):**
- `oscbf/dual_arm/` package (PyBullet, plug pattern):
  - `dual_env.py` — `DualSimPiperEnv`: two Pipers at y=±0.15 (bases 30 cm
    apart, +x facing), 12-DOF plug. Smoke-tested.
  - `dual_config.py` — `DualPiperFullConfig` (12-DOF CBFConfig): PER ARM
    joint limits + table plane (dense 12-sphere) + self-collision (reduced
    spheres, pairs) + base keep-out; SHARED 144 inter-arm sphere↔sphere
    barriers (world frame, base offsets applied), margin 0.02 m. Identity
    objective (P=I). alpha = 15h default. NO EE box (dropped), NO obstacle box
    (deferred).
  - `run_dual_filtered.py` — both arms through ONE filter, `--brain
    {sinusoid,random}`, `--no_filter`, logs inter-arm clearance.
- **Verified results:** sinusoid → min_inter +0.095 m, 0 collisions, 27%
  active. Random (qdot_max 0.3, σ 0.25) → min_inter pinned at +0.020 m
  (exactly the margin), 0 collisions, 94% active. WITHOUT the filter the arms
  collide (user-confirmed). Mutual awareness works.
- Frame rules (load-bearing): joint-limits/self-collision/base are ARM-LOCAL
  (offset-independent); table is world-z but valid per-arm because both bases
  sit at z=0; inter-arm is WORLD-frame (offsets +bL/+bR added to sphere
  positions, exactly as the reference `piper_dual_arm.py` does).

**Missing / in progress:**
- ZED X camera collision spheres (IN PROGRESS — see `HANDOFF_dual_arm_oscbf.md`
  §5; the spheres must be transformed through the camera mount's 45° yaw +
  offset (-0.03,-0.03,0.045) on link6; awaiting one axis confirmation). The
  camera spheres feed BOTH self-collision and inter-arm barriers, so this must
  be finished before trusting dual-arm clearances with the camera mounted.
- Hardware-oriented retuning: dual config currently runs alpha=15 (matching the
  reference demo); the single-arm tuning study recommends **alpha≈4 for
  hardware** (gentler, lag-robust approach). Before real dual-arm runs, decide
  the dual alpha (likely 4, per-constraint alphas as a refinement).

### Stage C — RL training (Isaac Lab)  ⚠ thinnest knowledge in THIS conversation
**Known here (from prior-session summaries — verify against the RL-conversation handoff):**
- Isaac Lab at `~/IsaacLab`, conda env **`env_isaaclab`** (SEPARATE from the
  `oscbf` env). Workflow: `conda activate env_isaaclab && cd ~/IsaacLab`,
  `./isaaclab.sh -p <script>`.
- Training framework: `isaac_so_arm101` repo; Piper robot config at
  `~/isaac_so_arm101/src/isaac_so_arm101/robots/piper/piper.py`; registered
  gyms **`Isaac-Piper-Reach-v0`** (train) and **`Isaac-Piper-Reach-Play-v0`**
  (play); EE body = `gripper_base`.
- **KNOWN BUG to reproduce at deploy:** training run `2026-06-11_14-13-41` was
  trained with **pitch = 90.0 RADIANS** (a units bug). Deployment must pass
  `--goal-pitch 90.0` to match the training distribution. Deploy folder:
  `/mnt/data/isaac_so_arm101/deploy/`.
- The RL policy is SINGLE-ARM reach so far. Nothing dual-arm has been trained.
- Custom control envs added to the fork: `PiperVelocityControlEnv` (chosen for
  hardware — velocity domain matches the velocity CBF and avoids noisy velocity
  feedback) and `PiperTorqueControlEnv` (future Dynamic OSCBF via MIT mode).

**NOT known in this conversation (get from the RL conversations):**
- The policy's exact observation vector (contents, ordering, normalization) and
  action space/scaling — required to build the deployment-side observation
  builder that matches training.
- Checkpoint format/loading code, policy inference call.
- Whether/how the OSCBF filter was present during training (probably not —
  the filter here is deployment-time; training-time filtering is a separate
  design choice).
- Any dual-arm training plans/task design (e.g., a 24-obs dual policy vs two
  independent single-arm policies).

### Stage D — Sim-to-real of the RL policy
**Exists (the pattern, proven with the random brain):**
- The deployment loop shape (from a prior session, quoted in the transcript):
  `policy → qdot_des → [OSCBF velocity filter] → qdot_safe → env.apply_control()`.
  The RL policy simply replaces `ou_random_policy` in `compute_nominal`.
- The full sim-first discipline: watch the exact config in PyBullet, then real
  short+slow (`--steps 300 --qdot_max 0.15`, e-stop in hand), then scale.
- Recommended deployment filter settings (from the tuning study):
  **identity objective for bring-up** (65–73% pass-through; every "active" step
  = a genuine policy-vs-constraint conflict → clean diagnostic of policy
  quality), **task objective for final deployment** (preserves EE intent during
  constraint events); **alpha ≈ 4** on hardware.

**Missing:**
- The deployment node itself: load checkpoint → build observation from
  `env.get_joint_state()` (+ goal, + whatever the obs needs) → policy inference
  → `qdot_des`. Blocked on the obs/action details (Stage C gaps).
- Single-arm RL-on-real first; dual-arm RL is after that.

---

## 3. The Build Order (recommended sequence)

The dependency structure dictates this order — each step is independently
testable and gates the next:

1. **Finish the ZED X camera collision model** (active task; blocks trusting
   any clearance number with the camera mounted). Then re-run the dual-arm sim
   validation with the corrected spheres.
2. **Decide dual CAN topology + build `DualPiperRealEnv`** (Stage A). Mirror
   `PiperRealEnv` per arm: two connections, two setpoint bridges, gated resets,
   dual hold-on-exit. Validate with the ladder: read-only both arms →
   first_motion per arm → gentle dual sinusoid filtered at qdot_max 0.15.
3. **Dual-arm filtered demos on real hardware** with the random/sinusoid brains
   (the Stage-B sim runs repeated on real). This validates the whole
   dual hardware+filter stack BEFORE any RL is involved. Decide dual alpha
   (start 4).
4. **Single-arm RL deployment** (Stage D on ONE arm): build the obs builder
   (needs the RL conversation's details), verify obs matches training in
   PyBullet first (run the policy against `SimPiperEnv`), then real, slow,
   identity objective, watched. The `--goal-pitch 90.0` quirk applies.
5. **Dual-arm RL** — either two independent single-arm policies through the one
   12-DOF filter (works immediately: concatenate their outputs into u_des; the
   filter arbitrates conflicts via the inter-arm barriers), or a trained
   dual-arm policy (needs new Isaac Lab task). The two-independent-policies
   route is the pragmatic first step and needs NO new training.
6. Task progression: reach → pick (oranges/leaves in canopy — the project goal).

Deferred/parallel: keep-alive daemon (watchdog resets are 2× as annoying with
two arms), obstacle box in the dual scene, per-constraint alphas, MIT torque
mode / Dynamic OSCBF.

---

## 4. Load-Bearing Facts & Contracts (do not relearn these)

### The typed contract (whole pipeline)
```
arm(s)  --q (N,) rad POSITION-->      brain (policy)
brain   --qdot_des (N,) rad/s-->      filter: cbf.safety_filter(q, qdot_des)
filter  --qdot_safe (N,) rad/s-->     body plug: env.apply_control(qdot_safe)
body    --q_setpoint (N,) rad-->      real arm(s)  (the ONLY vel→pos conversion,
                                      inside the real env's setpoint bridge)
N = 6 single-arm, 12 dual-arm (concat left, right).
```

### Environments / activation
```bash
# safety-stack + hardware work:
source /mnt/data/miniconda3/etc/profile.d/conda.sh && conda activate oscbf && cd /mnt/data/oscbf-piper-fork
# RL training / play:
conda activate env_isaaclab && cd ~/IsaacLab      # ./isaaclab.sh -p <script>
```
The two envs are separate; the deployment loop runs in `oscbf` (the policy is
exported/loaded as a checkpoint, not run inside Isaac Lab).

### Filter facts that shape deployment
- Velocity CBF, state z=[q] positions only — deliberately avoids the arm's
  noisy velocity estimates. QP solve ~0.13 ms → 100–200 Hz trivial, even at
  ~200 barriers (dual). Warm up JIT once before the loop (first call stalls).
- ANY positive alpha guarantees non-violation; LOWER alpha = earlier gentler
  braking = more robust to the real ~4 mrad lag and discretization. Hardware
  alpha ≈ 4; don't go below ~3 or above ~8–10.
- Deflection thresholds are REPORTING lenses only (never affect motion);
  active_thresh 0.02 reads honestly for both objectives (task floor ~0.011,
  identity floor ~0.0005).
- Minimal invasiveness is verified: on an already-safe policy the filter is
  inert (99.4% pass-through, identical trajectory with/without). It can stay
  permanently in the loop without corrupting a good policy — this is the
  formal justification for "always filter the RL policy."
- The filter's scope: commanded velocities vs modeled barriers ONLY. Powerless
  against gravity/depower (reset sag), unmodeled objects, and the ~5 cm
  fingertip coverage gap. E-stop + firmware collision protection (level 3) are
  the layers below it.

### Hardware facts that shape everything
- Reset = depower = sag; ALWAYS gated behind an explicit prompt; never
  hand-position the limp arm (firmware snaps back to its stale commanded
  setpoint on re-enable) — home is software-defined:
  HOME = `[0, 0.5, -0.5, 0, 0.1, 0]` (open pose, clears all barriers), reached
  via a filtered P-controller with a RELAXED homing filter (limits+table only).
- Watchdog disables the arm when the controlling process exits → next run
  resets. Keep-alive deferred; end runs in compact poses.
- Commands must stream at 100–200 Hz; the setpoint bridge integrates the
  filtered velocity into position commands with a 0.05 rad leash.
- RECURRING GOTCHA: file edits not landing on disk. After every copy:
  `grep -c "_q_setpoint" oscbf/sim_to_real/piper_real_env.py` must print 11;
  verify any new file with a distinctive grep.

### Key file map
```
/mnt/data/oscbf-piper-fork/oscbf/
├── sim_to_real/          # single-arm plug + validated hardware runners
│   ├── env_factory.py            (make_env, SimPiperEnv)
│   ├── piper_real_env.py         (PiperRealEnv + setpoint bridge)
│   ├── control_loop.py           (run_oscbf_loop, joint_space_p_controller)
│   ├── run_filtered_random_self_ext_col_v3.py   (--objective/--alpha_gain/--box)
│   ├── run_filtered_smooth.py    (accel limit + min-jerk waypoints, 200 Hz)
│   └── plot_filter_actions.py    (--view velocity|position)
├── dual_arm/             # NEW dual package (sim working; real stubbed)
│   ├── dual_env.py               (DualSimPiperEnv, make_dual_env)
│   ├── dual_config.py            (DualPiperFullConfig)
│   ├── run_dual_smoketest.py / run_dual_filtered.py
├── core/
│   ├── oscbf_configs.py          (OSCBFVelocityConfig — native objective=
│   │                              "task"/"identity"; ALWAYS forward objective
│   │                              in super().__init__!)
│   └── piper_collision_model.py  (dense 12-sphere / reduced 5-sphere / base;
│                                  ZED X spheres IN PROGRESS)
└── assets/piper/piper.urdf       (camera link being switched to ZED X)
/mnt/data/piper_control/src/piper_control/   (hardware lib)
/mnt/data/isaac_so_arm101/deploy/            (RL deploy folder)
~/IsaacLab, ~/isaac_so_arm101                (RL training side)
```

---

## 5. What THIS Conversation Cannot Tell You (ask the RL conversations)

1. The trained policy's observation vector: exact contents, ordering, frame,
   normalization stats, and how the goal is encoded (the pitch=90.0-radians
   quirk suggests goal pose is part of the obs).
2. Action space semantics: joint velocities directly? scaled? position deltas?
   (This conversation's architecture assumes velocity actions — verify.)
3. Checkpoint format and the inference snippet (the deploy folder exists at
   `/mnt/data/isaac_so_arm101/deploy/` but its contents were never inspected
   here).
4. Training status: is the reach policy converged/usable? Any newer runs than
   `2026-06-11_14-13-41`?
5. Isaac Lab ↔ real joint conventions: ordering, sign, zero offsets between
   the Isaac articulation and the CAN-reported q (a classic sim-to-real trap —
   the digital-twin mirror `mirror_real_in_sim` is the tool to verify this).
6. Domain randomization / dynamics settings used in training (affects how much
   sim-to-real gap to expect).

## 6. Open Questions (full pipeline, ordered)

1. ZED X camera axis confirmation → finish collision model → re-validate dual sim.
2. Dual CAN topology (two adapters vs node IDs) → build DualPiperRealEnv.
3. Dual alpha for hardware (recommend 4; dual sim currently 15).
4. Obtain RL obs/action details (from other conversations) → build the
   deployment obs builder → single-arm RL on real.
5. Dual-arm RL strategy: two independent single-arm policies through the one
   12-DOF filter first (no new training), vs training a dual policy in Isaac
   Lab later.
6. Keep-alive daemon (quality of life, 2 arms = 2× reset sags).
7. Task progression: reach → orange/leaf picking in canopy (project goal);
   per-constraint alphas; MIT torque mode → Dynamic OSCBF as a research
   extension.
