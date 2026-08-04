# OSCBF Piper — Session Handoff

> Hand this to a fresh Claude session to resume with zero additional context.
> Covers: objective-function A/B study, tuning, the safe-policy / box scenario,
> the dual-arm build, and the in-progress ZED X camera collision-model update.

---

## 1. Context & Goal

We are building a **safe-by-construction manipulation stack** for AgileX Piper
6-DOF arms: a learned policy (eventually RL from Isaac Lab) produces nominal
joint velocities, an **OSCBF velocity safety filter** (Operational Space Control
Barrier Function, Stanford / Morton & Pavone, IROS 2025) projects them onto the
safe set, and the same code runs in PyBullet sim and on real hardware via a
"plug" interface. The end goal is **orange-picking in a canopy with two real
Piper arms**. Current focus: having validated the single-arm filter on hardware,
we have built a **dual-arm, mutually-collision-aware** simulation and are now
updating the **ZED X camera collision model**.

Workspace: `/mnt/data/oscbf-piper-fork/`. Conda env: `oscbf` (Python 3.11, JAX
0.4.30 CPU-only, PyBullet, cbfpy). Activate with:
```bash
source /mnt/data/miniconda3/etc/profile.d/conda.sh && conda activate oscbf && cd /mnt/data/oscbf-piper-fork
```
The "Falling back to cpu" JAX warning is harmless. Machine: guerbej-Crosshair,
Ubuntu 22.04, RTX 5070.

---

## 2. Current State

### Working
- **Single-arm OSCBF on real hardware** — fully validated in prior sessions
  (joint limits + EE box + table + self-collision + base keep-out), ~4 mrad
  tracking via the setpoint bridge.
- **Objective A/B switch** — `run_filtered_random_self_ext_col_v3.py` now has a
  working `--objective {task,identity}` flag (see decision log for the bug we
  fixed). Confirmed seed-0 results: task = 99.8% active / 0.2% pass-through,
  identity = 34.9% active / 65.1% pass-through.
- **Tuning knobs** — `--alpha_gain` and `--box {tight,wide}` flags added to the
  random runner. Converged operating point: identity objective for bring-up,
  `alpha = 4h`, wide box.
- **Safe-policy / box scenario** — `run_filtered_box_self_ext_col_v3.py`
  (single-arm, joint limits + sphere-vs-box only, sinusoidal safe policy).
  Confirms minimal invasiveness: 99.4% pass-through, filter inert when policy is
  safe.
- **Dual-arm simulation** — NEW `dual_arm/` package, fully working in sim:
  - `dual_env.py` — `DualSimPiperEnv`, two Pipers at y=±0.15, 12-DOF plug.
  - `dual_config.py` — `DualPiperFullConfig`: per-arm (joint limits + table +
    self-collision + base) + inter-arm mutual collision. Identity objective,
    alpha=15h.
  - `run_dual_filtered.py` — drives both arms through one filter.
  - **Verified results**: sinusoid brain → min inter-arm clearance +0.095 m,
    0 collisions, 27% active. Random brain (qdot_max 0.3, sigma 0.25) → clearance
    pinned at +0.020 m (= margin), 0 collisions, 94% active. **Confirmed arms
    collide WITHOUT the filter.** Mutual awareness works.

### Half-done / in-progress
- **ZED X camera collision model** — THE ACTIVE TASK. The URDF camera was just
  switched conceptually from RealSense to ZED X; the collision spheres need to be
  recomputed to match, *transformed through the 45° mount rotation*. Positions
  computed, awaiting one axis confirmation before editing files. (See §5.)
- **Report sections** — three LaTeX sections written & compiling
  (`oscbf_mechanism_section.tex`, `oscbf_tuning_section.tex`,
  `oscbf_invariance_section.tex`). The invariance section has a `box_actions.png`
  figure placeholder the user will generate.

### Not started / deferred
- **Dual-arm on real hardware** — `DualPiperRealEnv` (two CAN buses) is stubbed
  in `make_dual_env` (`backend="real"` raises NotImplementedError). CAN topology
  for two arms (shared vs separate buses, node IDs) needs deciding.
- **Obstacle box in dual scenario** — deliberately deferred ("no need for the box
  as a starter").
- **RL policy** — the trained Isaac Lab reach policy plugs into `compute_nominal`
  later. Known bug to reproduce at deploy: training run `2026-06-11_14-13-41`
  trained with pitch=90.0 RADIANS, deploy with `--goal-pitch 90.0`.

### Key file paths
```
/mnt/data/oscbf-piper-fork/oscbf/
├── sim_to_real/
│   ├── env_factory.py                          # make_env, SimPiperEnv (single arm)
│   ├── run_filtered_random_self_ext_col_v3.py  # random brain + --objective/--alpha_gain/--box
│   ├── run_filtered_box_self_ext_col_v3.py     # sinusoidal safe policy + box barrier
│   ├── run_filtered_sinusoidal_self_ext_col_v3.py  # joint-limits-only sinusoid (older)
│   └── plot_filter_actions.py                  # input/output plotter (--view velocity|position)
├── dual_arm/                                    # NEW dual-arm package
│   ├── __init__.py
│   ├── dual_env.py                             # DualSimPiperEnv (12-DOF plug)
│   ├── dual_config.py                          # DualPiperFullConfig
│   ├── run_dual_smoketest.py                   # two arms moving, no filter
│   └── run_dual_filtered.py                    # two arms through the filter
├── core/
│   ├── oscbf_configs.py                        # OSCBFVelocityConfig (has native objective param!)
│   └── piper_collision_model.py                # sphere model — ZED X edit in progress
└── assets/piper/piper.urdf                     # has realsense_link (to become ZED X)
```

### Canonical commands
```bash
# objective A/B (single arm)
python -m oscbf.sim_to_real.run_filtered_random_self_ext_col_v3 --backend sim --qdot_max 0.30 --sigma 0.08 --seed 0 --objective task
python -m oscbf.sim_to_real.run_filtered_random_self_ext_col_v3 --backend sim --qdot_max 0.30 --sigma 0.08 --seed 0 --objective identity

# dual-arm filtered
python -m oscbf.dual_arm.run_dual_filtered --backend sim --brain sinusoid
python -m oscbf.dual_arm.run_dual_filtered --backend sim --brain random --qdot_max 0.3 --sigma 0.25
python -m oscbf.dual_arm.run_dual_filtered --backend sim --brain random --qdot_max 0.3 --sigma 0.25 --no_filter  # collides
```

---

## 3. Chronological Decision Log

**D1 — Add `--objective {task,identity}` as a CLI flag, not a hand-edited line.**
Chose a proper argparse flag. Rejected toggling by commenting the config line
(error-prone, easy to leave in wrong state). WHY: reproducibility and clean A/B.

**D2 — Use the library's native identity handling, drop custom `_P`/`q` overrides.**
We discovered `OSCBFVelocityConfig` (parent) *already* implements
`objective=="identity"` natively (lines 198–202 of `oscbf_configs.py`). Initially
we wrote subclass `_P`/`q` overrides; then removed them. WHY: the parent does it
correctly; custom overrides were redundant and the parent's vocabulary
(`"task"`/`"identity"`) is the right interface.

**D3 — THE CRITICAL BUG: forward `objective` to `super().__init__`.**
`cfg.objective` kept reading `"task"` no matter what we passed. Root cause: the
parent `OSCBFVelocityConfig.__init__` has its *own* `objective` parameter (default
`"task"`) and sets `self.objective` from it. The subclass called
`super().__init__(robot)` WITHOUT forwarding objective → parent reset it to
default, clobbering the value. FIX: `super().__init__(robot, objective=objective)`.
WHY this was subtle: the attribute was set correctly in the subclass *before*
`super().__init__()`, then silently overwritten. Diagnosis tool: a 2-line script
printing `cfg.objective` after construction + checking `_P` against identity.
LESSON: always verify subclass `__init__` forwards all params to super; silent
defaults invalidate experiments.

**D4 — Operating point: identity for RL bring-up, task for deployment.**
A/B at seed 0 showed task reshapes the command on ~every step (~0.09 median
deflection, structural floor), identity passes through 65% of the time
(~0.004 median). WHY identity for bring-up: its high pass-through means the
"active" steps map directly to genuine policy-vs-constraint conflicts, an
uncontaminated diagnostic signal. WHY task for deployment: preserves EE intent
during constraint events (e.g. keep gripper on approach line while elbow dodges).

**D5 — Lower alpha (10→4) + widen EE box for gentler intervention.**
Result: active rate dropped modestly (35%→27%) but intervention *magnitude*
collapsed (max 0.35→0.12, >0.2 bin emptied). WHY: gentler alpha makes the filter
start throttling earlier and more gradually (smaller corrections); widening the
box past the reachable walls makes it non-binding so physical barriers dominate.

**D6 — Hardware alpha ≈ 4 (corrected reasoning).**
Initially mis-stated that gentler alpha = less margin. CORRECTED: any positive
alpha guarantees non-violation (at h=0, ḣ≥0). Lower alpha = earlier, gentler
approach = MORE robust to lag/discretization/model error in practice. Higher
alpha = fast approach + hard last-moment brake = less time-cushion. RECOMMEND
alpha≈4 (slightly conservative, not sluggish); don't go below ~3 (obstructs) or
above ~8–10 (relies on hard braking). Per-constraint alpha is a future refinement
(lower on table/self-collision, higher on soft box).

**D7 — Thresholds are reporting-only; set active_thresh=0.02, drop "touched".**
The deflection thresholds never affect the robot — they only label post-run
stats. The "touched (>1e-4)" line catches solver noise (always ~100%); meaningful
line is "active (>0.01)". For task objective the floor (~0.011) pokes above 0.01,
so 0.02 reads honestly for either objective. WHY: stop fiddling with reporting
numbers; they don't change behavior.

**D8 — sigma is a test instrument only.**
sigma = OU-noise amplitude (size of random velocity kicks). It exists solely to
stress-test the filter with a random brain; it disappears when the RL policy
replaces the random brain. Not a deployment parameter.

**D9 — The "box paradox" was a non-paradox (RESOLVED).**
The supervisor's plot showed filter input ≡ output (max |Δu|=0.003) for the safe
sinusoidal dual-arm policy, yet the user thought "it hits the box when disabled."
We built a faithful single-arm port (`run_filtered_box_self_ext_col_v3.py`) to
test. RESULT: both filtered and no-filter runs stay clear of the box (identical
final pose). The user then RETRACTED the box-hit claim. CONCLUSION: the safe
policy never approaches the box, so the filter is genuinely inert AND the arm
stays clear on its own — both facts consistent, no paradox. This *is* the
minimal-invasiveness property: the filter doesn't filter when not needed.

**D10 — Build dual-arm in PyBullet/sim_to_real, RETIRE Genesis.**
The user has TWO real Pipers, will deploy after sim validation, and will train
via Isaac Lab. Considered: build dual-arm in Genesis (where `piper_dual_arm.py`
already runs). REJECTED Genesis. WHY: Genesis is a dead end — nothing in it ports
to hardware; building there means rebuilding in PyBullet later. The sim_to_real
PyBullet path is the ONLY one that reaches the real arms with the same code.
Keep the pipeline to TWO engines: Isaac Lab (trains the brain) + PyBullet
(validates the safety stack + bridges hardware). Genesis is retired.

**D11 — Dual-arm scope: full single-arm stack per arm + inter-arm, NO EE box, NO obstacle box (yet).**
Each arm gets joint limits + table + self-collision + base keep-out. Plus
inter-arm mutual collision following `piper_dual_arm.py`. Dropped: the EE
workspace box (awkward to define for two offset arms; it was always the least
safety-critical, soft constraint). Deferred: the obstacle box (starter doesn't
need it).

**D12 — Switch the URDF camera to ZED X.** (IN PROGRESS)
The URDF currently has a RealSense (`<box size="0.025 0.09 0.025"/>`, 90mm). The
user wants the ZED X (175mm) since that's the camera to actually mount. Confirmed
ZED X dims via web search: 175.25 × 30.25 × 43.10 mm. The collision spheres must
be recomputed AND transformed through the mount's 45° rotation + offset.

---

## 4. How The Ideas Relate (dependency map)

**The load-bearing architectural decision is D10 (PyBullet, retire Genesis).**
Everything dual-arm flows from it:
- D10 → the dual-arm work lives in `dual_arm/` as a PyBullet package (D11's
  `DualSimPiperEnv`, `DualPiperFullConfig`), NOT a Genesis script.
- D10 → the same `dual_config.py` barriers will serve the future
  `DualPiperRealEnv` (two CAN buses), because the plug pattern is engine-agnostic.
- D10 depends on the assumption: **the safety-stack validation path and the
  hardware path must be the same code.** If that assumption ever broke (e.g. if
  they decided dual-arm is sim-only forever), Genesis would be back on the table.

**The objective work (D1–D4) is the diagnostic foundation for everything after:**
- D3 (the forwarding bug) had to be fixed before D4's A/B was even meaningful —
  before the fix, both objectives produced byte-identical results.
- D4 (identity for bring-up) → directly informs the dual-arm config (D11 uses
  identity) and the eventual RL phase (identity gives the clean intervention
  signal). The dual-arm `DualPiperFullConfig` uses identity *because* of D4.
- D2 (parent handles identity) is why `dual_config.py` can use `CBFConfig`
  directly with `P=I`/`q=-u_des` — it mirrors what the parent does.

**The tuning chain (D5→D6→D7) is internally coupled:**
- D5 (alpha 4 + wide box) produced the gentle profile → D6 generalized it into
  the hardware alpha recommendation.
- D6's corrected reasoning (lower alpha = more practical margin) is load-bearing:
  if it were wrong (if higher alpha were safer), the hardware recommendation
  would invert. The correction matters.
- D7 (thresholds are cosmetic) is independent of robot behavior but necessary to
  read D4/D5 results honestly. The task objective's 0.011 floor (from D4) is WHY
  the threshold must be 0.02 not 0.01.

**The box scenario (D9) and dual-arm (D11) share the same conceptual core:**
- Both rest on the minimal-invasiveness property: the filter only acts near a
  real constraint. D9 verified it for a safe policy (pass-through); the dual-arm
  random run is the complement (filter holds arms exactly at the 0.02 margin).
- D9's faithful-port discipline (match the reference exactly, then reason about
  differences) is the same method used to port `piper_dual_arm.py`'s inter-arm
  logic into `dual_config.py`.

**The camera work (D12) sits on top of the dual-arm collision model:**
- The ZED X spheres live in `piper_collision_model.py`'s `link6` entries, which
  feed `link_collision_data` (dense → table/inter-arm) and
  `link_self_collision_data` (reduced → self-collision). Both the single-arm and
  dual-arm configs consume these. So fixing the camera spheres affects BOTH the
  single-arm hardware stack AND the dual-arm inter-arm/self-collision barriers.
- **Load-bearing assumption for D12:** the collision spheres must match the
  *physical* camera, because the filter avoids collisions based on them. Wrong
  spheres = the filter avoids a phantom (too conservative) or misses the real
  camera (unsafe). This is why getting the 45° mount transform right matters.

---

## 5. The Last Part Of Our Discussion (HIGH DETAIL)

We had just finished the dual-arm validation (D11) and the user answered a
clarifying question about the **table constraint** (how it's "assimilated"): it's
an infinite horizontal plane at `z = table_z`; `h_table = sphere_z − radius −
table_z` is the gap from each sphere's bottom to the plane; the CBF keeps it ≥ 0.
It's computed per-arm but world-correct *because both arms are coplanar (z=0)*, so
local z == world z. Confirmed the table models the shared floor under both arms.

Then the user uploaded `piper.urdf` and `piper_collision_model.py` and said:
**"I've added the camera into the URDF, now I want to add it into the collision
model."**

**Investigation findings (this is the live thread):**

1. The collision model **already contains "ZED X" spheres** in both layers:
   - Dense `link6_pos`: 2 wrist spheres (r=0.072) + 3 ZED spheres at
     `(±0.04375, 0, 0.0833)` and `(0,0,0.0833)`, all r=0.022.
   - Reduced `link6_pos_sc`: 1 gripper sphere (r=0.085) + the same 3 ZED spheres.
   - `pairs_sc` includes shoulder/upper-arm/elbow ↔ ZED pairs (indices 5,6,7).
   - There's ALSO a dead/unreferenced `zed_pos_sc` block with `L_ZED=0.175` —
     defines ZED geometry again but `positions_list_sc` uses `link6_pos_sc`, not
     this. Dead code.

2. **The mismatch we found:** the URDF camera is a **RealSense**, not a ZED X:
   ```xml
   <link name="realsense_link">
     <visual><geometry><box size="0.025 0.09 0.025"/></geometry></visual>  <!-- 90mm -->
   </link>
   <joint name="realsense_joint" type="fixed">
     <parent link="link6"/>
     <child link="realsense_link"/>
     <origin xyz="-0.03 -0.03 0.045" rpy="0 0 0.7854"/>   <!-- offset + 45° yaw -->
   </joint>
   ```
   So: 90mm box (long axis on **y**), mounted on link6, offset (-0.03,-0.03,0.045),
   rotated **+45° about z**. The existing ZED spheres (at z=0.0833, x=±0.04375)
   ignore this transform entirely — they're axis-aligned at the wrist center, NOT
   at the mounted/rotated camera location.

3. **THE KEY INSIGHT — the spheres must be transformed through the mount.** The
   user's note works the camera-frame sphere line out beautifully (3 spheres at
   ±L/4 along the long axis, r=22mm, using r = L/(N+1)/2 + ε giving ~0.125mm
   tangency) — but it's in the *camera* frame and ignores the 45° rotation +
   offset. To put spheres in **link6's frame** (where `link_collision_data`
   lives):
   ```
   p_link6 = R_z(45°) @ p_camera + (-0.03, -0.03, 0.045)
   ```

4. **The user decided** (most recent message): "the camera is well mounted, but
   it would be better to mount on the zed X model actually, let's do it." → So we
   are SWITCHING the URDF to the ZED X (175mm) and matching the spheres.

5. **Web search confirmed ZED X dims:** 175.25 × 30.25 × 43.10 mm. The limiting
   cross-section is the 43mm height → r ≈ 21.5mm → the user's r=0.022 is correct.

6. **We computed the transformed sphere positions both ways** (the 45° rotation
   makes the long axis a diagonal in link6's xy-plane), and the OPEN QUESTION is
   **which local axis the 175mm length runs along**:
   - **If long axis = camera-X** (user's note convention): link6 spheres at
     `(-0.0609,-0.0609,0.045)`, `(-0.03,-0.03,0.045)`, `(0.0009,0.0009,0.045)`.
   - **If long axis = camera-Y** (matches the URDF box's 0.09-on-y orientation):
     link6 spheres at `(0.0009,-0.0609,0.045)`, `(-0.03,-0.03,0.045)`,
     `(-0.0609,0.0009,0.045)`.

**Where we stopped:** Claude proposed going with **long-axis-on-y** (to match the
current box orientation), and laid out the exact plan:
1. URDF: change box to `size="0.0303 0.175 0.0431"` (long axis y), keep the mount
   origin/rotation unchanged.
2. Collision spheres (BOTH `link6_pos` dense AND `link6_pos_sc` reduced): the
   three camera-y transformed positions above, r=0.022.
3. Remove the dead `zed_pos_sc`/`L_ZED` block.

**The unresolved tension:** Claude flagged it cannot verify from the URDF alone
which way the physical camera's length points — the box being 0.09-on-y is the
only evidence, but the *user* is the one mounting it. Claude offered two paths:
(a) go with long-axis-on-y, build it, and visually confirm in sim that box and
spheres coincide (flip axis if not); or (b) confirm the physical mount axis by eye
first. **Claude asked the user to confirm: long-axis-on-y + update both layers +
clean the dead block, OR verify the mount axis first.** That question is what's
on the table — the user has not yet answered it.

**Immediate next step:** get the axis confirmation, then (a) edit
`assets/piper/piper.urdf` to the ZED X box dims, (b) edit
`core/piper_collision_model.py` `link6_pos`/`link6_radii` and
`link6_pos_sc`/`link6_radii_sc` with the transformed spheres, (c) delete the dead
`zed_pos_sc` block, (d) verify with the collision-model visualizer.

---

## 6. Open Questions & Next Steps (ordered)

1. **[ACTIVE] Confirm the ZED X long-axis orientation** (camera-X vs camera-Y in
   the local frame) so the transformed sphere positions are correct. Claude's
   lean: camera-Y (matches the current box's 0.09-on-y). Then edit URDF + both
   collision-model layers + remove dead block.
2. **Verify the new camera spheres visually** — there's a collision-model
   visualizer (`oscbf/scripts/visualize_piper_collision_model.py` per project
   notes). Confirm spheres coincide with the URDF box in sim.
3. **Re-run dual-arm with the corrected camera model** — the camera spheres feed
   both inter-arm and self-collision, so the dual-arm clearance numbers should be
   re-validated after the change.
4. **Decide whether to set active_thresh default to 0.02** in the random runner
   (D7) — pending.
5. **Generate `box_actions.png`** for the invariance report section (commands are
   in the section file header).
6. **Dual-arm → hardware**: design `DualPiperRealEnv` (two CAN buses). Open
   sub-question: shared vs separate CAN interfaces, node-ID conflict resolution.
7. **Add the obstacle box** to the dual scenario (deferred starter item).
8. **RL policy integration**: plug the Isaac Lab reach policy into
   `compute_nominal`. Reproduce the pitch=90.0-radians training quirk at deploy
   (`--goal-pitch 90.0`). Deploy folder: `/mnt/data/isaac_so_arm101/deploy/`.
9. **Report**: write dual-arm section; integrate the four existing sections.

---

## 7. Code / Artifacts (verbatim)

### 7.1 The objective-forwarding fix (D3) — the bug that wasted the most time
```python
# WRONG (parent resets self.objective to its "task" default):
super().__init__(robot)
# RIGHT (forward it — parent has its own `objective` param):
super().__init__(robot, objective=objective)
```
Diagnostic that revealed it:
```python
from oscbf.sim_to_real.run_filtered_random_self_ext_col_v3 import PiperWorkspaceVelocityConfig
from oscbf.core.manipulator import load_piper
r = load_piper(with_collision=True)
cfg = PiperWorkspaceVelocityConfig(r,(0.05,-0.36,0.05),(0.32,0.20,0.5),objective='identity')
print('cfg.objective after construction:', cfg.objective)   # printed 'task' (bug) -> 'identity' (fixed)
```

### 7.2 Objective A/B result (seed 0, qdot_max 0.30, sigma 0.08)
```
                     TASK      IDENTITY
filter active(>0.01) 99.8%     34.9%
pass-through(<=0.01)  0.2%     65.1%
deflection median    0.0917    0.0039
deflection max       0.5224    0.3505
<0.001 bin            0.0%     33.5%
>0.2 bin              9.7%      0.2%
```

### 7.3 `dual_config.py` — DualPiperFullConfig (the core dual-arm artifact)
```python
import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBFConfig

N_DOF = 6
OFFSET_LEFT  = (0.0, -0.15, 0.0)
OFFSET_RIGHT = (0.0, +0.15, 0.0)
INTER_ARM_SAFETY_MARGIN = 0.02


@jax.tree_util.register_static
class DualPiperFullConfig(CBFConfig):
    def __init__(self, left_robot, right_robot,
                 base_offset_left=OFFSET_LEFT, base_offset_right=OFFSET_RIGHT,
                 table_z=0.0, table_margin=0.05,
                 inter_arm_margin=INTER_ARM_SAFETY_MARGIN,
                 alpha_gain=15.0, qdot_max=0.3, objective="identity"):
        self.left = left_robot
        self.right = right_robot
        self.bL = np.asarray(base_offset_left, dtype=np.float64)
        self.bR = np.asarray(base_offset_right, dtype=np.float64)
        self.table_z = float(table_z) + float(table_margin)
        self.inter_margin = float(inter_arm_margin)
        self.alpha_gain = float(alpha_gain)
        self.objective = objective
        u_max = np.concatenate([np.asarray(left_robot.joint_max_velocities),
                                np.asarray(right_robot.joint_max_velocities)])
        super().__init__(n=2 * N_DOF, m=2 * N_DOF, u_min=-u_max, u_max=+u_max)
        self.u_min = -qdot_max * np.ones(2 * N_DOF)
        self.u_max =  qdot_max * np.ones(2 * N_DOF)

    def f(self, z, *a, **k):
        return jnp.zeros(self.n)

    def g(self, z, *a, **k):
        return jnp.eye(self.n)

    def P(self, z, u_des, *a, **k):
        return jnp.eye(self.n)

    def q(self, z, u_des, *a, **k):
        return -jnp.asarray(u_des)

    def _single_arm_h(self, q, robot):
        h_joint = jnp.concatenate([
            jnp.asarray(robot.joint_upper_limits) - q,
            q - jnp.asarray(robot.joint_lower_limits),
        ])
        dense = robot.link_collision_data(q)            # (K, 4)
        h_table = dense[:, 2] - dense[:, 3] - self.table_z
        sc = robot.link_self_collision_data(q)          # (M, 4)
        sc_pos = sc[:, :3]; sc_rad = sc[:, 3]
        pairs = jnp.asarray(robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (jnp.linalg.norm(sc_pos[pairs[:, 1]] - sc_pos[pairs[:, 0]], axis=-1)
                  - sc_rad[pairs[:, 0]] - sc_rad[pairs[:, 1]])
        base_pos = jnp.asarray(robot.base_self_collision_position)
        base_rad = robot.base_self_collision_radius
        base_idxs = jnp.asarray(robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (jnp.linalg.norm(sc_pos[base_idxs] - base_pos, axis=-1)
                  - sc_rad[base_idxs] - base_rad)
        return jnp.concatenate([h_joint, h_table, h_self, h_base])

    def h_1(self, z, **kwargs):
        qL, qR = z[:N_DOF], z[N_DOF:]
        hL = self._single_arm_h(qL, self.left)
        hR = self._single_arm_h(qR, self.right)
        colL = self.left.link_collision_data(qL)
        colR = self.right.link_collision_data(qR)
        pL = colL[:, :3] + jnp.asarray(self.bL)
        pR = colR[:, :3] + jnp.asarray(self.bR)
        rL = colL[:, 3]; rR = colR[:, 3]
        d = jnp.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
        h_inter = (d - (rL[:, None] + rR[None, :]) - self.inter_margin).reshape(-1)
        return jnp.concatenate([hL, hR, h_inter])

    def alpha(self, h):
        return self.alpha_gain * h
```

### 7.4 Dual-arm 12-DOF plug (`dual_env.py` — key methods)
```python
OFFSET_LEFT  = (0.0, -0.15, 0.0)
OFFSET_RIGHT = (0.0, +0.15, 0.0)
N_DOF = 6

class DualSimPiperEnv:
    # loads two Pipers at the offsets, fixed-base, +x facing
    def get_joint_state(self):   # (12,) = concat(qL, qR)
        ...
    def apply_control(self, qdot_safe):   # (12,) -> split to both arms
        ...
    def step(self): self.p.stepSimulation()
    def hold(self): self.apply_control(np.zeros(2*N_DOF))

def make_dual_env(backend="sim", **kwargs):
    if backend == "sim": return DualSimPiperEnv(**kwargs)
    elif backend == "real":
        raise NotImplementedError("DualPiperRealEnv (two CAN buses) not built yet")
```

### 7.5 Dual-arm verified results
```
SINUSOID brain (filtered): min_inter +0.095m, 0 collisions, 27% active, defl median 0.0062
RANDOM brain qdot_max 0.3 sigma 0.25 (filtered): min_inter +0.020m (=margin), 0 collisions,
    94% active, defl median 0.2002 / max 0.6239
RANDOM no_filter: arms collide (confirmed by user)
```

### 7.6 The ZED X camera transform (IN PROGRESS — the computation)
```python
import numpy as np
offset = np.array([-0.03, -0.03, 0.045])         # realsense_joint origin xyz
yaw = 0.7854                                       # +45 deg (rpy z)
c, s = np.cos(yaw), np.sin(yaw)
Rz = np.array([[c,-s,0],[s,c,0],[0,0,1]])
L = 0.175                                          # ZED X length (confirmed 175.25mm)
# p_link6 = Rz @ p_camera + offset

# Hypothesis A — long axis = camera-X:
#   (-0.0609,-0.0609,0.045), (-0.03,-0.03,0.045), (0.0009,0.0009,0.045)
# Hypothesis B — long axis = camera-Y (matches URDF box 0.09-on-y):
#   (0.0009,-0.0609,0.045), (-0.03,-0.03,0.045), (-0.0609,0.0009,0.045)
# All radius 0.022. AWAITING user confirmation of which axis.
```

### 7.7 Current URDF camera block (to be changed to ZED X dims)
```xml
<link name="realsense_link">
  <inertial>
    <mass value="0.072" /> <origin xyz="0 0 0" rpy="0 0 0" />
    <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001" />
  </inertial>
  <visual>
    <origin xyz="0 0 0" rpy="0 0 0" />
    <geometry>
      <box size="0.025 0.09 0.025"/>   <!-- RealSense; change to ZED X 0.0303 0.175 0.0431 -->
    </geometry>
    <material name="camera_dark_gray"><color rgba="0.2 0.2 0.2 1.0"/></material>
  </visual>
</link>
<joint name="realsense_joint" type="fixed">
  <parent link="link6"/>
  <child link="realsense_link"/>
  <origin xyz="-0.03 -0.03 0.045" rpy="0 0 0.7854"/>   <!-- KEEP unchanged -->
</joint>
```

### 7.8 Collision-model facts (`core/piper_collision_model.py`)
- Dense `link6_pos`: 2 wrist spheres (r=0.072) at z=0.0685, 0.0833 + 3 ZED spheres.
- Reduced `link6_pos_sc`: 1 gripper sphere (r=0.085) + 3 ZED spheres.
- `pairs_sc` indices 5,6,7 = the ZED spheres (paired vs shoulder/upper-arm/elbow).
- Dead block: `zed_pos_sc`/`zed_radii_sc`/`L_ZED=0.175` — unreferenced, to delete.
- Base keep-out: `position=(0,0,0.05)`, `radius=0.12`, `indices=(2,3,4)`.

---

## Key Principles Carried Through (don't relearn these)
- Dense model → external collision (table/obstacle/inter-arm); reduced model →
  self-collision + base keep-out.
- Always sim-first before real; the visual is the safety gate; start real runs
  slow (qdot_max 0.15) and short, e-stop in hand.
- For RL bring-up use IDENTITY objective (clean intervention signal); task for
  deployment (EE-intent preservation).
- Any positive alpha guarantees non-violation; LOWER alpha = gentler/earlier
  approach = more robust in practice. Hardware alpha≈4.
- RECURRING GOTCHA: file edits not landing on disk. After every `cp`, verify with
  `grep -c`. (The objective fix needed `super().__init__(robot, objective=objective)`
  confirmed present.)
- Verify subclass `__init__` forwards ALL params to `super().__init__` — silent
  parent defaults clobber subclass attributes (the D3 bug).
- Collision spheres must match the PHYSICAL camera — wrong spheres = phantom
  avoidance or missed real geometry.
