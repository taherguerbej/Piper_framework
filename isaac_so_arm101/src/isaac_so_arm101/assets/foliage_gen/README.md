# `foliage_gen` — procedural articulated foliage

A parameterised USD plant whose **leaves are individually movable PhysX
articulation links**, built for the leaf-displacement task: one arm pushes
leaves aside to expose an occluded fruit, the other arm grasps it.

This is **not** a visual replica of any specific real tree. It is
*parameter-matched* to a Ficus Benjamina — leaf size, counts, and compliance —
with no texture or photo matching.

No pre-made asset of this class exists in the Isaac Sim / Omniverse SimReady
catalogs, which is why this module exists.

---

## Quick start

```bash
# Generate one instance (no Isaac Sim needed, ~70 ms)
uv run python -c "
from isaac_so_arm101.assets.foliage_gen.generator import FoliageGenCfg, build_foliage_usd
info = build_foliage_usd(FoliageGenCfg(seed=0), 'generated/foliage_seed0.usd')
print(info.summary())
"

# Tests (~4 s, no Isaac Sim)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run python -m pytest src/isaac_so_arm101/assets/foliage_gen/tests -q

# Generate + load in Isaac Sim + screenshot + swing-and-return probe (~1-2 min)
uv run python -m isaac_so_arm101.assets.foliage_gen.visualize --headless
```

The screenshot defaults to `/mnt/user-data/outputs/foliage_preview.png`. If that
directory is missing and cannot be created, `visualize.py` falls back to
`generated/` and says so rather than discarding a finished render. Override with
`--output`.

> `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is unrelated to this module — a ROS 2
> Humble `launch_testing` plugin on the system `PYTHONPATH` fails to import
> under Python 3.11 and breaks *any* pytest run in this repo.

---

## Files

| File | Role |
| --- | --- |
| `generator.py` | `FoliageGenCfg` + `build_foliage_usd(cfg, output_path)`. Authors USD/PhysX directly. |
| `foliage_cfg.py` | Isaac Lab `ArticulationCfg` wrapper (`FOLIAGE_CFG`), mirroring `DUAL_PIPER_CFG`. |
| `visualize.py` | Loads an instance in Isaac Sim, screenshots it, probes leaf deflection. |
| `usd_env.py` | Makes `pxr` importable without starting a Kit app. |
| `tests/test_generator.py` | 32 tests, no Isaac Sim required. |

`build_foliage_usd` writes the USD plus a sidecar `<stem>.meta.json` holding the
full build report (counts, dimensions used, fruit slot positions, occlusion
estimates, and the exact cfg).

---

## Structure

```
trunk                       fixed base, capsule, wood density
└── branch_i                revolute "trunk_to_branch_i", moderate spring
    ├── branch_i_k          revolute "branch_to_branch_i_k"  (level 2)
    ├── leaf_branch_i_j     revolute "petiole_branch_i_j", MUCH weaker spring
    └── fruit_k             FIXED joint "fruit_fix_k", separate rigid body
```

Every branch and leaf is a first-class articulation link with a real joint —
never a parented `Xform`. Per-joint metadata (role, type, axis, stiffness,
damping, range) is written to each joint prim's `customData["foliage"]` and
mirrored into the sidecar JSON.

Defaults produce roughly **130 links / 130 joints**, ~110 leaves, 8 level-1
branches plus ~7 sub-branches, and 3 fruit slots.

### Joint types, and why

| Element | Joint | Rationale |
| --- | --- | --- |
| trunk → world | `PhysicsFixedJoint` | Plant is anchored; the base never moves. |
| trunk → branch, branch → branch | `PhysicsRevoluteJoint` + zero-target angular drive | Branches must yield a little under load but stay essentially in place while leaves are pushed. |
| branch → leaf (petiole) | `PhysicsRevoluteJoint` + zero-target angular drive, **~375× softer** | This *is* the displacement mechanic. |
| branch → fruit | `PhysicsFixedJoint` | The task is *exposing* the fruit, not detaching it. |

**Why a driven revolute rather than anything else.** A `targetPosition = 0`
angular drive is a torsional spring-damper: displace the joint and the drive
pulls it back, with damping bleeding off the overshoot — natural
swing-and-return under a pushing force. An *undriven* revolute would flop and
never recover; a fixed joint would not move at all; a D6/spherical joint would
add DOFs the task does not need and cost solver time across ~110 leaves.

**Hinge axis placement.** Branch hinges are horizontal and perpendicular to the
branch, so a branch swings in the vertical plane containing itself — its natural
load direction. Petiole hinges lie in the blade plane, perpendicular to the leaf's
long axis, so the tip swings along the blade normal: the leaf flaps face-first out
of the way, which is how a pushed leaf actually moves.

Because a single revolute only deflects within one plane, each leaf's blade is
**rolled by a random angle about its own long axis**. A cluster therefore
presents varied hinge directions and yields to a push from any approach angle.
If leaves later need to deflect in-plane as well, the upgrade is a 2-DOF
petiole (two revolutes through a massless intermediate link); this is
deliberately not implemented yet.

### Deliberate physics choices

- **Self-collisions off.** With 100+ leaf links packed into a canopy,
  self-collision dominates solver cost and makes compliant leaves jitter at
  rest. Set in both the USD (`PhysxArticulationAPI`) and `foliage_cfg.py`.
- **Leaf collision is a thin box, not the blade mesh.** A convex hull of a
  near-zero-thickness card is degenerate for PhysX. The visual blade is
  0.4 mm thick; the collision proxy is clamped to a 1.5 mm minimum, below which
  contacts tunnel and jitter. It resizes with the blade (tested).
- **Petiole armature (`1e-5`).** Leaf links are ~0.5 g, which makes the spring
  numerically stiff. Armature adds effective rotor inertia and keeps the solver
  stable without shrinking the physics `dt`.
- **Degrees vs radians.** USD angular drives and revolute limits are in
  *degrees*; `FoliageGenCfg` and Isaac Lab are in *radians*. The conversion
  happens in one place (`_apply_angular_spring`) and is asserted in the tests.

---

## Fruit occlusion

`occlusion_bias` (0–1) is a **sampling weight, not a physical property**. Fruit
anchor candidates are scored by how many leaves sit between them and the camera
(`camera_dir`), and the draw is a softmax over those scores with
`beta = occlusion_bias * 4`:

- `0.0` → uniform draw among candidates
- `1.0` → concentrates on the best-screened candidates

Measured across 12 seeds (deterministic, so these numbers reproduce):

| `occlusion_bias` | mean occluding leaves | mean leaves within 6 cm |
| --- | --- | --- |
| 0.0 | 5.75 | 4.53 |
| 0.3 | 11.33 | 5.81 |
| 0.7 | 13.69 | 6.25 |
| 1.0 | 13.67 | 5.97 |

Chosen slots are also kept `min_fruit_separation` (8 cm) apart so fruit does not
cluster in one pocket of the canopy.

---

## ⚠️ Fill in after measuring the real tree

Every value below is a **placeholder**. The compliance numbers were derived from
static-droop reasoning (what stiffness gives a plausible sag under the link's own
weight), *not* from measurement.

| Parameter | Current | How to measure |
| --- | --- | --- |
| `branch_stiffness` | `1.5` N·m/rad | Hang a known mass at a measured distance along a branch; record tip deflection; `k = m·g·d / θ`. |
| `branch_damping` | `0.05` N·m·s/rad | Displace a branch and release; count oscillations to rest (log-decrement). |
| `petiole_stiffness` | `0.004` N·m/rad | Same as branch, at leaf scale — a light known mass on the blade, measure the droop angle. |
| `petiole_damping` | `4e-5` N·m·s/rad | Flick a leaf; high-speed video; log-decrement. Expect near-critical (leaves barely oscillate). |
| `leaf_length_range` | `(0.04, 0.08)` m | Caliper across a sample of ~30 leaves; take 5th/95th percentile. |
| `leaf_width_ratio` | `0.4` | Mean width / length over the same sample. |
| `leaf_mass` | `0.0005` kg | Weigh 20 leaves on a jeweller's scale, divide. |
| `leaves_per_branch_range` | `(4, 10)` | Count on ~10 branches. |
| `n_branches` / `branch_levels` | `8` / `2` | Count primary branches off the trunk and how many split further. |
| `branch_length_range` | `(0.15, 0.35)` m | Tape measure, primary branches only. |
| `trunk_height` / `trunk_radius` | `0.5` / `0.022` m | Direct. |
| `fruit_radius_range` | `(0.02, 0.035)` m | Whatever the target fruit actually is. |
| `camera_dir` | `(0, -0.9, 0.44)` | Set from the real rig's camera pose relative to the plant. |

**The invariant that must survive re-measurement:**
`petiole_stiffness << branch_stiffness`. `FoliageGenCfg.validate()` rejects any
cfg where it does not hold, but the ratio should stay in the hundreds — leaves
have to yield to a push that barely moves the branch carrying them.

---

## Future reward hook (not implemented here — belongs in `training/`)

This module only builds the asset. When the leaf-displacement task is written,
Infinigen-Articulated's reward pattern for "reveal / actuate a part" tasks
adapts directly. Their shaping is

```
r = T(k1 · ‖p_eef − p_target‖) + w1 · T(k2 · (1 − q̂)) − λ_a · ‖a‖
where T(x) = 1 − tanh(x)
```

with `q̂` the normalised joint progress of the part being actuated. For leaf
displacement the natural analog of `q̂` is **`visibility_frac`**: the fraction of
the fruit's silhouette (or bounding sphere) unoccluded from the camera's current
view. So `p_target` becomes the target leaf region, and the second term rewards
driving `visibility_frac → 1`. `T(x) = 1 − tanh(x)` is smooth and bounded, and
worked across their door / toaster / fridge tasks. The generator already reports
per-slot occlusion counts, which give a cheap geometric stand-in for
`visibility_frac` before a render-based one is wired up.

---

## Where this plugs into a task cfg

**Not wired in** — this is a standalone loadable asset module, and nothing under
`training/` or any registered task was modified. To use it:

```python
from isaac_so_arm101.assets.foliage_gen.foliage_cfg import FOLIAGE_CFG
from isaac_so_arm101.robots.dual_piper.dual_piper import DUAL_PIPER_CFG

@configclass
class LeafDisplacementSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    plant: ArticulationCfg = FOLIAGE_CFG.replace(prim_path="{ENV_REGEX_NS}/Plant")
```

This matches how `training/dual_piper_teacher_joint_pos_env_cfg.py` binds its
robot (`DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")`).

Set `plant.init_state.pos` so the canopy sits inside both arms' reachable
workspace. `FOLIAGE_CFG` points at `generated/foliage_seed0.usd`, which must be
generated first; pass a different path (and the matching `FoliageGenCfg`) to
`make_foliage_cfg()` for per-seed domain randomisation.

**One deliberate deviation from repo convention:** the robots package
re-exports its cfg (`from isaac_so_arm101.robots import DUAL_PIPER_CFG`), but
`assets/__init__.py` re-exports *nothing*. Importing `foliage_cfg` pulls in
`isaaclab`, and importing `generator` bootstraps the USD bindings — neither
should be a side effect of `import isaac_so_arm101.assets`. Import the
submodules explicitly instead.

`foliage_cfg.py` restates the spring gains as `ImplicitActuatorCfg` because
Isaac Lab's actuator model **overrides USD drive gains at load time** — omit
them and the springs baked into the USD are silently replaced by Isaac Lab
defaults.

---

## Explicit non-goals (current scope)

- No texture / visual matching to any specific real tree photo.
- No detachment mechanics. Fruit attachment is FIXED; leaves displace but never
  detach. There are deliberately no break thresholds or two-stage couplings.
- No wind or disturbance forces.
- No modification to `training/` or any registered task.

---

## Notes on `usd_env.py`

The `pxr` bindings live inside the `isaacsim` wheel under
`isaacsim/extscache/omni.usd.libs-*`, which is not on `sys.path`, and their
extension modules resolve `libusd_*.so` through `DT_NEEDED` entries the loader
cannot find without `LD_LIBRARY_PATH` — read once at process start.

`ensure_pxr()` handles this in-process by pre-loading those libraries with
`RTLD_GLOBAL`, so the loader satisfies later references from the global symbol
namespace. Two details matter:

1. `PXR_PLUGINPATH_NAME` must be set **before** the libraries load — the Plug
   registry reads it during `libusd_tf` static initialisation, and PhysxSchema
   is a codeless schema that resolves entirely through it.
2. Only a narrow set of libraries is pre-loaded. Loading *every* `.so` in those
   directories aborts the process, because MaterialX ships both plain and
   version-suffixed sonames and registering both raises
   `A type with name 'none' is already registered`.

An earlier version re-executed the interpreter with `LD_LIBRARY_PATH` set. That
works for scripts but silently breaks `pytest`: the replacement process inherits
pytest's captured stdout and all output is discarded.
