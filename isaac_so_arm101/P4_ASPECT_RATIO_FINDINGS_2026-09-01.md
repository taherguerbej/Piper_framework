# Can the sim camera's aspect ratio be fixed at the source? — measured

Answers the three questions asked of the 1.375-vs-1.778 mismatch found while implementing
P4 Track A. **Nothing was changed and no data was generated.** All figures below are from
the installed `isaaclab` source (2.3.0, `.venv/lib/python3.11/site-packages/isaaclab`) and
from exact geometry; no Isaac run was needed to reach the verdict.

| Q | verdict |
|---|---|
| **1** independent h/v FOV? | **NO.** The cfg field exists and is inert — Omniverse forces square pixels, and IsaacLab's readback hard-codes `f_y = f_x`. |
| **2** a 16:9 resolution instead? | **YES, this works** — aspect is set by the pixel grid. `196x112` is the best fit near budget. **But it buys 0.0 mm of accuracy** (see §3). |
| **3** fallbacks | Needed regardless, because aspect was never the thing costing millimetres. |

---

## 1. The renderer forces square pixels. Three independent confirmations

`PinholeCameraCfg` *looks* like it supports it — `sensors_cfg.py:72` declares
`vertical_aperture: float | None = None`, and `from_intrinsic_matrix()` accepts a full
`[f_x, 0, c_x, 0, f_y, c_y, 0, 0, 1]`. Both are traps. In the installed source:

1. **`sensors/camera/camera.py:572-602`, `_update_intrinsic_matrices`.** Docstring: *"We
   assume square pixels."* Inline: *"currently rendering does not use aperture offsets or
   vertical aperture."* The code reads only `GetFocalLengthAttr` and
   `GetHorizontalApertureAttr`, then sets **`f_y = f_x`** literally. `verticalAperture` is
   never read back.
2. **`camera.py:130-131`.** When `vertical_aperture is None` — the repo's case — it is
   overwritten with `horizontal_aperture * height / width`, i.e. square pixels by
   construction.
3. **`utils/sensors.py`, `convert_camera_intrinsics_to_usd`.** The `from_intrinsic_matrix`
   and `set_intrinsic_matrices` paths warn *"Camera non square pixels are not supported by
   Omniverse. The average of f_x and f_y are used"* and then build
   `horizontal_aperture = pixel_size * width`, `vertical_aperture = pixel_size * height`,
   `focal_length = pixel_size * (f_x + f_y) / 2`. **A non-square K is silently averaged
   away** — to `omni.log.warn`, which does not surface in a training log.

The repo's `wrist_cam` is a `TiledCameraCfg` (`dual_piper_vision_env_cfg.py:260`) and
`TiledCamera(Camera)` (`tiled_camera.py:30`) inherits `_update_intrinsic_matrices`
unchanged, so it is on exactly this path.

**The practical kill, beyond the source comments.** Even granting the best case — that the
RTX renderer secretly honours `verticalAperture` against its own documentation — the value
would be **unverifiable with this repo's instruments**. `data.intrinsic_matrices` would keep
reporting `f_y = f_x`, so TEST 1's live-K check (`p4t1_live_k.py`) and
`p3_isaac_replication.py:485`'s `dK > 0.05 -> ABORT` gate would both pass on a camera whose
true vertical field was something else entirely. A quantity the pipeline cannot measure is not
one to build a dataset on.

**Second, smaller casualty, same root:** Omniverse also rejects principal-point offsets
(*"aperture offsets are not supported"*, `sensors.py:112`, ticket OM-42611). The real ZED's
`cy = 139.4` sits **+4.4 px** below centre at 480x270 — **1.38 deg** of vertical asymmetry
(37.26 deg down vs 35.48 deg up) that the sim forces to a symmetric `c_y = H/2`. This is the
same asymmetry that produced the 37.3-vs-36.4 "drift" that turned out not to be drift. It
cannot be modelled at any resolution.

---

## 2. Aspect CAN be matched — by choosing the resolution

With square pixels forced, `fx = fy`, so the frustum's shape is exactly the pixel grid's
shape: `tan(h_half) / tan(v_half) = W / H`. Matching the ZED's **480/270 = 1.7778** is
therefore a resolution choice, not an FOV choice. Both dimensions must stay divisible by 14
(DINOv2 patch size, `dual_piper_vision_env_cfg.py:84`).

| W x H | aspect | vs 16:9 | pixels | x budget | fx @55 deg | v_half |
|---|---|---|---|---|---|---|
| **224 x 126** | 1.7778 | **exact** | 28 224 | 1.64x | 78.42 | 38.78 deg |
| **196 x 112** | 1.7500 | −1.56 % | 21 952 | 1.27x | 68.62 | 39.22 deg |
| 168 x 98 | 1.7143 | −3.57 % | 16 464 | 0.95x | 58.82 | 39.80 deg |
| 182 x 98 | 1.8571 | +4.46 % | 17 836 | 1.03x | 63.72 | 37.56 deg |
| 154 x 84 | 1.8333 | +3.13 % | 12 936 | 0.75x | 53.92 | 37.92 deg |
| *154 x 112 (current)* | *1.3750* | *−22.7 %* | *17 248* | *1.00x* | *53.92* | *46.09 deg* |

**Closest valid option: `196 x 112`.** It keeps the validated height, is 1.56 % off 16:9, and
costs 1.27x the pixel budget. `224 x 126` is exact but 1.64x. `168 x 98` matches the pixel
count almost exactly (0.95x) at 3.57 % aspect error.

### Does it change the measured accuracy floor? **Yes, and it must be re-measured.**

Not a free relabelling — every measured number in P2/P3/P4 is tied to 154x112:

* **P0.5's optimum was a crossing point, not a plateau.** Bearing improves with resolution
  while **range degrades**, and 154x112 is where they cross. Moving to 196x112 raises `fx`
  from 53.92 to 68.62 (+27 %), which moves both terms in opposite directions. The sign of
  the net change is not predictable from the existing data.
* **P4 TEST 4 measured how much resolution matters, and it is a lot**: 5 cm at 92x67 was
  **1.63 mm worse at 0.5 m** than 3 cm at 154x112 at matched footprint (p = 0.0003) —
  comparable to the entire 2.04 mm floor. Resolution moves footprint *and* `f_px`.
* **`depth_reduce`'s 1.0 px core floor was sized at 154x112**, where the 25 mm sphere is
  2.70 px in radius. At 196x112 it is 3.43 px, so `0.20x r_mask` = 0.686 px — still under the
  floor, so the floor still binds, but the calibration behind it shifts.
* `labels.IMAGE_WIDTH/HEIGHT` is **FROZEN** in the contract (§7) and pinned by
  `test_labels.py::test_resolution_is_the_p2_optimum` and the sweep's `RESOLUTIONS[1]`.

The instrument already exists: `scripts/analysis/p05_resolution_sweep.py`, ~20 min, with
`RESOLUTIONS` at `:223`. Adding `(196,112)` and `(224,126)` re-measures the floor directly.

---

## 3. The result that matters: **aspect is not what costs millimetres**

Express every option as one number — `r = f_true / f_sim`, the scale error between the ray
map the network learned and the ray map the deployed image actually has. Vertical position
error at range `Z` is then exactly `Z * tan(theta) * (r - 1)`, with `theta` the true field
angle. This is resolution-independent, so all five options are directly comparable.

| strategy | `r` | wasted (black) pixels | 5 deg | 20 deg | 36.4 deg (field edge) |
|---|---|---|---|---|---|
| naive **stretch** to 154x112 | 1.4097 | 0 % | 17.9 mm | 74.6 mm | **150.9 mm** |
| **scale-to-width + pad** | 1.0903 | 22.7 % | 4.0 mm | 16.4 mm | 33.3 mm |
| **scale-to-`f_sim` + pad** | 1.0000 | 34.9 % | **0.0** | **0.0** | **0.0** |
| **16:9 sim resolution**, `HALF_FOV_DEG = 55` | 1.0903 | **0 %** | 4.0 mm | 16.4 mm | 33.3 mm |
| **16:9 sim resolution + `HALF_FOV_DEG = 52.64`** | 1.0000 | **0 %** | **0.0** | **0.0** | **0.0** |

At Z = 0.50 m, against the measured **2.04 mm** floor.

> **Rows 2 and 4 have the identical `r`.** Fixing the aspect ratio at the source removes the
> wasted pixels and **not one millimetre of geometric error**. Algebraically
> `r = tan(55.00 deg) / tan(52.64 deg) = 1.0903` — it depends only on the two horizontal
> half-fields and is independent of `W` and `H`. **The error is entirely the FOV-SIZE
> mismatch (55.00 vs 52.64 deg), not the FOV-shape mismatch.**

So the two questions separate cleanly, and they have different prices:

* **Shape (aspect 1.375 vs 1.778)** — costs **wasted pixels only**: 22.7 % of every frame
  black under scale-to-width, or 34.9 % under exact scale-to-`f_sim`. Fixable by resolution.
  Requires re-measuring the floor. **Touches no pre-registered metric.**
* **Size (`HALF_FOV_DEG` 55.00 vs 52.64)** — costs **all of the millimetres**: 4.0 mm at
  5 deg rising to 33.3 mm at the field edge, against a 2.04 mm floor. Fixable by one
  constant. **But `HALF_FOV_DEG` is the 55 deg circular cone `model_399` was accepted on**
  (gate 1.0379, static in-view 0.7786) and it drives `labels.default_intrinsics()`, hence
  every label. That is the re-pre-registration decision.

### The fallbacks, if neither source fix is taken

**Pad** — `r = 1.0903`, 4.0-33.3 mm, 22.7 % of every image black in pixels the network never
saw in training. Or `r = 1.0000`, zero geometric error, 34.9 % black. The choice inside the
pad family is a straight trade of wasted pixels against millimetres.

**Stretch** — `r = 1.4097`, **17.9-150.9 mm**, no wasted pixels. That is **8.8x to 74x the
2.04 mm floor**, and at the field edge it exceeds the target's own 25 mm radius by 6x. Not a
viable option; it is listed to price it, not to offer it.

**A third option that falls out of the algebra:** pad the SIM frames the same way the real
frames will be padded. The black border then appears in training too, so sim and deployment
see the identical geometry including the border. It costs the same wasted pixels but removes
the domain gap rather than the geometry error — and it needs no constant change and no
re-pre-registration. Worth pricing against the source fixes before choosing.

---

## Recommendation

The aspect ratio is **fixable and worth fixing eventually**, but it is not urgent and it is
not what the mm budget is being spent on. The `HALF_FOV_DEG` size mismatch is. Ordering:

1. **Decide `HALF_FOV_DEG` first** (55.00 -> 52.64). It is one constant, it carries 100 % of
   the geometric error, and it redefines the v5-S gate — so it must be settled before any
   dataset exists, not after.
2. **Then decide the resolution**, since a 16:9 change means re-running the P0.5 sweep, and
   both changes land in `default_intrinsics()` together. Doing them in one re-measurement is
   cheaper than two.
3. **Only then** pick the deployment resize, which by then may be a uniform scale with no
   padding at all.
