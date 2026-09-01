# Static-arm wrist-camera depth test — passing run

- script: `scripts/analysis/static_depth_test.py` (default `--mount urdf`)
- run: 2026-08-17 (first run 2026-08-14, same verdict)
- setup: plain USD `Camera` prim under `left_link6`, Isaac Lab `Camera` sensor attached
  with `spawn=None` and an IDENTITY offset; 1 env, 320x240, static arms
- mount: pos `(-0.08374, 0.001113, 0.035)` quat wxyz ROS `(0.92388, 0.0, 0.0, -0.382683)`
  — the post-flip URDF chain
- gates: `|du|,|dv| <= 5.0 px`, `|dz| <= 1.0 cm`

**PASS — 0 problems, 1 note.** Worst pixel error 0.83 px, worst depth error 0.13 cm,
behind-lens sphere absent, exposure sane on geometry. Console output verbatim below.

Three things worth reading off this run:

1. **CHECK 2's 344.6 mm / 78.4° is expected, not a failure.** The USD prim transform and
   `Camera.data.pos_w` agree with *each other* to 0.0000 mm and both disagree with the
   PhysX composition — the stale-USD-stage signature (both read the stage via
   `XformPrimView`; PhysX writes link poses to Fabric, so the stage keeps `left_link6` at
   rest). The task prompt asked this check to assert <1 mm / <0.1°, which is unsatisfiable
   as written: no USD-side readback tracks PhysX. It is reported as a NOTE and CHECK 5 is
   the arbiter — CHECK 5 passing sub-pixel proves the renderer keys off Fabric, i.e. the
   composed mount. Never place anything through `Camera.data.pos_w`.
2. **The A/A control is what makes CHECK 6 readable.** An identical scene rendered twice
   still churns ~195 px of depth and 450 px of RGB. The A/B test's 233 px is *below* the
   noise the scene generates on its own. Without the control that 233 px reads as "the
   behind-camera sphere is rendering" — a false verdict this test produced twice.
3. **Judge exposure on finite-depth pixels only.** Whole-frame mean is 240.6 because 92.8%
   of a wrist-cam frame is dome background; on geometry alone it is 233.7 with 0.00%
   saturated. The old "rgb mean 239.2 / 93.5% infinite depth" reading was not an exposure
   bug, and the older "max 13/255 greyscale" symptom was a 98x70 sampling artifact.

Establishes: the corrected mount (the `-1.5708` pitch on `left_zed_mount_joint`) renders a
geometrically correct wrist view, projection and depth both inside gate — **in sim**.
Establishes nothing about the physical rig: `scripts/hw/collect_handeye.py` has still never
been run, and the only hardware evidence is one tape measurement of one standoff (60 mm
measured, 58.4 mm post-flip, 42.4 mm pre-flip).

**Live window — resolved 2026-08-17, no dependency surgery.** The Isaac venv has both
`opencv-python 4.13.0.92` and `opencv-python-headless 4.11.0.86` installed over each
other; the headless files won, so `cv2.getBuildInformation()` reports `GUI: NONE`. Since
`isaacsim_core 5.1.0.0` pins the headless build, fixing cv2 would mean breaking Isaac's
pin — so the script no longer tries. `matplotlib 3.10.3` and `tkinter` are both already
present and `TkAgg` is already matplotlib's default backend, so `--viewer` (default
`auto`) falls back to a matplotlib window when cv2 has no GUI, and `--no-window` is no
longer required. The view is RGB on the left with a `+` and a label at each sphere's
*predicted* pixel — so CHECK 5's agreement is visible, not just tabulated — and depth on
the right in a fixed-scale turbo colourmap with a metres colourbar, no-return pixels
black, and a live frame counter plus coverage percentage in the title. Colour limits are
frozen at the 2nd/98th percentile of the first frame, because per-frame autoscaling makes
the bar twitch on render noise in a static scene. `live_camera_view.py` (Isaac GUI
viewport, no cv2) remains the way to watch a feed inside the Isaac GUI itself.

```
==============================================================================
STATIC-ARM DEPTH TEST — live RGB + depth window
==============================================================================

==============================================================================
CHECK 0 — scene setup
==============================================================================
  hidden   /World/envs/env_0/Robot/left_zed_camera_center/visuals
  kept (collision, untouched)  /World/envs/env_0/Robot/left_zed_camera_center/collisions
  camera prim   /World/envs/env_0/Robot/left_link6/wrist_cam
  mount preset  --mount urdf
  offset pos    (-0.08374, 0.001113, 0.035)
  offset quat   (0.92388, 0.0, 0.0, -0.382683)  (wxyz, ROS)
  prim carries  (-0.0, 0.92388, -0.382683, -0.0)  (wxyz, OpenGL)

==============================================================================
CHECK 1 — T_world_optical — composed ONCE, from the directly-set mount
==============================================================================
  link6 pos_w (PhysX)   [0.048184 0.074746 0.5657  ]
  link6 quat_w (PhysX)  [-0.850187 -0.120694 -0.219008  0.463305]
  T_world_optical pos   [0.018482 0.122606 0.636875]
  T_world_optical quat  [-0.608172 -0.027696 -0.248524  0.75339 ]  (wxyz, ROS)
  every sphere world position below is derived from this and nothing else

==============================================================================
CHECK 2 — pose sanity — does the renderer key off this same transform?
==============================================================================
  reference = the CHECK 1 composition above

  USD prim world transform           pos [0.083716 0.151113 0.299663]
                                     quat [ 0.681134 -0.258544  0.624186 -0.28214 ]
                                     delta vs reference: 344.6451 mm, 78.4312 deg
  Camera.data (sensor readback)      pos [0.083716 0.151113 0.299663]
                                     quat [ 0.681134 -0.258544  0.624186 -0.28214 ]
                                     delta vs reference: 344.6451 mm, 78.4312 deg

  USD vs sensor readback: 0.0000 mm, 0.0000 deg
  -- NOTE: both readbacks agree with each other (0.0000 mm) but differ from the PhysX
     composition by 344.6451 mm / 78.4312 deg — the stale-USD-stage signature. Do NOT
     place anything through Camera.data.pos_w. CHECK 5 decides which pose the renderer
     actually uses.

==============================================================================
CHECK 3 — intrinsics, read back off the live sensor
==============================================================================
     112.0878     0.0000   160.0000
       0.0000   112.0878   120.0000
       0.0000     0.0000     1.0000
  fx 112.0878  fy 112.0878  cx 160.0000  cy 120.0000
  horizontal half-FOV 54.9869 deg
  vertical   half-FOV 46.9525 deg

==============================================================================
CHECK 4 — sphere placement — optical -> world, computed once
==============================================================================
  red      optical [0.  0.  0.4] -> world [ 0.122705 -0.040658  0.98685 ]
  green    optical [ 0.15 -0.12  0.6 ] -> world [ 0.024391 -0.241275  1.151128]
  blue     optical [-0.15 -0.12  0.8 ] -> world [ 0.154119 -0.052123  1.429323]
  yellow   optical [0.3  0.12 0.6 ] -> world [ 0.208818 -0.409481  1.017737]
  magenta  optical [-0.3   0.12  0.6 ] -> world [0.364051 0.132087 1.224151]
  white    optical [ 0.   0.  -0.4] -> world [-0.085742  0.285869  0.2869  ]

  frame 320x240  rgb mean 240.5  max 250  finite depth 5557/76800 (7.2%)

==============================================================================
CHECK 5 — predicted vs actual pixel, and depth vs true optical Z
==============================================================================
  gates: |du|,|dv| <= 5.0 px, |dz| <= 1 cm

  red      pred ( 160.00, 120.00)  act ( 159.78, 119.42)  du   0.22 dv   0.58  area   153 px
           depth meas 0.3707 m  expected surface 0.3700 m  dz 0.07 cm
  green    pred ( 188.02,  97.58)  act ( 187.37,  97.13)  du   0.65 dv   0.45  area    68 px
           depth meas 0.5727 m  expected surface 0.5714 m  dz 0.13 cm
  blue     pred ( 138.98, 103.19)  act ( 138.15, 102.52)  du   0.83 dv   0.67  area    33 px
           depth meas 0.7711 m  expected surface 0.7708 m  dz 0.03 cm
  yellow   pred ( 216.04, 142.42)  act ( 215.68, 142.00)  du   0.37 dv   0.42  area    87 px
           depth meas 0.5731 m  expected surface 0.5736 m  dz 0.05 cm
  magenta  pred ( 103.96, 142.42)  act ( 103.22, 141.84)  du   0.74 dv   0.58  area    86 px
           depth meas 0.5731 m  expected surface 0.5736 m  dz 0.05 cm

==============================================================================
CHECK 6 — the sphere behind the lens must not appear
==============================================================================
  A/A control (parked both times, identical scene):
    RGB   changed 450 px, max delta 130/255
    DEPTH newly-occupied 19 px, moved 176 px -> 195 px

  A/B test (white at optical (0.0, 0.0, -0.4) vs parked at (0.0, 0.0, -50.0)):
    RGB   changed 233 px (0.3034%), max delta 70/255
    DEPTH newly-occupied 8 px, moved 176 px -> 184 px total
    noise floor 195 px -> threshold 585 px
    OK — the behind-camera sphere does not appear, in depth or RGB, beyond the noise floor

==============================================================================
CHECK 7 — exposure and depth coverage
==============================================================================
  whole frame  : rgb mean 240.6  min 1  max 245   (92.8% is background, no geometry)
  geometry only: mean 233.7  min 138  max 242  saturated(>=250) 0.00%
  finite depth 5568/76800 (7.2%)
  depth range 0.0298 .. 0.7965 m

  OK — exposure is sane on geometry (0.00% saturated). The high whole-frame mean is the
  dome background, which is expected for a wrist camera aimed at open space.

==============================================================================
SUMMARY — 0 problem(s), 1 note(s)
==============================================================================
  no problems — the depth test passed
  NOTE    1. both readbacks agree with each other (0.0000 mm) but differ from the PhysX
             composition by 344.6451 mm / 78.4312 deg — the stale-USD-stage signature.
             Do NOT place anything through Camera.data.pos_w. CHECK 5 decides which pose
             the renderer actually uses.
```

## Per-sphere summary

| sphere | \|du\| px | \|dv\| px | dz cm | blob area px |
|---|---|---|---|---|
| red | 0.22 | 0.58 | 0.07 | 153 |
| green | 0.65 | 0.45 | 0.13 | 68 |
| blue | 0.83 | 0.67 | 0.03 | 33 |
| yellow | 0.37 | 0.42 | 0.05 | 87 |
| magenta | 0.74 | 0.58 | 0.05 | 86 |

The residual is a consistent ~0.2–0.8 px up-and-left bias, largest for the smallest blob
(blue, 33 px). That is the centroid bias of a hue mask on an anti-aliased edge, not a pose
error — a pose error would grow with distance from the principal point, and it does not
(red, dead centre, is not the smallest error).

## What the pass does NOT establish — `--mount preflip` control, 2026-08-17

Run: `--mount preflip --no-window`. Verdict **2 problems**, but read *which* two before
crediting the test with catching the bug.

| sphere | \|du\| px | \|dv\| px | dz cm | blob area px | |
|---|---|---|---|---|---|
| red | 0.00 | **6.31** | 0.68 | **16** (was 153) | PIXEL |
| green | 1.00 | 0.28 | 0.11 | 76 | ok |
| blue | 0.60 | 0.23 | 0.11 | 42 | ok |
| yellow | — | — | — | **not found** | missing |
| magenta | 0.67 | 0.62 | 0.02 | 112 | ok |

**The projection and depth loop is self-consistent under a 90°-wrong mount.** Every
sphere that is cleanly in view scores sub-pixel and sub-millimetre — as good as the urdf
run. This is by construction: CHECK 4 places each sphere at `CAM_P + R_OPT @ p_opt` using
the *selected* mount's composition, and CHECK 5 predicts the pixel from the same optical
coordinates, so the loop closes for whatever mount it is handed. **CHECK 5's gates cannot
distinguish the two mounts on geometry.**

The two failures are occlusion, not geometry. Preflip aims the lens into clutter —
finite depth 69.5% vs urdf's 7.2%, depth range out to 19.99 m (it is looking at the
ground plane). Red survives as a 16 px sliver, which drags its hue-mask centroid 6.31 px
off; yellow is buried outright. Change the arm pose or move the spheres and preflip would
plausibly come back clean.

So: this test earns the claim **"the renderer keys off the PhysX-composed mount, not the
stale USD pose"** — which is the claim that matters for the 344.6 mm NOTE, and it is
worth having. It does **not** earn "the mount is correct". That rests on the separate
evidence: the URDF fixed-joint chain arithmetic, the live GUI view, and one 60 mm tape
measurement of one standoff.

## The negative control — `--place-mount`, added 2026-08-17

Spawns the camera prim at `--mount` while placing the spheres through a *different*
mount, injecting a known geometric error. **The verdict inverts:** the gates are then
required to fire, and a clean run prints `CONTROL FAILED`, because that would mean CHECK 5
cannot see an error of that size and every previous PASS is worth less.

Each sphere is also re-projected through the **spawn** mount ("truth"). That separates
*the gates fired because of the injected error* from *the gates fired because something
else broke* — if a sphere matches neither mount, it is a real `PROBLEM` in any mode, and
the summary reports `CONTROL INCONCLUSIVE`.

**Prefer `--place-mount nudge`** (graded), not `--place-mount preflip` (coarse). urdf and
preflip are 90.0000° / 26.68 mm apart, which throws every sphere off-frame or behind the
lens — red's truth pixel is at v = 1870 on a 240-row image, and yellow and magenta sit at
optical z = −0.094 m. All five come back "not found", so the gates do fire and the control
passes, but only on the coarsest possible signal, and the `act`-vs-`truth` comparison
never runs. `nudge` perturbs the spawn mount by `--nudge-deg` (about optical Y) and
`--nudge-mm` (along optical X) instead, keeping everything on screen.

### Measured — `--headless --place-mount nudge`, 2026-08-17

`CONTROL PASSED`. Injected 0.0000 mm / 5.0000 deg. Every sphere misses the PLACE-mount
prediction by ~10 px **and lands on the SPAWN-mount truth sub-pixel**, which is the whole
point: the renderer is correct, only the injected error is wrong, and CHECK 5 caught it.

| sphere | miss vs `pred` (du, dv) | vs `truth` (du, dv) | dz cm | gates |
|---|---|---|---|---|
| red | 9.43, 0.51 | 0.38, 0.51 | 0.09 | PIXEL |
| green | 10.63, 1.40 | 0.02, 0.81 | 1.54 | PIXEL+DEPTH |
| blue | 9.35, 0.41 | 0.64, 0.62 | 1.00 | PIXEL |
| yellow | 12.41, 0.68 | 0.41, 0.43 | 2.60 | PIXEL+DEPTH |
| magenta | 10.94, 1.38 | 0.81, 0.52 | 2.31 | PIXEL+DEPTH |

Two things the offline prediction got wrong, both in the control's favour:

- **DEPTH fires too, on 3 of 5.** Rotating the placement frame about optical Y moves an
  off-axis sphere's z-component (yellow: 0.600 -> 0.572 m), so `dz` reaches 2.60 cm
  against a 1 cm gate. Only red, on the axis, keeps `dz` negligible at 0.09 cm. The
  control therefore trips two independent gates, not one.
- The pixel predictions themselves were exact — the measured `truth` column reproduced the
  offline figures (169.81 / 198.67 / 148.97 / 228.86 / 115.70) to 0.01 px.

The coarse `--place-mount preflip` run also passes, but as predicted only via 5x
"not found"; its truth pixels land at v = 1870.3, 585.2, 738.8 and two spheres at optical
z = −0.094 m. Note its behind-lens sphere sits at optical z **+0.026 m** in the spawn
frame — genuinely in front of the lens — which is exactly why CHECK 6 is downgraded to
informational when the mounts are split.

Sensitivity, from the offline sweep (2° and 10° not run live):

| `--nudge-deg` | injected | gap, px (min–max) | all in frame | gates |
|---|---|---|---|---|
| 2.0 | 1.990° | 3.91 – 5.00 | yes | silent |
| **5.0** (default) | 4.996° | 9.81 – 12.87 | yes | **fire** (measured above) |
| 10.0 | 9.998° | 19.76 – 27.21 | yes | fire |

So **CHECK 5's pixel sensitivity threshold is ≈2.5°** at these intrinsics and standoffs.
Below that a mount error passes silently. Worth remembering before reading any future PASS
as "the mount is right to within a degree" — it is not that tight, and hand-eye is still
the only thing that can settle the real number.

**Regression check:** the normal `--headless` run in the same batch still reports
`no problems`, with CHECK 4's world positions identical to the run recorded above.

### Confirmed visually, live — 2026-08-17

Screenshots in `~/Pictures/Screenshots/` (`default_`, `nudge-2`, `_nudge`, 13:01–13:03)
show the live window for the normal run, the 2° probe and the 5° control. They form a
sensitivity ladder that is easier to read than the tables: at default every `+` is
dead-centre on its sphere; at 2° the offset is slight and the gates stay silent; at 5°
every `+` sits visibly left of its sphere in the same direction, and all five gates fire.

Two incidental confirmations from those frames: the **gripper is visible bottom-right** in
both RGB (white curved shape) and depth (blue wedge, 0.05–0.15 m), which is where a wrist
camera aimed along the approach axis should see its own fingers; and depth coverage reads
7.2–7.3% in all three, matching the logged 7.2%.

**The Tk-inside-Kit worry was unfounded.** Those frames were captured with the Isaac Sim
5.1.0 GUI open directly behind a live matplotlib window (frames 12 and 17), so the two
event loops coexist. `--headless` is not required for the live view; it is only useful for
measurement-only runs.
