# Sim camera verification — sphere layout + depth check (6.1)

- script: `scripts/analysis/sim_camera_verification.py --mount urdf`
- render: single `isaaclab.sensors.Camera`, 1 env, 320x240
- lens: focal 7.34 cm, horizontal aperture 20.955, vertical aperture 15.716250, clip (0.05, 5.0) — the ZED values from `docs/camera_integration.md` sec.3
- mount: pos `(-0.08374, 0.001113, 0.035)` quat wxyz ROS `(0.92388, 0.0, 0.0, -0.382683)`
- gates: |du|,|dv| <= 5.0 px, |dz_surface| <= 1.0 cm
- artefacts: `outputs/sim_camera_verification/`

## CHECK 0 — scene setup

  hidden  /World/envs/env_0/Robot/left_zed_camera_center/visuals

## CHECK 1 — camera world pose — sensor vs PhysX composition

  Camera.data.pos_w        = [0.083716 0.151113 0.299663]
  Camera.data.quat_w_ros   = [ 0.681134 -0.258544  0.624186 -0.28214 ]
  PhysX link6 x mount pos  = [0.018482 0.122606 0.636875]
  PhysX link6 x mount quat = [-0.608172 -0.027696 -0.248524  0.75339 ]
  disagreement             = 344.6451 mm, 78.4312 deg

## CHECK 2 — intrinsics, read back off the live sensor

  K (Camera.data.intrinsic_matrices[0]):
    [  112.0878     0.0000   160.0000]
    [    0.0000   112.0878   120.0000]
    [    0.0000     0.0000     1.0000]
  fx = 112.0878   fy = 112.0878   cx = 160.0000   cy = 120.0000
  horizontal half-FOV from fx = 54.9869 deg
  vertical   half-FOV from fy = 46.9525 deg
  prim attrs: focal 7.340000  h_aperture 20.955000  v_aperture 15.716250
  fy implied by the prim's vertical aperture = 112.0878 (reported 112.0878, delta 0.0000)

## CHECK 3 — sphere layout — placed through the live camera pose

| sphere | spec optical (x, y, z) | read back from sim | residual (mm) |
|---|---|---|---|
  red      spec [0.  0.  0.4]  readback [0.  0.  0.4]  residual 0.0000 mm
| red | (+0.000, +0.000, +0.400) | (+0.000000, +0.000000, +0.400000) | 0.0000 |
  green    spec [ 0.15 -0.12  0.6 ]  readback [ 0.15 -0.12  0.6 ]  residual 0.0000 mm
| green | (+0.150, -0.120, +0.600) | (+0.150000, -0.120000, +0.600000) | 0.0000 |
  blue     spec [-0.15 -0.12  0.8 ]  readback [-0.15 -0.12  0.8 ]  residual 0.0000 mm
| blue | (-0.150, -0.120, +0.800) | (-0.150000, -0.120000, +0.800000) | 0.0000 |
  yellow   spec [0.3  0.12 0.6 ]  readback [0.3  0.12 0.6 ]  residual 0.0000 mm
| yellow | (+0.300, +0.120, +0.600) | (+0.300000, +0.120000, +0.600000) | 0.0000 |
  magenta  spec [-0.3   0.12  0.6 ]  readback [-0.3   0.12  0.6 ]  residual 0.0000 mm
| magenta | (-0.300, +0.120, +0.600) | (-0.300000, +0.120000, +0.600000) | 0.0000 |
  white    spec [ 0.   0.  -0.4]  readback [-0.  -0.  -0.4]  residual 0.0000 mm
| white | (+0.000, +0.000, -0.400) | (-0.000000, -0.000000, -0.400000) | 0.0000 |

## CHECK 4 — predicted vs actual pixel, and depth vs true optical Z

  frame: 320x240  rgb mean 239.2  max 243  finite depth px 4995/76800

Gate on `dz_surface`, not `dz_centre`: the depth buffer sees the sphere's front surface, which for r = 0.03 m sits up to 3 cm nearer than its centre. `z_expected = Cz * (1 - r/|C|)`. `dz_centre` should land at very nearly -r.

| sphere | u_pred | v_pred | u_act | v_act | \|du\| | \|dv\| | blobs | area px | z_true | z_expected | z_depth | dz_surface (cm) | dz_centre (cm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  red      predicted ( 160.00,  120.00)  NOT FOUND in frame
| red | 160.00 | 120.00 | — | — | — | — | 0 | 0 | 0.4000 | 0.3700 | — | — | — |
  green    predicted ( 188.02,   97.58)  NOT FOUND in frame
| green | 188.02 | 97.58 | — | — | — | — | 0 | 0 | 0.6000 | 0.5714 | — | — | — |
  blue     predicted ( 138.98,  103.19)  NOT FOUND in frame
| blue | 138.98 | 103.19 | — | — | — | — | 0 | 0 | 0.8000 | 0.7708 | — | — | — |
  yellow   predicted ( 216.04,  142.42)  NOT FOUND in frame
| yellow | 216.04 | 142.42 | — | — | — | — | 0 | 0 | 0.6000 | 0.5736 | — | — | — |
  magenta  predicted ( 103.96,  142.42)  NOT FOUND in frame
| magenta | 103.96 | 142.42 | — | — | — | — | 0 | 0 | 0.6000 | 0.5736 | — | — | — |

Cross = predicted, circle = measured centroid: `outputs/sim_camera_verification/frame_annotated.png`.
  -> 5/5 spheres over the pixel gate, 5/5 over the depth gate

## CHECK 5 — the sphere behind the lens must not appear

  white-ish pixels in the frame: 74923 (largest blob 74821 px, bbox (0, 0, 320, 240))
  those may be robot links, so the mask alone is not the proof — differencing is:
  frame with the white sphere at optical (0, 0, -0.40) vs the same frame with it parked at world (0.0, 0.0, -50.0):
    changed pixels 188 (0.2448%), max delta 27/255, bbox (233, 186, 319, 239)

- white-mask pixels in frame: 74923 (robot links can satisfy this mask; not decisive on its own)
- **differential test**: removing the behind-camera sphere changed **188** pixels (0.2448%), max delta 27/255
- verdict: FAIL — it is in the frame

## CHECK 6 — what is the white angular shape in the lower right?

| candidate | links hidden | pixels changed | % of frame | bbox (x0,y0,x1,y1) | centroid (u,v) | share in lower-right quadrant |
|---|---|---|---|---|---|---|
  right arm: hid 10 visuals; 320 px changed (0.42%), bbox (236, 181, 319, 239), centroid [297.1 212.8]
    quadrant shares: {'upper_left': 0.0, 'upper_right': 0.0, 'lower_left': 0.0, 'lower_right': 1.0}   articulation alive: True
| right arm | 10 | 320 | 0.42% | (236, 181, 319, 239) | (297.1, 212.8) | 100.0% |
  left gripper (own fingers): hid 3 visuals; 4660 px changed (6.07%), bbox (219, 174, 319, 239), centroid [266.1 211. ]
    quadrant shares: {'upper_left': 0.0, 'upper_right': 0.0, 'lower_left': 0.0, 'lower_right': 1.0}   articulation alive: True
| left gripper (own fingers) | 3 | 4660 | 6.07% | (219, 174, 319, 239) | (266.1, 211.0) | 100.0% |

Read this as: whichever candidate accounts for the pixels in the lower-right quadrant is the white shape. Before/after frames and the difference masks are in `outputs/sim_camera_verification/occluder_*.png`.
