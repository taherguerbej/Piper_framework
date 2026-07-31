# Perception Framework — ZED X Target Estimation for the Reach Policy

**Track:** hardware/perception (parallel to RL track). **Milestone:** P1 — meet the acceptance spec.
**Contract consumer:** frozen `dual_piper_reach_est_v3` checkpoint (deploys as-is if spec met).

---

## 1. The contract (from the 24-cell noise-envelope sweep)

The perception module must publish a target estimate in **robot base frame** satisfying:

| Requirement | Value | Source |
|---|---|---|
| Systematic error (bias) after calibration | **≤ 2 cm** | binding constraint — reach error tracks bias ~1:1 |
| Random noise | σ ≤ 3 cm / axis | tolerated to 5 cm with graceful degradation (~75% filtered) |
| Detection rate | ≥ 90% while target in FOV | 10% dropout measured free (staleness-aware policy) |
| Rate | ≥ policy rate /2 acceptable; target 15–30 Hz | 1-step delay was in training |
| Output on miss | hold last + validity/staleness flag | matches training semantics |

Expected deployed reach error inside spec: ≤ 3 cm (p95 ≤ 4 cm); at 1 cm/1 cm quality: ~1.1 cm.

## 2. Architecture (ROS2 Humble)

```
ZED X ──(zed-ros2-wrapper)──► /zed/rgb + /zed/depth + camera_info
                                      │
                              [target_detector node]
                              ArUco detect → pixel (u,v) + marker pose
                                      │
                              [estimator node]
                              (u,v)+depth → 3D pt in zed_optical frame
                              TF: zed_optical → left_link6 (fixed, calibrated)
                                  left_link6 → base (FK from /joint_states)
                                      │
                              publishes /target_estimate:
                                geometry_msgs/PointStamped (base frame)
                                + /target_estimate/valid (bool) + staleness
```

- **Detection v1 = ArUco (cv2.aruco, DICT_4X4).** Deliberately dumb — this track validates
  interface + calibration, not detection. Swappable behind the same topic later
  (color blob, YOLO, FoundationPose for grasp). ArUco also gives full 6-DoF marker pose
  → the 7D interface grasp will need is pre-built.
- **Two 3D routes, use both for cross-check:** (a) pixel + ZED depth back-projection,
  (b) ArUco PnP pose (scale from known marker size). Disagreement > 1 cm ⇒ depth bias
  or intrinsics issue.
- **Frame chain must mirror the sim exactly:** optical frame = URDF's analytic offset
  from left_link6 (pos (0.08374, 0.00111, 0.035), quat (0.92388,0,0,-0.38268) wxyz),
  ROS optical convention +Z forward. FK from Piper /joint_states via robot_state_publisher
  + tf2 lookup. Any mismatch here = bias the policy cannot fix.

## 3. Error budget & calibration plan (the ≤2 cm lives here)

| Source | Typical raw | Fix | Residual target |
|---|---|---|---|
| Camera-mount extrinsics (URDF nominal vs real) | 0.5–3 cm | hand-eye calibration | ≤ 1 cm |
| Piper joint zero offsets / FK error | 0.5–1.5 cm | zero calibration + verify FK vs ruler | ≤ 0.5 cm |
| ZED depth bias (distance/surface dependent) | 0.5–2 cm @ 0.5–1 m | per-distance offset table or PnP route | ≤ 0.5 cm |
| Intrinsics | small (factory cal) | use factory; verify reprojection | ≤ 0.2 cm |

**Hand-eye calibration (eye-in-hand):** fixed ArUco board in the workspace; move the camera
arm through 15–20 diverse poses; record (FK pose of link6, marker pose in camera). Solve
AX=XB with OpenCV `calibrateHandEye` (Tsai or Daniilidis). Output: corrected
link6→optical transform, replacing the nominal URDF values IN THE ESTIMATOR ONLY
(URDF/sim stays nominal — the policy doesn't care, only the TF chain does).

## 4. Bench measurement protocol (spec verification)

1. Place 5+ markers at surveyed positions in the reach workspace (measure by jogging the
   RIGHT arm's EE to touch each marker center and reading FK — the robot is the ruler,
   which also makes the measurement frame-consistent with deployment).
2. Point the camera arm at each; log ≥500 estimate samples per marker at 2–3 camera poses.
3. Per marker & axis: bias = mean(estimate) − surveyed; σ = std(estimate);
   detection rate = valid frames / frames-in-FOV.
4. PASS = all markers: |bias| ≤ 2 cm/axis, σ ≤ 3 cm, detection ≥ 90%.
5. Log everything to CSV — this table is the hardware twin of the sim envelope table,
   and (fitted) the input for an optional 200–300-iter policy fine-tune with a
   measured noise model.

## 5. Work plan

| Step | What | Done when |
|---|---|---|
| P1.1 | ZED X on ROS2: wrapper install, rgb/depth/camera_info streaming | rviz shows aligned RGBD |
| P1.2 | Detector node: ArUco → pixel + PnP pose, valid flag | marker tracked at ≥15 Hz |
| P1.3 | Estimator node: back-projection + TF chain → /target_estimate in base frame | estimate visualized in rviz at right place (eyeball ≤ ~5 cm) |
| P1.4 | Hand-eye calibration | residual reprojection < 1 cm; before/after bias comparison |
| P1.5 | Bench protocol → measurement CSV | spec table PASS |
| P1.6 | (optional) fitted-noise fine-tune of the policy | only if measured errors exceed the trained envelope |

Deliberately NOT in scope: object detection beyond ArUco, tracking filters (the policy IS
the filter — proven by the sweep), multi-target, grasp pose estimation (reuses P1.2's PnP
when grasp arrives).

## 6. Risks

- ZED X needs a GMSL2 capture card / compatible host — verify hardware chain first (P1.0).
- Depth on small/reflective markers can be noisy → PnP route is the fallback (route (b)).
- Piper /joint_states availability & sign conventions vs URDF — verify early in P1.3.
- If bias stubbornly > 2 cm after calibration: fine-tune path (P1.6) extends the envelope
  rather than fighting the last millimeters of calibration.
