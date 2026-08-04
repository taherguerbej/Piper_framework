"""Visual target tracking on the dual-Piper rig.

Each arm has a wrist-mounted ZED (left optical frame). An orange sphere is
spawned in each arm's reachable workspace; the controller drives the arm so
that its blob centroid lands on the image center at a desired depth. Cartesian
velocities are formed in the optical frame, lifted to world via the camera
rotation, mapped to joint velocities via the optical-link Jacobian, and then
passed through the existing 12-DOF OSCBF safety filter.

Run:
    PYTHONPATH=/mnt/data/oscbf-piper-fork \
        python -m oscbf.dual_arm.visual_track_task
"""
from __future__ import annotations

import argparse
import time
import numpy as np
import jax.numpy as jnp
import cv2
from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_env import make_dual_env, N_DOF, OFFSET_LEFT, OFFSET_RIGHT
from oscbf.dual_arm.dual_config import DualPiperFullConfig


# -- perception ---------------------------------------------------------------
HSV_LO = np.array([5,   120, 120], dtype=np.uint8)   # orange lower bound
HSV_HI = np.array([25,  255, 255], dtype=np.uint8)   # orange upper bound


def detect_orange(rgb: np.ndarray):
    """Return (cx, cy, found) for the largest orange blob, or (None, None, False)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LO, HSV_HI)
    if cv2.countNonZero(mask) < 10:
        return None, None, False
    M = cv2.moments(mask)
    if M["m00"] < 1.0:
        return None, None, False
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    return float(cx), float(cy), True


# -- target spawning ----------------------------------------------------------
def spawn_sphere(p_client, pos, radius=0.03, rgba=(1.0, 0.5, 0.0, 1.0)):
    vis = p_client.createVisualShape(p_client.GEOM_SPHERE,
                                     radius=radius, rgbaColor=list(rgba))
    return p_client.createMultiBody(baseMass=0.0,
                                    baseVisualShapeIndex=vis,
                                    basePosition=list(pos))


# -- jacobian helpers ---------------------------------------------------------
def movable_joints(p_client, body):
    """Joint indices PyBullet's calculateJacobian expects, in order."""
    out = []
    for j in range(p_client.getNumJoints(body)):
        info = p_client.getJointInfo(body, j)
        if info[2] != p_client.JOINT_FIXED:
            out.append(j)
    return out


def joint_values(p_client, body, joint_ids):
    return [s[0] for s in p_client.getJointStates(body, joint_ids)]


def full_jacobian_at_optical(p_client, body, link_idx,
                             movable_ids, arm_joint_ids):
    """Return the world-frame 6x6 Jacobian (linear stacked over angular) for
    the optical link, columns restricted to the 6 arm revolute joints."""
    q_all = joint_values(p_client, body, movable_ids)
    z_all = [0.0] * len(movable_ids)
    lin_J, ang_J = p_client.calculateJacobian(body, link_idx,
                                              [0.0, 0.0, 0.0],
                                              q_all, z_all, z_all)
    J = np.vstack([np.asarray(lin_J), np.asarray(ang_J)])  # (6, n_movable)
    cols = [movable_ids.index(j) for j in arm_joint_ids]
    return J[:, cols]


# -- main ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--dt", type=float, default=1.0 / 240.0)
    ap.add_argument("--qdot_max", type=float, default=0.5)
    ap.add_argument("--alpha_gain", type=float, default=15.0)
    ap.add_argument("--kp", type=float, default=0.3)
    ap.add_argument("--kp_depth", type=float, default=0.2)
    ap.add_argument("--desired_depth", type=float, default=0.25)
    # Targets spread to y = +/- 0.28 so the inter-arm OSCBF constraint isn't
    # binding from the start (bases sit at y = +/- 0.15, 0.30m apart). The
    # arms still have ~0.13 m of inboard work to do laterally.
    ap.add_argument("--left_target",  nargs=3, type=float,
                    default=[0.30, -0.28, 0.30])
    ap.add_argument("--right_target", nargs=3, type=float,
                    default=[0.30,  0.28, 0.30])
    ap.add_argument("--no_filter", action="store_true")
    ap.add_argument("--objective", choices=["task", "identity"],
                    default="identity")
    ap.add_argument("--no_window", action="store_true")
    ap.add_argument("--no_gui", action="store_true",
                    help="headless PyBullet (DIRECT mode)")
    ap.add_argument("--converge_eps", type=float, default=10.0,
                    help="pixel-error threshold (per arm) for convergence")
    ap.add_argument("--converge_hold", type=int, default=20,
                    help="consecutive steps both arms must hold below eps")
    ap.add_argument("--screenshot", type=str,
                    default="/tmp/visual_track_converged.png")
    args = ap.parse_args()

    print("[boot] loading two Pipers + dual OSCBF filter...")
    left = load_piper(with_collision=True)
    # Right arm's camera bracket is bolted 180° opposite the left's (physical
    # rig fact, confirmed 2026-07-21) — use the mirrored collision spheres.
    right = load_piper(with_collision=True, zed_mirrored=True)
    cfg = DualPiperFullConfig(left, right,
                              alpha_gain=args.alpha_gain,
                              qdot_max=args.qdot_max,
                              objective=args.objective)
    cbf = CBF.from_config(cfg)

    z_warm = np.concatenate([[0, 1.5, -1.5, 0, 0, 0],
                             [0, 1.5, -1.5, 0, 0, 0]]).astype(float)
    _ = np.asarray(cbf.safety_filter(z_warm, np.zeros(2 * N_DOF)))

    # Pose well inside all URDF limits (q2 in [0, pi], q3 in [-pi, 0]),
    # cameras roughly horizontal and pointing forward — gives the OSCBF a
    # feasible starting point so the joint-limit barriers don't fight the
    # visual servo from step 0.
    q_init = (0.0, 1.2, -1.2, 0.0, 0.5, 0.0)
    env = make_dual_env("sim", dt=args.dt, qdot_max=args.qdot_max,
                        gui=not args.no_gui,
                        q_init_left=q_init, q_init_right=q_init)
    p = env.p

    # Targets — shift into each arm's base frame is unneeded; positions are
    # already in WORLD frame and we picked them so that each arm can see one.
    left_target_id  = spawn_sphere(p, args.left_target)
    right_target_id = spawn_sphere(p, args.right_target)
    print(f"[scene] left  target @ {args.left_target}")
    print(f"[scene] right target @ {args.right_target}")

    # Jacobian wiring per arm
    mov_L = movable_joints(p, env.robot_left)
    mov_R = movable_joints(p, env.robot_right)
    opt_link_L = env.cam_left.link_index
    opt_link_R = env.cam_right.link_index
    arm_L = env.joints_left
    arm_R = env.joints_right

    W = env.cam_left.w
    H = env.cam_left.h
    cx_img, cy_img = W // 2, H // 2

    bL = np.asarray(OFFSET_LEFT)
    bR = np.asarray(OFFSET_RIGHT)

    consec_ok = 0
    converged_step = -1
    err_log_L, err_log_R = [], []

    print(f"[loop] {args.steps} steps  "
          f"{'NO FILTER' if args.no_filter else 'filtered'}  "
          f"dt={args.dt:.4f}  Kp={args.kp}  Kp_depth={args.kp_depth}  "
          f"desired_depth={args.desired_depth}")

    for k in range(args.steps):
        # ----- perception -----
        obs = env.get_camera_obs()
        rgb_L, depth_L = obs["left"]
        rgb_R, depth_R = obs["right"]

        cxL, cyL, foundL = detect_orange(rgb_L)
        cxR, cyR, foundR = detect_orange(rgb_R)

        # ----- per-arm camera twist in OPTICAL frame -----
        # The controller rotates the camera so the blob projects to the image
        # center (angular vel ωx, ωy) and translates along the optical axis
        # (vz) to maintain desired depth. Rotational visual servo: robust
        # where pure-translation IBVS oscillates because moving joints also
        # rotates the camera.
        #
        # REP-103 optical: +X right, +Y down, +Z forward.
        #   ex>0 (blob right) -> rotate about +Y so fwd swings toward +X -> wy>0
        #   ey>0 (blob below) -> rotate about -X so fwd swings toward +Y -> wx<0
        def cam_twist(cx, cy, found, depth):
            if not found:
                return np.zeros(6), float("nan"), float("nan")
            ex = cx - cx_img
            ey = cy - cy_img
            wy = +args.kp * (ex / W)
            wx = -args.kp * (ey / H)
            zc = max(0, min(H - 1, int(round(cy))))
            xc = max(0, min(W - 1, int(round(cx))))
            d = float(depth[zc, xc])
            # Ignore the 5m clear-sky reading when sampled outside the blob.
            vz = args.kp_depth * (d - args.desired_depth) if d < 2.0 else 0.0
            return np.array([0.0, 0.0, vz, wx, wy, 0.0]), ex, ey

        twistL_opt, exL, eyL = cam_twist(cxL, cyL, foundL, depth_L)
        twistR_opt, exR, eyR = cam_twist(cxR, cyR, foundR, depth_R)

        # ----- lift twist to world (block-diag rotation) -----
        _, R_L = env.cam_left.optical_pose()
        _, R_R = env.cam_right.optical_pose()
        twistL_world = np.concatenate([R_L @ twistL_opt[:3],
                                       R_L @ twistL_opt[3:]])
        twistR_world = np.concatenate([R_R @ twistR_opt[:3],
                                       R_R @ twistR_opt[3:]])

        # ----- map to joint velocity via 6x6 optical-link Jacobian -----
        J_L = full_jacobian_at_optical(p, env.robot_left,  opt_link_L,
                                       mov_L, arm_L)
        J_R = full_jacobian_at_optical(p, env.robot_right, opt_link_R,
                                       mov_R, arm_R)
        lam = 1e-3
        qdot_L = np.linalg.solve(J_L.T @ J_L + lam * np.eye(N_DOF),
                                 J_L.T @ twistL_world)
        qdot_R = np.linalg.solve(J_R.T @ J_R + lam * np.eye(N_DOF),
                                 J_R.T @ twistR_world)
        u_des = np.concatenate([qdot_L, qdot_R])
        u_des = np.clip(u_des, -args.qdot_max, args.qdot_max)

        # ----- safety filter -----
        z = env.get_joint_state()
        if args.no_filter:
            u_cmd = u_des
        else:
            u_cmd = np.asarray(cbf.safety_filter(z, u_des), float)

        env.apply_control(u_cmd)
        env.step()

        # ----- diagnostics -----
        qL = z[:N_DOF]; qR = z[N_DOF:]
        colL = np.asarray(left.link_collision_data(jnp.asarray(qL)))
        colR = np.asarray(right.link_collision_data(jnp.asarray(qR)))
        pL = colL[:, :3] + bL; pR = colR[:, :3] + bR
        d_inter = (np.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
                   - (colL[:, 3, None] + colR[None, :, 3]))
        min_inter = float(d_inter.min())

        magL = float(np.hypot(exL, eyL)) if foundL else float("nan")
        magR = float(np.hypot(exR, eyR)) if foundR else float("nan")
        err_log_L.append(magL); err_log_R.append(magR)

        # ----- convergence tracking -----
        ok = (foundL and foundR and magL < args.converge_eps
              and magR < args.converge_eps)
        consec_ok = consec_ok + 1 if ok else 0
        if converged_step < 0 and consec_ok >= args.converge_hold:
            converged_step = k
            print(f"\n*** CONVERGED at step {k} "
                  f"(both arms <{args.converge_eps:.0f}px for "
                  f"{args.converge_hold} steps) ***\n")
            if args.screenshot:
                # Stack the live overlays and save them.
                stack = make_overlay_stack(rgb_L, rgb_R,
                                           cxL, cyL, cxR, cyR,
                                           cx_img, cy_img)
                cv2.imwrite(args.screenshot, stack)
                print(f"[screenshot] {args.screenshot}")

        # ----- live display -----
        if not args.no_window:
            stack = make_overlay_stack(rgb_L, rgb_R,
                                       cxL, cyL, cxR, cyR,
                                       cx_img, cy_img,
                                       err_L=magL, err_R=magR,
                                       converged=(converged_step >= 0))
            cv2.imshow("Visual Track (L | R)", stack)
            cv2.waitKey(1)

        if k % 50 == 0 or k == args.steps - 1:
            zcL = int(round(cyL)) if foundL else cy_img
            xcL = int(round(cxL)) if foundL else cx_img
            zcR = int(round(cyR)) if foundR else cy_img
            xcR = int(round(cxR)) if foundR else cx_img
            zcL = max(0, min(H - 1, zcL)); xcL = max(0, min(W - 1, xcL))
            zcR = max(0, min(H - 1, zcR)); xcR = max(0, min(W - 1, xcR))
            dL = float(depth_L[zcL, xcL])
            dR = float(depth_R[zcR, xcR])
            tag = "" if converged_step < 0 else f"  (converged @ {converged_step})"
            print(f"  step {k:4d}  |errL|={magL:6.1f}px  depthL={dL:5.3f}m  "
                  f"|errR|={magR:6.1f}px  depthR={dR:5.3f}m  "
                  f"min_inter={min_inter:+.3f}m{tag}")

    env.hold()
    cv2.destroyAllWindows()

    arr_L = np.asarray(err_log_L, float)
    arr_R = np.asarray(err_log_R, float)
    print(f"\n[done] {args.steps} steps")
    print(f"  left  err  median/min : "
          f"{np.nanmedian(arr_L):.1f} / {np.nanmin(arr_L):.1f} px")
    print(f"  right err  median/min : "
          f"{np.nanmedian(arr_R):.1f} / {np.nanmin(arr_R):.1f} px")
    if converged_step >= 0:
        print(f"  CONVERGED at step {converged_step}")
    else:
        print("  did not converge within the budget")


def make_overlay_stack(rgb_L, rgb_R, cxL, cyL, cxR, cyR,
                       cx_img, cy_img, err_L=None, err_R=None,
                       converged=False):
    def draw(rgb, cx, cy, err):
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        h, w = img.shape[:2]
        cv2.drawMarker(img, (cx_img, cy_img), (0, 255, 0),
                       cv2.MARKER_CROSS, 20, 1)
        if cx is not None and cy is not None:
            cv2.circle(img, (int(cx), int(cy)), 8, (0, 0, 255), 2)
            cv2.line(img, (cx_img, cy_img), (int(cx), int(cy)),
                     (0, 0, 255), 1)
        label = "no blob" if err is None or np.isnan(err) else f"|e|={err:5.1f}px"
        cv2.putText(img, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if converged:
            cv2.putText(img, "CONVERGED", (5, h - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1, cv2.LINE_AA)
        return img

    left  = draw(rgb_L, cxL, cyL, err_L)
    right = draw(rgb_R, cxR, cyR, err_R)
    return np.hstack([left, right])


if __name__ == "__main__":
    main()
