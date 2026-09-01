"""H1.5 — interactive hand-eye calibration data collection (eye-in-hand, left arm).

Run on the Jetson with the system python3.10, against a running ZED wrapper
and a connected left Piper arm on can0:
    source /opt/ros/humble/setup.bash
    python3 scripts/hw/collect_handeye.py --marker-size 0.10

Controls:
    ENTER   capture a sample (rejected if: no marker detected, reprojection
            error > --reproj-max-px, or the arm moved between two joint
            reads --still-dt apart by more than --still-eps rad)
    q ENTER save handeye_samples.npz, solve AX=XB with tsai/daniilidis/park,
            print each method's T_link6_cam, their pairwise disagreement,
            and each method's deviation from the nominal prior.

            On the prior: geometry.T_link6_optical() (the training-time
            constant) and the dual_piper.urdf fixed-joint chain
            left_link6 -> ... -> left_zed_left_camera_frame_optical are the
            SAME transform as of 2026-08-14, agreeing to 0.0026 mm and
            0.00035 deg, so they are cross-checked against each other once and
            then reported as ONE prior. (This docstring used to promise "the
            known ~2.6 cm Z gap between these two priors" — that gap was the
            missing -1.5708 pitch on left_zed_mount_joint and no longer
            exists.) A pre-flip NEGATIVE control is reported alongside: the
            solve must land far from the old 90-deg-off frame, and the run
            fails loudly if it does not.

            The solved T_link6_cam belongs to the ESTIMATOR's runtime TF only.
            It must never be written back into geometry.py or the training
            constant — the policy has to keep seeing the frame it trained
            against. Nothing in this script writes anywhere except --out.

The solve is PERSISTED, not just printed: --out gets the raw samples plus
the chosen T_link6_cam, every method's transform, the pose-set quality, a
usable/not-usable verdict and the report text verbatim. See save_session()
for the key list. Before that existed, the headline number of an entire rig
session survived only in terminal scrollback.

    python3 scripts/hw/collect_handeye.py --solve-from handeye_samples.npz

re-solves a saved capture with no hardware, no ROS and no piper_sdk, and
writes the result back into the same file (--no-write to only print). Use it
to re-analyse a session afterwards, or to solve a capture whose live solve
crashed -- the samples are written to disk BEFORE the solve runs, so a
capture is never lost to a solve-side failure.

Robot state comes from piper_sdk directly (can0), never from ROS — this
script only ever reads joints (via piper_reader.read_joints_rad, itself
READ ONLY / guarded, see piper_reader.py's module docstring). Camera frames
come from camera_source.CameraSource (ROS topics from the existing ZED
wrapper).

--dry-run exercises the full accept/reject + solve pipeline against
synthetically rendered marker images (perception.synthetic), with no ROS,
no piper_sdk, no hardware at all — see run_dry_run() below.
"""

from __future__ import annotations

import argparse
import os
import select
import socket
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from isaac_so_arm101.perception import calibration, detector, fk, geometry, synthetic  # noqa: E402

# NOT imported at module scope: piper_reader imports piper_sdk at ITS module scope, and
# piper_sdk is installed only in the Jetson's system python3.10, not in the repo .venv.
# A top-level import here made `--dry-run` — which this module's docstring promises needs
# "no ROS, no piper_sdk, no hardware at all" — die on ModuleNotFoundError in the venv.
# Imported lazily inside the live-only paths instead.


def _piper_reader():
    import piper_reader

    return piper_reader


STILL_DT_S = 0.2
STILL_EPS_RAD = 1e-3

# --- joint-feedback integrity (see the module docstring) -------------------------
# An OPEN bug makes reset_arm() leave joint feedback all-zero or frozen at a constant.
# `is_arm_still` cannot see it: a frozen encoder satisfies "didn't move" perfectly, so the
# failure mode is indistinguishable from an ideal sample. These two guards are the
# difference between a failed session and a confidently wrong T_link6_cam.
ZERO_Q_EPS_RAD = 1e-6      # |q| below this on every joint => not a real reading
NEW_POSE_EPS_RAD = 5e-3    # an accepted pose must differ from every previous one by this
DEFAULT_REPROJ_MAX_PX = 1.0
DEFAULT_METHODS = ("tsai", "daniilidis", "park")

# --- the persisted result (see save_session / load_session) -----------------------
# Bump when the .npz key set changes in a way a reader has to know about.
SESSION_SCHEMA_VERSION = 1

# A solve is marked `usable` only if the methods agree at least this closely. This is a
# CONSISTENCY gate, not an accuracy one -- three methods can agree and all be wrong
# together. The rotation threshold is 2.5 deg deliberately: that is the bound the sim
# depth test already gives for free (static_depth_test.py --place-mount; see
# HANDOFF_depth_test_2026-08-17.md section 2), so a solve whose own methods disagree by
# more than that cannot improve on what is already known and must not be used as the
# authority that overrides sim.
MAX_METHOD_DISAGREEMENT_DEG = 2.5
MAX_METHOD_DISAGREEMENT_MM = 10.0

# Which method's transform is stored as the canonical `T_link6_cam`. Deliberately NOT a
# CLI flag: a gate you can widen from the command line on a disappointing rig day is not
# a gate, and neither is a method you get to pick after seeing the numbers. When the
# methods agree the choice barely matters (dry run: 0.14-0.28 deg / 1.3-2.4 mm apart,
# under the measurement's own noise floor); when they disagree, `usable` is False and the
# choice is moot. Park is the middle performer of the three on the synthetic set, and
# neither best nor worst on either axis -- that is the whole argument for it.
CHOSEN_METHOD = "park"

# left_link6 -> ... -> left_zed_left_camera_frame_optical, fixed joints only.
_ZED_CHAIN_JOINTS = (
    "left_zed_mount_joint",
    "left_zed_camera_center_joint",
    "left_zed_left_camera_joint",
    "left_zed_left_camera_joint_optical",
)


def urdf_chain_T_link6_optical(urdf_path: Path | str | None = None) -> np.ndarray:
    """Compose the URDF's fixed left_link6->...->optical chain (independent of geometry.T_link6_optical())."""
    path = urdf_path or fk._URDF_PATH
    tree = ET.parse(path)
    root = tree.getroot()
    joints_by_name = {j.get("name"): j for j in root.findall("joint")}

    T = np.eye(4)
    for name in _ZED_CHAIN_JOINTS:
        joint = joints_by_name.get(name)
        if joint is None:
            raise ValueError(f"URDF at {path} has no joint named {name!r}")
        origin = joint.find("origin")
        xyz = fk._parse_vec3(origin.get("xyz") if origin is not None else None)
        rpy = fk._parse_vec3(origin.get("rpy") if origin is not None else None)
        T_i = np.eye(4)
        T_i[:3, :3] = geometry.rpy_to_matrix(rpy)
        T_i[:3, 3] = xyz
        T = T @ T_i
    return T


def is_arm_still(piper, dt: float = STILL_DT_S, eps: float = STILL_EPS_RAD) -> tuple[bool, np.ndarray]:
    """Two joint reads `dt` apart; still iff every joint moved less than `eps` rad. Returns (still, latest_q).

    NOTE: this gate is satisfied MAXIMALLY by a frozen encoder, so it must never be the
    only thing standing between bad feedback and an accepted sample. See
    `check_joint_reading`, which is what actually catches that.
    """
    read_joints_rad = _piper_reader().read_joints_rad
    q0 = read_joints_rad(piper)
    time.sleep(dt)
    q1 = read_joints_rad(piper)
    still = bool(np.all(np.abs(q1 - q0) < eps))
    return still, q1


def check_joint_reading(
    q: np.ndarray,
    accepted_q: list[np.ndarray],
    zero_eps: float = ZERO_Q_EPS_RAD,
    new_pose_eps: float = NEW_POSE_EPS_RAD,
) -> str | None:
    """Reject joint readings the stillness gate cannot see through. None iff the reading is usable.

    Two failure modes, both from the open all-zero / frozen-feedback bug:

    1. all-zero `q`. A real Piper is never at exactly 0.000000 rad on all six joints,
       and the bug's severe form reports precisely that.
    2. `q` identical to an already-accepted pose. The operator jogged the arm and
       pressed ENTER, so they believe they added a new pose — but the encoders are
       reporting the stale constant. Every such sample re-adds the SAME `T_base_link6`
       while the marker view genuinely changed, which is exactly how AX=XB is fed
       inconsistent (A, B) pairs and converges to a confident wrong answer.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (6,):
        return f"joint vector has shape {q.shape}, expected (6,)"
    if not np.all(np.isfinite(q)):
        return "joint reading contains non-finite values"
    if np.all(np.abs(q) < zero_eps):
        return (
            "joint reading is all-zero — the encoders are not reporting real positions "
            "(known reset_arm feedback bug). Power-cycle / re-home and verify with "
            "piper_reader.py before continuing; do NOT collect against this"
        )
    for i, prev in enumerate(accepted_q):
        delta = float(np.max(np.abs(q - np.asarray(prev, dtype=float))))
        if delta < new_pose_eps:
            return (
                f"joint reading is identical to accepted sample {i + 1} "
                f"(max |dq| = {delta:.2e} rad < {new_pose_eps:.0e}) — either the arm did not "
                f"actually move, or the encoders are frozen at a stale constant. A new pose "
                f"must move at least one joint"
            )
    return None


def try_capture(
    rgb: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    marker_size_m: float,
    still: bool,
    T_base_link6: np.ndarray | None,
    reproj_max_px: float = DEFAULT_REPROJ_MAX_PX,
    q: np.ndarray | None = None,
    accepted_q: list[np.ndarray] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Hardware-independent accept/reject core, shared by the live loop and --dry-run.

    Returns (T_base_link6, T_cam_marker, reject_reason); reject_reason is
    None iff the sample was accepted.

    `q` / `accepted_q` drive the joint-feedback integrity guard. They are optional so
    existing callers keep working, but the live loop MUST pass them — without `q` the
    only joint-data check is `still`, which a frozen encoder passes.
    """
    if not still:
        return None, None, "arm moving (|delta q| >= eps between two reads 0.2s apart)"
    if q is not None:
        reason = check_joint_reading(q, accepted_q or [])
        if reason is not None:
            return None, None, reason
    det = detector.detect_marker(rgb, K, dist, marker_size_m)
    if det is None:
        return None, None, "no marker detected"
    if det.reprojection_error_px > reproj_max_px:
        return None, None, f"reprojection error {det.reprojection_error_px:.3f}px > {reproj_max_px:.2f}px"
    return T_base_link6, det.T_cam_marker, None


# The link6->optical transform as the URDF composed it BEFORE the 2026-08-14 mount fix,
# i.e. 90 deg off the gripper approach axis. Kept ONLY as a negative control: a correct
# solve must land far from this. If it lands nearer this than the nominal, the capture is
# wrong (mirrored frame, wrong arm, bad extrinsics) and must not be reported as a result.
PREFLIP_POS = (-0.079498, 0.005355, 0.061)
PREFLIP_QUAT_WXYZ = (0.653282, -0.653282, 0.270597, -0.270597)


def _pose_delta(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """(translation mm, rotation deg) between two 4x4 poses."""
    pos_mm = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]) * 1000.0)
    rot_deg = float(calibration._rotation_angle_deg(T_a[:3, :3].T @ T_b[:3, :3]))
    return pos_mm, rot_deg


def print_quality_report(T_base_link6_list: list[np.ndarray]) -> None:
    q = calibration.pose_set_quality(T_base_link6_list)
    status = "OK" if q["ok"] else "INSUFFICIENT"
    print(
        f"    [pose set quality: {status}] n={q['n_poses']} "
        f"max_pairwise_rot={q['max_pairwise_rotation_deg']:.1f}deg "
        f"axis_diversity={q['axis_diversity']:.3f} "
        f"translation_spread={q['translation_spread_m']:.3f}m"
    )
    for w in q["warnings"]:
        print(f"      warning: {w}")
    for a in q.get("advisories", ()):
        print(f"      advisory: {a}")


def validate_q_series(q_list) -> list[str]:
    """Re-run the joint-feedback guards over a whole recorded q sequence. [] iff all clean.

    The live loop already applies `check_joint_reading` sample by sample, so a session
    captured by this script cannot produce findings here. It exists for `--solve-from`,
    where the .npz may have been captured by an older build, hand-assembled, or truncated
    -- exactly the cases where a confidently wrong T_link6_cam would otherwise be solved
    from degraded encoder data with nothing left to notice it.
    """
    reasons: list[str] = []
    accepted: list[np.ndarray] = []
    for i, q in enumerate(q_list):
        reason = check_joint_reading(np.asarray(q, dtype=float), accepted)
        if reason is not None:
            reasons.append(f"recorded sample {i + 1}: {reason}")
        else:
            accepted.append(np.asarray(q, dtype=float))
    return reasons


def assess_result(result: dict, quality: dict, extra_failures=()) -> tuple[bool, str]:
    """(usable, note) -- did this solve pass its own consistency checks?

    `usable` is a CONSISTENCY verdict, never an accuracy one: all three methods can agree
    closely and be wrong together (a mirrored marker convention, say, moves every method
    the same way). It is stored beside the transform because a persisted 4x4 with no
    verdict next to it reads as authoritative -- which would make saving the result worse
    than leaving it in scrollback.
    """
    failures = list(extra_failures)

    if result.get("nearer_preflip"):
        failures.append(
            f"pre-flip negative control tripped for {', '.join(result['nearer_preflip'])}"
        )
    if not quality["ok"]:
        failures.append("pose set under-conditioned: " + "; ".join(quality["warnings"]))

    rot = float(result.get("pairwise_max_rotation_deg", 0.0))
    mm = float(result.get("pairwise_max_translation_mm", 0.0))
    if rot > MAX_METHOD_DISAGREEMENT_DEG:
        failures.append(
            f"methods disagree by {rot:.3f} deg > {MAX_METHOD_DISAGREEMENT_DEG:.2f} deg "
            f"(the bound the sim depth test already gives, so this adds nothing)"
        )
    if mm > MAX_METHOD_DISAGREEMENT_MM:
        failures.append(
            f"methods disagree by {mm:.3f} mm > {MAX_METHOD_DISAGREEMENT_MM:.2f} mm"
        )

    if failures:
        return False, " | ".join(failures)
    return True, (
        f"methods agree to {rot:.3f} deg / {mm:.3f} mm, pose set conditioning OK, "
        f"negative control clear — CONSISTENCY only, not an accuracy claim"
    )


def solve_and_report(T_base_link6_list, T_cam_marker_list, extra_failures=()) -> dict:
    """Solve AX=XB, print the full report, and return it -- report text included.

    The returned dict carries `report` (the printed text, verbatim), `quality`, `usable`
    and `usable_note` because `save_session` persists all of them. Keeping the report as
    a string rather than re-deriving it later means the .npz records what the operator
    actually saw on the day.
    """
    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    result = calibration.solve_hand_eye(T_base_link6_list, T_cam_marker_list, methods=DEFAULT_METHODS)

    # ONE nominal prior, not two. Until the 2026-08-14 mount fix, the analytic constant and
    # the URDF chain were genuinely different transforms and comparing against both was
    # informative. That fix restored the missing -1.5708 pitch on left_zed_mount_joint, so
    # the chain now REPRODUCES the constant (0.0026 mm / 0.00035 deg) and printing both
    # just prints one number twice — which is what it did, identically, for all three
    # methods. They are cross-checked once below and then reported as a single reference.
    T_nominal = geometry.T_link6_optical()
    T_chain = urdf_chain_T_link6_optical()
    d_mm, d_deg = _pose_delta(T_nominal, T_chain)
    if d_mm < 1.0 and d_deg < 0.1:
        prior_note = (f"analytic constant and URDF chain agree ({d_mm:.4f} mm, {d_deg:.5f} deg) "
                      f"— reported as ONE nominal prior")
    else:
        prior_note = (f"!! analytic constant and URDF chain DISAGREE by {d_mm:.4f} mm / "
                      f"{d_deg:.5f} deg — they are supposed to be the same transform since "
                      f"2026-08-14. Someone edited one and not the other; fix that before "
                      f"trusting anything below")
    priors = (("nominal (analytic == URDF chain)", T_nominal),)

    T_preflip = geometry.pose_to_matrix(PREFLIP_POS, PREFLIP_QUAT_WXYZ)

    quality = calibration.pose_set_quality(T_base_link6_list)

    emit(f"\n=== hand-eye solve ({len(T_base_link6_list)} pose pairs, methods={DEFAULT_METHODS}) ===")
    emit(f"    prior: {prior_note}")
    emit(f"    pose set: {'OK' if quality['ok'] else 'INSUFFICIENT'} "
         f"n={quality['n_poses']} max_pairwise_rot={quality['max_pairwise_rotation_deg']:.1f}deg "
         f"axis_diversity={quality['axis_diversity']:.3f} "
         f"translation_spread={quality['translation_spread_m']:.3f}m")
    for w in quality["warnings"]:
        emit(f"      warning: {w}")
    for a in quality.get("advisories", ()):
        emit(f"      advisory: {a}")

    nearer_preflip = []
    for name, T in result["per_method"].items():
        pos, quat = geometry.matrix_to_pose(T)
        emit(
            f"[{name}] T_link6_cam pos=({pos[0]:+.4f},{pos[1]:+.4f},{pos[2]:+.4f}) m "
            f"quat_wxyz=({quat[0]:+.4f},{quat[1]:+.4f},{quat[2]:+.4f},{quat[3]:+.4f})"
        )
        for prior_name, T_prior in priors:
            pos_err_mm, rot_err = _pose_delta(T, T_prior)
            emit(f"    vs {prior_name}: rot_err={rot_err:6.2f} deg  pos_err={pos_err_mm:7.2f} mm")

        # Negative control. Not a prior to match — a frame the answer must stay away from.
        pre_mm, pre_deg = _pose_delta(T, T_preflip)
        nom_mm, nom_deg = _pose_delta(T, T_nominal)
        verdict = "ok (far from it, as required)"
        if pre_deg < nom_deg:
            verdict = "!! NEARER THE PRE-FLIP FRAME THAN NOMINAL"
            nearer_preflip.append(name)
        emit(f"    vs pre-flip NEGATIVE CONTROL: rot_err={pre_deg:6.2f} deg  "
             f"pos_err={pre_mm:7.2f} mm  -> {verdict}")

    emit("--- pairwise cross-method disagreement ---")
    rot_max = 0.0
    mm_max = 0.0
    for pair, d in result["pairwise_disagreement"].items():
        emit(f"[{pair}] rotation={d['rotation_deg']:.3f} deg  translation={d['translation_mm']:.3f} mm")
        rot_max = max(rot_max, float(d["rotation_deg"]))
        mm_max = max(mm_max, float(d["translation_mm"]))

    if nearer_preflip:
        emit(
            f"\n!! NEGATIVE CONTROL TRIPPED for {', '.join(nearer_preflip)}: the solve landed "
            f"nearer the known-wrong pre-flip frame than the nominal one.\n"
            f"   Do NOT use this result. It indicates a capture-side fault — mirrored frame, "
            f"wrong arm, wrong marker convention, or bad camera intrinsics — not a discovery "
            f"about the mount."
        )

    # --- leave-one-out: a SEPARATE validation axis -------------------------------
    # Cross-method agreement asks whether the ALGORITHMS agree; three of them can agree
    # closely on the same wrong answer. This asks whether the answer GENERALIZES to a pose
    # it was not fitted on, and how much any single pose is driving it. Reported here,
    # persisted by save_session, and deliberately NOT fed to assess_result(): there is no
    # measured acceptance threshold for held-out residual on this rig yet, and inventing
    # one would freeze a guess into the pipeline.
    loo = None
    if len(T_base_link6_list) < 4:
        emit(f"--- leave-one-out validation --- skipped: needs >= 4 poses, have "
             f"{len(T_base_link6_list)}")
    else:
        try:
            # CHOSEN_METHOD explicitly, never the function's own default: the held-out
            # residual must describe the transform that actually gets deployed.
            loo = calibration.leave_one_out_handeye(
                T_base_link6_list, T_cam_marker_list, method=CHOSEN_METHOD
            )
        except Exception as exc:
            emit(f"--- leave-one-out validation --- FAILED to run: {type(exc).__name__}: {exc}")
            emit("    (the solve above is unaffected; this is validation evidence, not a gate)")
        else:
            emit(f"--- leave-one-out validation ({loo['method']}, {loo['n_samples']} folds) ---")
            emit(f"    held-out translation mm : mean {loo['mean_translation_mm']:.4f}  "
                 f"median {loo['median_translation_mm']:.4f}  max {loo['max_translation_mm']:.4f}")
            emit(f"    held-out rotation deg   : mean {loo['mean_rotation_deg']:.4f}  "
                 f"median {loo['median_rotation_deg']:.4f}  max {loo['max_rotation_deg']:.4f}")
            worst = loo["worst_pose_index"]
            if worst is not None:
                median = loo["median_translation_mm"]
                # Guard the ratio: on a near-perfect set the median is ~0 and the ratio is
                # meaningless rather than alarming.
                ratio = (f"{loo['translation_residuals_mm'][worst] / median:.1f}x the median"
                         if median > 1e-6 else "median is ~0, ratio not meaningful")
                emit(f"    worst pose #{worst}: "
                     f"{loo['translation_residuals_mm'][worst]:.4f} mm / "
                     f"{loo['rotation_residuals_deg'][worst]:.4f} deg ({ratio}); "
                     f"influence {loo['x_shift_mm'][worst]:.4f} mm / "
                     f"{loo['x_shift_deg'][worst]:.4f} deg")
            if loo["all_folds_succeeded"]:
                emit(f"    all {loo['n_samples']} folds solved")
            else:
                emit(f"    !! {loo['n_samples'] - loo['n_successful']} of {loo['n_samples']} "
                     f"folds failed to solve:")
                for failure in loo["failures"]:
                    emit(f"       pose {failure['index']}: {failure['reason']}")
            emit("    NOTE: evidence, not a gate — this does not feed the usable verdict below.")

    result["leave_one_out"] = loo
    result["nearer_preflip"] = nearer_preflip
    result["prior_note"] = prior_note
    result["quality"] = quality
    result["pairwise_max_rotation_deg"] = rot_max
    result["pairwise_max_translation_mm"] = mm_max

    usable, note = assess_result(result, quality, extra_failures)
    result["usable"] = usable
    result["usable_note"] = note
    result["chosen_method"] = CHOSEN_METHOD
    result["T_link6_cam"] = result["per_method"][CHOSEN_METHOD]

    emit("--- verdict ---")
    for reason in extra_failures:
        emit(f"    !! {reason}")
    if usable:
        emit(f"    USABLE: {note}")
        emit(f"    canonical T_link6_cam = the '{CHOSEN_METHOD}' solve (see CHOSEN_METHOD).")
    else:
        emit(f"    NOT USABLE: {note}")
        emit(f"    The '{CHOSEN_METHOD}' transform is still stored, flagged usable=False. "
             f"Do not deploy it; re-capture.")

    result["report"] = "\n".join(lines)
    return result


def _capture_provenance(marker_size_m: float, reproj_max_px: float, can: str) -> dict:
    """Facts about the capture session, fixed at capture time and never rewritten."""
    import cv2

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "capture_host": socket.gethostname(),
        "capture_python": sys.version.split()[0],
        "capture_cv2": cv2.__version__,
        "marker_size_m": float(marker_size_m),
        "reproj_max_px": float(reproj_max_px),
        "can": str(can),
    }


def _solve_provenance() -> dict:
    """Facts about the solve, rewritten on every re-solve.

    Kept separate from the capture facts because --solve-from must not stamp today's
    environment onto a capture made on another day, on another machine, under another
    cv2 -- and cv2 version is not incidental here: the same code and seeds recover
    3.9 mm on 4.8.1 and 8.9-11.2 mm on 4.11.0.
    """
    import cv2

    return {
        "solved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "solve_host": socket.gethostname(),
        "solve_python": sys.version.split()[0],
        "solve_cv2": cv2.__version__,
        "solve_numpy": np.__version__,
    }


def save_session(
    path,
    T_base_link6_list,
    T_cam_marker_list,
    q_list,
    result: dict | None = None,
    capture: dict | None = None,
) -> Path:
    """Write the capture (and, if solved, the result) to `path` as one .npz. Atomic.

    Keys, schema version 1:

      capture   T_base_link6 (N,4,4) | T_cam_marker (N,4,4) | q_rad (N,6)
                created_utc, capture_host, capture_python, capture_cv2,
                marker_size_m, reproj_max_px, can
      solve     T_link6_cam (4,4)         <- the canonical answer
                chosen_method             <- which method produced it
                methods (M,) | T_link6_cam_per_method (M,4,4)
                usable (bool) | usable_note
                pairwise_max_rotation_deg | pairwise_max_translation_mm
                nearer_preflip (K,) | prior_note
                pose_quality_ok | n_poses | max_pairwise_rotation_deg
                axis_diversity | translation_spread_m
                report                    <- the printed report, verbatim
                solved_utc, solve_host, solve_python, solve_cv2, solve_numpy
      loo       has_leave_one_out (bool) | loo_method | loo_n_samples
                loo_n_successful | loo_all_folds_succeeded | loo_n_failures
                loo_translation_residuals_mm (N,) | loo_rotation_residuals_deg (N,)
                loo_x_shift_mm (N,) | loo_x_shift_deg (N,)   <- per-pose, NaN if that
                                                                fold failed to solve
                loo_{mean,median,max}_translation_mm
                loo_{mean,median,max}_rotation_deg
                loo_worst_pose_index      <- -1 when no fold succeeded

    `has_solve` is always present, so a reader can tell a capture-only file from a solved
    one without guessing from a missing key.

    Written via a temp file + os.replace: a crash mid-write leaves the previous file
    intact rather than a truncated .npz. That matters because run_live() writes this path
    twice -- once with the samples alone before the solve, once with the solve merged in.
    """
    path = Path(path)
    payload = {
        "schema_version": np.array(SESSION_SCHEMA_VERSION),
        "T_base_link6": np.asarray(T_base_link6_list, dtype=float),
        "T_cam_marker": np.asarray(T_cam_marker_list, dtype=float),
        "q_rad": np.asarray(q_list, dtype=float),
        "has_solve": np.array(result is not None),
    }
    for key, value in (capture or {}).items():
        payload[key] = np.array(value)

    if result is not None:
        methods = list(result["per_method"].keys())
        payload.update(
            {
                "T_link6_cam": np.asarray(result["T_link6_cam"], dtype=float),
                "chosen_method": np.array(result["chosen_method"]),
                "methods": np.array(methods),
                "T_link6_cam_per_method": np.asarray(
                    [result["per_method"][m] for m in methods], dtype=float
                ),
                "usable": np.array(bool(result["usable"])),
                "usable_note": np.array(result["usable_note"]),
                "pairwise_max_rotation_deg": np.array(float(result["pairwise_max_rotation_deg"])),
                "pairwise_max_translation_mm": np.array(float(result["pairwise_max_translation_mm"])),
                "nearer_preflip": np.array(result["nearer_preflip"], dtype="<U32"),
                "prior_note": np.array(result["prior_note"]),
                "pose_quality_ok": np.array(bool(result["quality"]["ok"])),
                "n_poses": np.array(int(result["quality"]["n_poses"])),
                "max_pairwise_rotation_deg": np.array(float(result["quality"]["max_pairwise_rotation_deg"])),
                "axis_diversity": np.array(float(result["quality"]["axis_diversity"])),
                "translation_spread_m": np.array(float(result["quality"]["translation_spread_m"])),
                "report": np.array(result["report"]),
            }
        )
        # Leave-one-out, stored under a `loo_` prefix so it reads as its own axis rather
        # than mixing into the verdict keys. Per-pose entries are float arrays with NaN
        # where a fold failed to solve (None cannot live in a float array), so a reader
        # can distinguish "no result for this pose" from a numeric residual.
        loo = result.get("leave_one_out")
        payload["has_leave_one_out"] = np.array(loo is not None)
        if loo is not None:
            def _f(values):
                return np.array([np.nan if v is None else float(v) for v in values], dtype=float)

            payload.update(
                {
                    "loo_method": np.array(loo["method"]),
                    "loo_n_samples": np.array(int(loo["n_samples"])),
                    "loo_n_successful": np.array(int(loo["n_successful"])),
                    "loo_all_folds_succeeded": np.array(bool(loo["all_folds_succeeded"])),
                    "loo_n_failures": np.array(len(loo["failures"])),
                    "loo_translation_residuals_mm": _f(loo["translation_residuals_mm"]),
                    "loo_rotation_residuals_deg": _f(loo["rotation_residuals_deg"]),
                    "loo_x_shift_mm": _f(loo["x_shift_mm"]),
                    "loo_x_shift_deg": _f(loo["x_shift_deg"]),
                    # -1 encodes "no successful fold", since an index array cannot hold None.
                    "loo_worst_pose_index": np.array(
                        -1 if loo["worst_pose_index"] is None else int(loo["worst_pose_index"])
                    ),
                }
            )
            for stat in ("mean_translation_mm", "median_translation_mm", "max_translation_mm",
                         "mean_rotation_deg", "median_rotation_deg", "max_rotation_deg"):
                value = loo[stat]
                payload["loo_" + stat] = np.array(np.nan if value is None else float(value))
        for key, value in _solve_provenance().items():
            payload[key] = np.array(value)

    # np.savez appends ".npz" to a *filename* that lacks it, which would defeat the temp
    # file; handed a file object it writes exactly there.
    tmp = path.parent / (path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **payload)
    os.replace(tmp, path)
    return path


def load_session(path):
    """Load a capture .npz -> (T_base_link6_list, T_cam_marker_list, q_list, meta).

    Validates hard rather than letting a malformed file reach cv2.calibrateHandEye, which
    fails in ways that do not name the actual problem. `meta` carries every non-sample key
    so --solve-from can pass the original capture provenance through untouched.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such capture file: {path}")
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        missing = {"T_base_link6", "T_cam_marker", "q_rad"} - keys
        if missing:
            raise ValueError(f"{path}: missing required key(s) {sorted(missing)}; "
                             f"found {sorted(keys)}")
        T_base_link6 = np.asarray(data["T_base_link6"], dtype=float)
        T_cam_marker = np.asarray(data["T_cam_marker"], dtype=float)
        q_rad = np.asarray(data["q_rad"], dtype=float)
        meta = {k: data[k] for k in keys - {"T_base_link6", "T_cam_marker", "q_rad"}}

    n = len(T_base_link6)
    if T_base_link6.shape != (n, 4, 4) or T_cam_marker.shape != (n, 4, 4):
        raise ValueError(f"{path}: expected T_base_link6/T_cam_marker of shape (N,4,4), got "
                         f"{T_base_link6.shape} / {T_cam_marker.shape}")
    if q_rad.shape != (n, 6):
        raise ValueError(f"{path}: expected q_rad of shape ({n},6), got {q_rad.shape}")
    if n < 3:
        raise ValueError(f"{path}: hand-eye needs >=3 pose pairs, file has {n}")
    if not (np.all(np.isfinite(T_base_link6)) and np.all(np.isfinite(T_cam_marker))):
        raise ValueError(f"{path}: sample transforms contain non-finite values")

    return list(T_base_link6), list(T_cam_marker), list(q_rad), meta


def _carry_capture_meta(meta: dict) -> dict:
    """The capture-time provenance from a loaded file, to be written back unchanged."""
    carried = ("created_utc", "capture_host", "capture_python", "capture_cv2",
               "marker_size_m", "reproj_max_px", "can")
    out = {}
    for key in carried:
        if key in meta:
            value = meta[key]
            out[key] = value.item() if getattr(value, "shape", None) == () else value
    return out


def run_dry_run(marker_size_m: float, reproj_max_px: float) -> None:
    """Synthetic end-to-end proof of the accept/reject + solve pipeline. No hardware, no ROS."""
    import cv2

    # The recovery ceiling below is cv2-version-sensitive and this banner is how you tell
    # a real regression from an environment difference. Measured 2026-08-17, identical code
    # and seeds: cv2 4.8.1 (system python3.10, the Jetson's env) recovers to 3.8-3.9 mm;
    # cv2 4.11.0 (repo .venv) recovers to 8.9-11.2 mm on the same synthetic data. ArUco's
    # corner detection/refinement changed materially after 4.8. The live capture runs on the
    # Jetson under system python3.10, so 4.8.1 is the environment that counts.
    print(f"[dry-run] env: python {sys.version.split()[0]}, cv2 {cv2.__version__}, "
          f"numpy {np.__version__}")
    if not cv2.__version__.startswith("4.8"):
        print(f"[dry-run] NOTE: recovery gates below were tuned against cv2 4.8.1. On "
              f"{cv2.__version__} expect ~9-11 mm rather than ~3.9 mm — that is the "
              f"detector, not a pipeline regression.")

    rng = np.random.default_rng(0)
    # Separate stream for the synthetic joint vectors. Drawing them from `rng` would
    # advance the pose-sampling sequence and silently change which pose set the dry run
    # solves against — it degraded recovery from 3.9 mm to 12.4 mm when first written.
    rng_q = np.random.default_rng(1)
    K = np.array([[700.0, 0.0, 480.0], [0.0, 700.0, 270.0], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    image_size = (540, 960)  # matches the real ZED wrapper's working resolution

    T_link6_cam_gt = geometry.T_link6_optical()  # synthetic ground truth
    T_base_marker = geometry.pose_to_matrix((0.35, -0.05, 0.32), (1.0, 0.0, 0.0, 0.0))

    T_base_link6_list: list[np.ndarray] = []
    T_cam_marker_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    n_target = 12
    attempts = 0
    last_rgb = None
    print(f"[dry-run] generating up to {n_target} synthetic samples ...")
    while len(T_base_link6_list) < n_target and attempts < n_target * 20:
        attempts += 1
        # Sample the camera->marker view directly (guaranteed in-frame,
        # well-conditioned — same helper perception/tests/test_estimator_e2e.py
        # uses) and back out the consistent T_base_link6, rather than sampling
        # a joint config q and hoping fk.left_base_to_link6(q) happens to point
        # the wrist camera at the fixed marker pose: this repo has no inverse
        # kinematics, and empirically that approach hits the marker on well
        # under 5% of random q draws.
        T_cam_marker_true = synthetic.sample_camera_marker_pose(rng, marker_size_m, K, image_size)
        T_base_link6 = (
            T_base_marker
            @ geometry.invert_transform(T_cam_marker_true)
            @ geometry.invert_transform(T_link6_cam_gt)
        )
        rgb, _depth = synthetic.render_marker_view(T_cam_marker_true, K, marker_size_m, image_size=image_size)
        last_rgb = rgb
        # A distinct synthetic q per attempt, so the joint-integrity guard runs on the
        # happy path too. These do NOT correspond to T_base_link6 — this repo has no IK,
        # see the comment above — but the guard only inspects q for zero/frozen
        # signatures, never for q<->T consistency, so exercising it this way is valid.
        q_syn = rng_q.uniform(-1.5, 1.5, size=6)
        T_b, T_c, reason = try_capture(
            rgb, K, dist, marker_size_m, True, T_base_link6, reproj_max_px,
            q=q_syn, accepted_q=q_list,
        )
        if reason:
            print(f"[dry-run] attempt {attempts} rejected: {reason}")
            continue
        T_base_link6_list.append(T_b)
        T_cam_marker_list.append(T_c)
        q_list.append(q_syn)
        print(f"[dry-run] accepted sample {len(T_base_link6_list)}/{n_target}")
        print_quality_report(T_base_link6_list)

    if len(T_base_link6_list) < 3:
        raise RuntimeError(f"dry-run: only accumulated {len(T_base_link6_list)} accepted samples, need >=3")

    # Exercise both rejection paths explicitly, against a real rendered frame.
    _, _, reason = try_capture(last_rgb, K, dist, marker_size_m, False, None, reproj_max_px)
    assert reason is not None and "moving" in reason, f"expected arm-moving rejection, got {reason!r}"
    print(f"[dry-run] arm-moving rejection path OK: {reason!r}")

    blank = np.full((image_size[0], image_size[1], 3), 200, dtype=np.uint8)
    _, _, reason = try_capture(blank, K, dist, marker_size_m, True, np.eye(4), reproj_max_px)
    assert reason == "no marker detected", f"expected no-marker rejection, got {reason!r}"
    print(f"[dry-run] no-marker rejection path OK: {reason!r}")

    # Joint-feedback integrity guards. These are the ones the stillness gate cannot see:
    # both inputs below are "perfectly still" by construction.
    _, _, reason = try_capture(
        last_rgb, K, dist, marker_size_m, True, np.eye(4), reproj_max_px,
        q=np.zeros(6), accepted_q=[],
    )
    assert reason is not None and "all-zero" in reason, f"expected all-zero rejection, got {reason!r}"
    print(f"[dry-run] all-zero-q rejection path OK: {reason!r}")

    _, _, reason = try_capture(
        last_rgb, K, dist, marker_size_m, True, np.eye(4), reproj_max_px,
        q=q_list[0].copy(), accepted_q=q_list,
    )
    assert reason is not None and "identical to accepted sample" in reason, \
        f"expected frozen-encoder rejection, got {reason!r}"
    print(f"[dry-run] frozen-encoder (duplicate q) rejection path OK: {reason!r}")

    result = solve_and_report(
        T_base_link6_list, T_cam_marker_list, extra_failures=validate_q_series(q_list)
    )
    assert not result["nearer_preflip"], \
        f"negative control tripped in the dry run for {result['nearer_preflip']}"
    print(f"[dry-run] pre-flip negative control OK: no method landed nearer the known-wrong frame")
    print("\n[dry-run] recovered T_link6_cam vs synthetic ground truth:")
    for name, T in result["per_method"].items():
        pos_err_mm = float(np.linalg.norm(T[:3, 3] - T_link6_cam_gt[:3, 3]) * 1000.0)
        rot_err_deg = calibration._rotation_angle_deg(T[:3, :3].T @ T_link6_cam_gt[:3, :3])
        print(f"    [{name}] pos_err={pos_err_mm:.3f} mm  rot_err={rot_err_deg:.3f} deg")
        # Ceiling, not a tight bound: real corner-detection noise through actual
        # rendering (not the noiseless pure-matrix composition test_calibration.py
        # uses) has a documented few-mm noise floor at this K/resolution -- see
        # perception/tests/test_estimator_e2e.py's module docstring for the same
        # rationale applied to the PnP/depth routes.
        ceiling_mm = 8.0 if cv2.__version__.startswith("4.8") else 15.0
        assert pos_err_mm < ceiling_mm and rot_err_deg < 1.5, (
            f"{name} failed to recover synthetic ground truth: {pos_err_mm:.3f} mm / "
            f"{rot_err_deg:.3f} deg vs ceiling {ceiling_mm:.1f} mm / 1.5 deg on cv2 "
            f"{cv2.__version__}. If this is cv2 4.8.1 it is a real regression; on a newer "
            f"cv2 check the env banner above first."
        )

    loo = result.get("leave_one_out")
    assert loo is not None, "dry-run: leave-one-out did not run"
    assert loo["method"] == CHOSEN_METHOD, (
        f"dry-run: leave-one-out ran on {loo['method']!r}, but the deployed transform is "
        f"{CHOSEN_METHOD!r} — the held-out residual must describe the answer that ships"
    )
    assert loo["all_folds_succeeded"], f"dry-run: {loo['failures']}"
    assert np.isfinite(loo["max_translation_mm"]) and np.isfinite(loo["max_rotation_deg"])
    # Generous ceiling, not an acceptance threshold: this only catches the metric blowing
    # up or silently returning zeros on rendered-marker data.
    assert 0.0 < loo["max_translation_mm"] < 50.0, loo["translation_residuals_mm"]
    print(f"[dry-run] leave-one-out OK: {loo['n_successful']}/{loo['n_samples']} folds, "
          f"median {loo['median_translation_mm']:.3f} mm / "
          f"{loo['median_rotation_deg']:.3f} deg, worst pose #{loo['worst_pose_index']}")

    assert result["usable"], f"dry-run solve marked NOT USABLE: {result['usable_note']}"
    print(f"[dry-run] verdict OK: usable=True — {result['usable_note']}")

    _dry_run_persistence(T_base_link6_list, T_cam_marker_list, q_list, result, marker_size_m, reproj_max_px)

    print("\n[dry-run] PASSED: accept/reject + quality-report + solve + persistence/re-solve "
          "round trip verified end-to-end, no hardware.")


def _dry_run_persistence(T_base_link6_list, T_cam_marker_list, q_list, result,
                         marker_size_m: float, reproj_max_px: float) -> None:
    """Prove the .npz actually carries the answer, and that --solve-from reproduces it.

    The point of persisting a solve is that the number outlives the terminal, so the thing
    worth testing is not "savez ran" but "what comes back out solves to the same
    transform". Everything here runs in a temp dir; the repo is never written to.
    """
    print("\n[dry-run] persistence + re-solve round trip:")
    capture = _capture_provenance(marker_size_m, reproj_max_px, "dry-run")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "dryrun_handeye.npz"

        # 1. capture-only write, i.e. what exists on disk if the solve later crashes.
        save_session(path, T_base_link6_list, T_cam_marker_list, q_list, capture=capture)
        with np.load(path) as data:
            assert not bool(data["has_solve"]), "capture-only file claims has_solve"
            assert "T_link6_cam" not in data.files, "capture-only file carries a solve"
        print("[dry-run]   capture-only write OK (has_solve=False, no T_link6_cam)")

        # 2. merge the solve in, as run_live does on its second write.
        save_session(path, T_base_link6_list, T_cam_marker_list, q_list,
                     result=result, capture=capture)
        assert not list(path.parent.glob("*.tmp")), "atomic write left a .tmp behind"

        loaded_A, loaded_B, loaded_q, meta = load_session(path)
        assert np.array_equal(np.asarray(loaded_A), np.asarray(T_base_link6_list)), \
            "T_base_link6 did not survive the round trip"
        assert np.array_equal(np.asarray(loaded_B), np.asarray(T_cam_marker_list)), \
            "T_cam_marker did not survive the round trip"
        assert np.array_equal(np.asarray(loaded_q), np.asarray(q_list)), \
            "q_rad did not survive the round trip"
        print(f"[dry-run]   {len(loaded_A)} samples round-tripped bit-exact")

        # 3. the headline number, and the verdict that qualifies it, are both in the file.
        assert bool(meta["has_solve"])
        stored_T = np.asarray(meta["T_link6_cam"], dtype=float)
        assert np.array_equal(stored_T, result["per_method"][CHOSEN_METHOD]), \
            "stored T_link6_cam is not the chosen method's transform"
        assert str(meta["chosen_method"]) == CHOSEN_METHOD
        assert bool(meta["usable"]) is True
        assert "hand-eye solve" in str(meta["report"]), "report text did not persist"
        assert str(meta["created_utc"]) == capture["created_utc"], "capture provenance lost"
        print(f"[dry-run]   stored T_link6_cam == {CHOSEN_METHOD} solve, usable=True, "
              f"report {len(str(meta['report']))} chars, provenance intact")

        # 4. the actual claim: re-solving the persisted samples reproduces the live answer.
        #    If this ever fails, --solve-from is not a recovery path, it is a second opinion.
        reloaded = calibration.solve_hand_eye(loaded_A, loaded_B, methods=DEFAULT_METHODS)
        for name, T in result["per_method"].items():
            assert np.allclose(reloaded["per_method"][name], T, atol=1e-12), \
                f"re-solve from the .npz disagrees with the live solve for {name}"
        print("[dry-run]   re-solve from the .npz reproduces every method to <1e-12")

        # 5. validation is real: a truncated file must be refused, not solved.
        bad = Path(tmpdir) / "bad.npz"
        with open(bad, "wb") as handle:
            np.savez(handle,
                     T_base_link6=np.asarray(T_base_link6_list),
                     T_cam_marker=np.asarray(T_cam_marker_list)[:-1],
                     q_rad=np.asarray(q_list))
        try:
            load_session(bad)
        except ValueError as exc:
            print(f"[dry-run]   malformed-file rejection OK: {exc}")
        else:
            raise AssertionError("load_session accepted a mismatched-length capture file")


def run_live(args: argparse.Namespace) -> None:
    import rclpy
    from piper_sdk import C_PiperInterface_V2

    from camera_source import CameraSource

    piper = C_PiperInterface_V2(can_name=args.can)
    piper.ConnectPort()  # read-only queries only, see piper_reader.py's module docstring
    # Through the lazy helper, like every other piper_reader call in this file: the guard
    # lives in piper_reader, not here. Naming it bare raised NameError on the first live
    # run and nothing offline could see it -- no test and no --dry-run reaches this line.
    _piper_reader()._make_read_only(piper)

    rclpy.init()
    cam = CameraSource()
    print(f"[collect_handeye] connected: can={args.can} (READ ONLY), camera_source subscribed.")
    print("Press ENTER to capture a sample, or 'q' + ENTER to solve & quit.")

    T_base_link6_list: list[np.ndarray] = []
    T_cam_marker_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []

    try:
        while True:
            rclpy.spin_once(cam, timeout_sec=0.05)
            ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            if not ready:
                continue
            line = sys.stdin.readline()
            if line.strip().lower() == "q":
                break

            frame = cam.latest()
            if frame is None:
                print("  no camera frame yet (waiting for camera_info + rgb) — not captured")
                continue
            rgb, _depth, K = frame

            still, q = is_arm_still(piper)
            T_base_link6 = fk.left_base_to_link6(q) if still else None
            T_b, T_c, reason = try_capture(
                rgb, K, cam.dist, args.marker_size, still, T_base_link6, args.reproj_max_px,
                q=q, accepted_q=q_list,
            )
            if reason:
                print(f"  REJECTED: {reason}")
                continue

            T_base_link6_list.append(T_b)
            T_cam_marker_list.append(T_c)
            q_list.append(np.asarray(q, dtype=float).copy())
            print(f"  accepted sample {len(T_base_link6_list)}  "
                  f"q(rad)=[{', '.join(f'{v:+.4f}' for v in q)}]")
            print_quality_report(T_base_link6_list)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        # rclpy installs its own SIGINT handler that shuts the context down
        # directly, so Ctrl-C surfaces here as ExternalShutdownException out
        # of spin_once(), not as a Python KeyboardInterrupt (see camera_source.py).
        pass
    finally:
        if rclpy.ok():
            cam.destroy_node()
            rclpy.shutdown()

    if not T_base_link6_list:
        print("\nno samples accepted — nothing saved, nothing to solve")
        return

    # Raw q is persisted deliberately: if a session later turns out to have run against
    # degraded encoder feedback, this is the only record that can prove or disprove it
    # after the fact. T_base_link6 alone cannot — FK is not invertible by inspection.
    #
    # Written BEFORE the solve, on purpose. The arm is put away and the marker is off the
    # bench by the time anything here runs; a solve-side crash must cost a re-run of
    # `--solve-from`, never the capture itself.
    capture = _capture_provenance(args.marker_size, args.reproj_max_px, args.can)
    save_session(args.out, T_base_link6_list, T_cam_marker_list, q_list, capture=capture)
    print(f"\nsaved {len(T_base_link6_list)} samples to {args.out}")

    if len(T_base_link6_list) < 3:
        print(f"need >=3 accepted samples to solve hand-eye, have {len(T_base_link6_list)} — skipping solve")
        print(f"  {args.out} holds the samples for the record, but --solve-from will refuse "
              f"it until there are >=3; re-capture rather than trying to solve this one")
        return

    result = solve_and_report(
        T_base_link6_list, T_cam_marker_list, extra_failures=validate_q_series(q_list)
    )
    save_session(args.out, T_base_link6_list, T_cam_marker_list, q_list,
                 result=result, capture=capture)
    print(f"\nsaved the solve into {args.out} "
          f"(T_link6_cam, per-method, verdict, report — see save_session for the key list)")
    print(f"  re-read it with:  python3 -c \"import numpy as np; "
          f"d=np.load('{args.out}'); print(d['report']); print(d['T_link6_cam'])\"")


def run_solve_from(args: argparse.Namespace) -> None:
    """Re-solve a saved capture. No ROS, no piper_sdk, no hardware — pure numpy/cv2.

    Exists so a rig session's result is reproducible after the fact: the same samples, the
    same solver, the same report. It is also the recovery path when a live solve crashes,
    since run_live() writes the samples before it solves.
    """
    T_base_link6_list, T_cam_marker_list, q_list, meta = load_session(args.solve_from)
    capture = _carry_capture_meta(meta)

    print(f"[solve-from] {args.solve_from}: {len(T_base_link6_list)} samples"
          + (f", captured {capture['created_utc']}" if "created_utc" in capture else ""))
    if capture:
        print("[solve-from] capture provenance: "
              + ", ".join(f"{k}={v}" for k, v in sorted(capture.items())))
    else:
        print("[solve-from] NOTE: no capture provenance in this file (written by an older "
              "build?) — marker size, cv2 version and CAN port are unknown for these samples")

    # The live loop gates every sample through check_joint_reading as it is captured, but a
    # file handed to --solve-from may predate those guards or have been assembled by hand.
    extra = validate_q_series(q_list)
    result = solve_and_report(T_base_link6_list, T_cam_marker_list, extra_failures=extra)

    if args.no_write:
        print("\n[solve-from] --no-write: nothing written")
        return
    out = args.out or args.solve_from
    save_session(out, T_base_link6_list, T_cam_marker_list, q_list,
                 result=result, capture=capture)
    print(f"\n[solve-from] wrote the solve into {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Not `required=True`: --dry-run fabricates its own marker and needs no physical one,
    # and demanding a real-world measurement to run a synthetic self-test is a trap.
    ap.add_argument("--marker-size", type=float, default=None,
                    help="printed marker side length in meters (required unless --dry-run)")
    ap.add_argument("--can", default="can0")
    # Default resolved after parsing: a live capture gets handeye_samples.npz, but
    # --solve-from must default to updating the file it was given, not to clobbering an
    # unrelated handeye_samples.npz sitting in the cwd.
    ap.add_argument("--out", default=None,
                    help="output .npz (default: handeye_samples.npz live; the --solve-from file itself when re-solving)")
    ap.add_argument("--reproj-max-px", type=float, default=DEFAULT_REPROJ_MAX_PX)
    ap.add_argument("--dry-run", action="store_true", help="synthetic end-to-end test, no hardware/ROS")
    ap.add_argument("--solve-from", default=None, metavar="NPZ",
                    help="re-solve a saved capture .npz and write the result back into it (no hardware/ROS)")
    ap.add_argument("--no-write", action="store_true",
                    help="with --solve-from: print the report, write nothing")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run(args.marker_size or 0.10, args.reproj_max_px)
        return
    if args.solve_from:
        # A bad path or a malformed capture is an operator error, not a bug — say so in one
        # line rather than handing back a traceback on a rig day.
        try:
            run_solve_from(args)
        except (FileNotFoundError, ValueError) as exc:
            sys.exit(f"collect_handeye: {exc}")
        return
    if args.no_write:
        ap.error("--no-write only applies to --solve-from")
    if args.marker_size is None:
        ap.error("--marker-size is required for a live capture (omit it only with --dry-run)")
    args.out = args.out or "handeye_samples.npz"
    run_live(args)


if __name__ == "__main__":
    main()
