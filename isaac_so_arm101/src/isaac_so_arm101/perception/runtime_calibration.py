"""Measured calibration that overrides nominal values — AT RUNTIME ONLY.

TWO TRANSFORMS, DIFFERENT MASTERS
---------------------------------
This module exists to keep one rule enforceable instead of merely written down.

The `left_link6 -> camera optical` transform is used in two places with OPPOSITE
requirements:

1. **The estimator's own chain** (`estimator.py`), which turns a camera detection into a
   point in the robot's base frame. This one wants the transform that describes the ZED
   as it is *physically bolted on* — i.e. whatever hand-eye measured.
2. **The policy's observation** (`left_camera_frame_pose`, and its deploy-side twin
   `dual_policy_deploy.py::DualPolicyObsBuilder._left_camera_pose_world`). This one must
   keep reporting the frame the policy TRAINED against — `ZED_OPTICAL_OFFSET_POS/QUAT`,
   mirrored in `geometry.LEFT_LINK6_TO_OPTICAL_*`. Feed it a measured transform and the
   observation silently stops matching training; v3 stops being reproducible.

Both call sites currently reach `geometry.T_link6_optical()`. The obvious way to "wire up
hand-eye" — make that function read a calibration file — would therefore corrupt the
policy's observation while looking like it respected the rule. That is the specific
mistake this module is shaped to prevent:

    **The override is PARAMETER-PASSED, never global.**

Nothing here mutates `geometry`, writes to any file, or changes what
`geometry.T_link6_optical()` returns. A `RuntimeCalibration` reaches exactly the consumer
it is handed to. `tests/test_runtime_calibration.py` asserts the nominal path is
byte-identical while a calibration is live, and would fail if someone reintroduced global
state here.

WHY FOCAL *SCALE* AND NOT A FULL K
----------------------------------
The recorded intrinsics defect (see CAMERA_STATUS_REVIEW_2026-08-18.md section 3.1) is a
focal-length SCALE error: the published `camera_info` reported `fx = 183.23` where the
physics implied ~193.8, a ratio of 1.058, with the principal point consistent. The ZED SDK
rescales the published K with the publish resolution, so a hardcoded replacement K would
be silently wrong the moment anyone changes `pub_downscale_factor` — while the ratio is
invariant to it. A scale factor is therefore the correct representation of this defect,
and `focal_scale` deliberately cannot express anything else.

`focal_scale` is applied to `fx`/`fy` only. A focal error does not move the principal
point, so `cx`/`cy` are left alone.

STATUS: the extrinsic path is untested against hardware (hand-eye has never been run) and
`focal_scale` is untested against the real camera (the 2026-07-09 measurement was never
re-confirmed). Both default to no-ops, so importing this module changes nothing until
someone deliberately passes a calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry

__all__ = [
    "RuntimeCalibration",
    "load_handeye_npz",
    "focal_scale_from_measurement",
]


@dataclass(frozen=True)
class RuntimeCalibration:
    """Measured values that override nominal ones for ONE consumer, passed explicitly.

    `T_link6_cam is None` and `focal_scale == 1.0` mean "use nominal", which is what every
    default-constructed consumer gets. `source` / `note` exist so a deployed run can log
    which calibration it was using — a measured transform with no provenance beside it is
    the thing that gets copied into the wrong place six weeks later.
    """

    T_link6_cam: np.ndarray | None = None
    focal_scale: float = 1.0
    source: str = "nominal"
    note: str = ""
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.T_link6_cam is not None:
            T = np.asarray(self.T_link6_cam, dtype=np.float64)
            if T.shape != (4, 4):
                raise ValueError(f"T_link6_cam must be 4x4, got {T.shape}")
            if not np.all(np.isfinite(T)):
                raise ValueError("T_link6_cam contains non-finite values")
            # Copy so a caller mutating its array afterwards cannot change a calibration
            # that has already been handed to an estimator.
            object.__setattr__(self, "T_link6_cam", T.copy())
        if not np.isfinite(self.focal_scale) or self.focal_scale <= 0.0:
            raise ValueError(f"focal_scale must be finite and > 0, got {self.focal_scale}")

    @classmethod
    def nominal(cls) -> "RuntimeCalibration":
        """The no-op calibration: nominal transform, camera_info's K as published."""
        return cls()

    @property
    def is_nominal(self) -> bool:
        return self.T_link6_cam is None and self.focal_scale == 1.0

    def resolve_T_link6_cam(self) -> np.ndarray:
        """The transform a consumer should actually use — measured if present, else nominal.

        The nominal fallback goes through `geometry.T_link6_optical()` rather than caching a
        copy, so the two stay in step if the constant is ever legitimately changed.
        """
        if self.T_link6_cam is None:
            return geometry.T_link6_optical()
        return self.T_link6_cam.copy()

    def resolve_K(self, K: np.ndarray) -> np.ndarray:
        """`K` with the focal correction applied. Returns a copy; `K` is never modified."""
        K_out = np.asarray(K, dtype=np.float64).copy()
        if K_out.shape != (3, 3):
            raise ValueError(f"K must be 3x3, got {K_out.shape}")
        K_out[0, 0] *= self.focal_scale
        K_out[1, 1] *= self.focal_scale
        return K_out

    def describe(self) -> str:
        """One line for a deploy log. Says 'nominal' plainly rather than implying a measurement."""
        if self.is_nominal:
            return "calibration: NOMINAL (training constant, camera_info K as published)"
        parts = []
        if self.T_link6_cam is not None:
            pos, quat = geometry.matrix_to_pose(self.T_link6_cam)
            nominal = geometry.T_link6_optical()
            d_mm = float(np.linalg.norm(self.T_link6_cam[:3, 3] - nominal[:3, 3]) * 1000.0)
            R_rel = self.T_link6_cam[:3, :3].T @ nominal[:3, :3]
            d_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))))
            parts.append(
                f"T_link6_cam MEASURED pos=({pos[0]:+.5f},{pos[1]:+.5f},{pos[2]:+.5f}) "
                f"quat=({quat[0]:+.5f},{quat[1]:+.5f},{quat[2]:+.5f},{quat[3]:+.5f}) "
                f"[{d_mm:.2f} mm / {d_deg:.3f} deg from nominal]"
            )
        else:
            parts.append("T_link6_cam nominal")
        if self.focal_scale != 1.0:
            parts.append(f"focal_scale {self.focal_scale:.6f} (fx/fy only)")
        else:
            parts.append("focal_scale 1.0")
        return f"calibration: {'; '.join(parts)} | source={self.source}"


def focal_scale_from_measurement(implied_fx: float, published_fx: float,
                                 max_plausible: float = 1.5) -> float:
    """`implied_fx / published_fx`, guarded against being handed nonsense.

    `implied_fx` comes from `live_detect_test.py`'s diagnostic line
    (`implied_fx = marker_side_px * Z / marker_size`) and `published_fx` from `camera_info`.
    The 2026-07-09 rig measurement was 193.8 / 183.23 = 1.058.

    `max_plausible` is a sanity bound, not a tolerance: a ratio outside [1/1.5, 1.5] means
    the wrong numbers were paired (a different resolution, a mis-measured marker), and a
    scale correction is the wrong tool for whatever is actually wrong. Refuse rather than
    bake a typo into every subsequent estimate.
    """
    if not (np.isfinite(implied_fx) and np.isfinite(published_fx)):
        raise ValueError(f"non-finite focal lengths: implied={implied_fx}, published={published_fx}")
    if implied_fx <= 0 or published_fx <= 0:
        raise ValueError(f"focal lengths must be > 0: implied={implied_fx}, published={published_fx}")
    scale = float(implied_fx) / float(published_fx)
    if not (1.0 / max_plausible <= scale <= max_plausible):
        raise ValueError(
            f"focal_scale {scale:.4f} (implied {implied_fx:.2f} / published {published_fx:.2f}) is "
            f"outside [{1.0 / max_plausible:.3f}, {max_plausible:.3f}] — that is not a focal-scale "
            f"error, it is two numbers that do not belong together (different resolution? "
            f"mis-measured marker?). Fix the measurement, do not scale K by this"
        )
    return scale


def load_handeye_npz(
    path: str | Path,
    require_usable: bool = True,
    focal_scale: float = 1.0,
) -> RuntimeCalibration:
    """Load a solved hand-eye `.npz` (see `scripts/hw/collect_handeye.py::save_session`).

    Refuses, loudly, rather than returning something a caller might deploy:

    * a capture-only file (`has_solve` False) — there is no answer in it yet, re-solve with
      `collect_handeye.py --solve-from`
    * a file whose solve is flagged `usable=False` — it failed its own consistency checks
      (pre-flip control tripped, pose set under-conditioned, or the methods disagreed by
      more than the sim depth test's own 2.5 deg bound). Loading it anyway needs
      `require_usable=False` and a reason.
    * a file with no `usable` key at all — written by a build that predates the verdict, so
      the solve cannot be vouched for by inspection.

    `focal_scale` is passed through unvalidated-by-file: it is an INTRINSICS correction and
    has nothing to do with the hand-eye solve, so it is never read from this .npz. Use
    `focal_scale_from_measurement()` to derive it.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such calibration file: {path}")

    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:
        # numpy reports a non-archive as "Cannot load file containing pickled data when
        # allow_pickle=False", which reads like a security setting rather than "this is not
        # an .npz". Say the actual thing.
        raise ValueError(
            f"{path}: not a readable .npz archive ({type(exc).__name__}: {exc}). Truncated "
            f"download, or a different file type wearing an .npz name? Re-run "
            f"`collect_handeye.py --solve-from <capture>` to regenerate it"
        ) from exc

    with archive as data:
        keys = set(data.files)
        if "T_link6_cam" not in keys:
            has_solve = bool(data["has_solve"]) if "has_solve" in keys else False
            raise ValueError(
                f"{path}: no T_link6_cam in this file (has_solve={has_solve}). It is a capture, "
                f"not a result — re-solve it with "
                f"`collect_handeye.py --solve-from {path}` and load the output"
            )
        if "usable" not in keys:
            raise ValueError(
                f"{path}: carries a T_link6_cam but no `usable` verdict, so nothing here can "
                f"vouch for it (written by a build predating the verdict?). Re-solve with "
                f"`collect_handeye.py --solve-from {path}` to regenerate it"
            )

        usable = bool(data["usable"])
        note = str(data["usable_note"]) if "usable_note" in keys else ""
        if require_usable and not usable:
            raise ValueError(
                f"{path}: this solve is flagged usable=False and must not be deployed.\n"
                f"  reason: {note}\n"
                f"  Re-capture. If you are deliberately inspecting a rejected solve, pass "
                f"require_usable=False."
            )

        T = np.asarray(data["T_link6_cam"], dtype=np.float64)
        # Checked here, with file context, rather than left to RuntimeCalibration's own
        # guard: that one is for direct construction and cannot say which file is bad or
        # what to do about it, which is the whole difference on a rig day.
        if T.shape != (4, 4):
            raise ValueError(
                f"{path}: T_link6_cam has shape {T.shape}, expected (4, 4). This file is "
                f"corrupt or was not written by collect_handeye.save_session — do not "
                f"deploy it; re-solve the capture it came from"
            )
        if not np.all(np.isfinite(T)):
            raise ValueError(
                f"{path}: T_link6_cam contains non-finite values, so the solve did not "
                f"converge to a usable pose. Re-capture — a degenerate pose set is the "
                f"usual cause (check the pose-set quality report)"
            )
        provenance = {}
        for key in ("chosen_method", "created_utc", "solved_utc", "capture_cv2", "solve_cv2",
                    "marker_size_m", "n_poses", "pairwise_max_rotation_deg",
                    "pairwise_max_translation_mm"):
            if key in keys:
                value = data[key]
                provenance[key] = value.item() if getattr(value, "shape", None) == () else value

    prefix = "" if usable else "REJECTED SOLVE, loaded with require_usable=False: "
    return RuntimeCalibration(
        T_link6_cam=T,
        focal_scale=focal_scale,
        source=str(path),
        note=prefix + note,
        provenance=provenance,
    )
