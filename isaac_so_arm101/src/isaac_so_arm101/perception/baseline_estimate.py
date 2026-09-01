"""The NON-LEARNED baseline: one (rgb, depth) frame -> `point_cam`, in the optical frame.

This is the thing P4's network has to beat, and it is the RECOVERY half of P3's round-trip
test: the label is composed forward from ground truth (`labels.make_label`) and recovered
backward through this module from the rendered image alone. The two must agree, and that
comparison is what caught the 90 deg mount bug and the half-pixel centroid bug the first time.

It is deliberately the SAME pipeline the P0.5 resolution sweep measured -- red-dominance
colour mask, blob centroid in pixel-CENTRE convention, a depth reduction over the mask, and
the sphere's near-surface-to-centre offset -- with exactly one thing changed, the depth
reduction, which is now `depth_reduce.reduce_depth` and defaults to a SMALL neighbourhood
rather than the full mask (contract §6; P2 cleanup §3.1).

TWO CORRECTIONS THAT ARE NOT THE SAME THING (contract §4.3) -- conflating them is the trap:

  1. `radius_m` -- the NEAR SURFACE to CENTRE offset along the ray. +0.025 m for the sim
     sphere. Geometry-specific, exact in sim, and applied here.
  2. the REDUCTION bias -- the measured "near surface" is itself too far, because a median
     over an extended mask on a receding surface is biased away from the near point. That is
     attacked by SHRINKING the neighbourhood (`depth_reduce`), never by a correction constant.
     No `KAPPA` and no sagitta term appears anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import depth_reduce, geometry

#: Deployed detector thresholds, from `scripts/analysis/target_pose_from_camera.py`
#: (`detect_targets`) and reproduced by the P0.5 sweep's `strict` mode. At 154x112 the strict
#: detector fires on 98.6 % of the sweep's poses (`HANDOFF_P2_closeout` §5).
STRICT_R_MIN, STRICT_GB_MAX, STRICT_MARGIN, STRICT_MIN_PX = 110, 90, 40, 8
#: `permissive` only asks that red dominate, and accepts a single pixel. It separates "the
#: target is below the DETECTOR's threshold" from "below the SAMPLING limit" -- two different
#: failures that a single mode would report as one.
PERM_MARGIN, PERM_R_MIN, PERM_MIN_PX = 10, 60, 1


@dataclass(frozen=True)
class BlobDetection:
    uv: tuple[float, float]      # centroid, pixel-CENTRE convention (index + 0.5)
    mask: np.ndarray             # (H, W) bool, the colour-and-depth-valid mask
    area_px: int                 # colour mask, before the depth-validity test
    n_valid_px: int              # after it
    valid_depth_frac: float


def detect_red_blob(rgb: np.ndarray, depth: np.ndarray, strict: bool = False) -> BlobDetection | None:
    """Red-target blob detection. Behaviourally identical to `p05_resolution_sweep.detect`.

    Duplicated rather than imported because that module launches a `SimulationApp` at import
    time; `tests/test_baseline_estimate.py` extracts the sweep's function from source with
    `ast` and asserts the two agree pixel-for-pixel on rendered frames.

    PIXEL-CENTRE CONVENTION (`+0.5`). `np.nonzero` yields integer pixel INDICES, while the
    projection uses `cx = W/2`, i.e. the convention in which pixel `i` spans `[i, i+1)` and
    its centre is `i + 0.5`. The mean of raw indices is therefore half a pixel low on BOTH
    axes -- a constant 0.707 px, worth 6.6 mm at 0.5 m and 154x112, which P2 initially
    misread as a quantisation floor. See `HANDOFF_P2_closeout_2026-08-30.md` §1.
    """
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    finite = np.isfinite(depth) & (depth > 0)
    if strict:
        m = (r > STRICT_R_MIN) & (g < STRICT_GB_MAX) & (b < STRICT_GB_MAX) & (
            (r - np.maximum(g, b)) > STRICT_MARGIN)
        min_px = STRICT_MIN_PX
    else:
        m = (r > np.maximum(g, b) + PERM_MARGIN) & (r > PERM_R_MIN)
        min_px = PERM_MIN_PX
    m_valid = m & finite
    n_mask, n_valid = int(m.sum()), int(m_valid.sum())
    if n_valid < min_px:
        return None
    vs, us = np.nonzero(m_valid)
    return BlobDetection(
        uv=(float(us.mean()) + 0.5, float(vs.mean()) + 0.5),
        mask=m_valid,
        area_px=n_mask,
        n_valid_px=n_valid,
        valid_depth_frac=float(n_valid / max(n_mask, 1)),
    )


@dataclass(frozen=True)
class BaselineEstimate:
    point_cam: np.ndarray        # (3,) metres, optical frame -- the sphere CENTRE
    point_surface_cam: np.ndarray  # (3,) before the near-surface-to-centre offset
    uv: tuple[float, float]
    z_reduced_m: float
    n_core_px: int
    core_radius_px: float
    method_id: str
    area_px: int
    n_valid_px: int


def recover_point_cam(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    radius_m: float,
    *,
    strict: bool = False,
    method: str = depth_reduce.METHOD_CORE_PERCENTILE,
    core_radius_frac: float = depth_reduce.CORE_RADIUS_FRAC,
    min_core_radius_px: float = depth_reduce.MIN_CORE_RADIUS_PX,
) -> BaselineEstimate | None:
    """Image -> target CENTRE in the optical frame. `None` if the target is not detected.

    `radius_m` is the target's own near-surface-to-centre offset and is SHAPE-SPECIFIC: pass
    0.0 for a planar target. Applied along the viewing ray, which is exact for the ray through
    a sphere's centre -- the centroid ray, by construction. Uncorrected, every resolution
    reports a floor of about one radius and a resolution sweep looks flat.
    """
    det = detect_red_blob(rgb, depth, strict=strict)
    if det is None:
        return None
    red = depth_reduce.reduce_depth(
        depth, det.mask, det.uv, K, method=method,
        core_radius_frac=core_radius_frac, min_core_radius_px=min_core_radius_px,
    )
    if red is None:
        return None
    p_surface = geometry.backproject(det.uv, red.z_m, K)
    n = float(np.linalg.norm(p_surface))
    p_centre = p_surface + radius_m * (p_surface / n) if n > 1e-12 else p_surface
    return BaselineEstimate(
        point_cam=p_centre,
        point_surface_cam=p_surface,
        uv=det.uv,
        z_reduced_m=red.z_m,
        n_core_px=red.n_px_used,
        core_radius_px=red.core_radius_px,
        method_id=red.method_id,
        area_px=det.area_px,
        n_valid_px=det.n_valid_px,
    )
