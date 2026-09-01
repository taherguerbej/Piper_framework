"""The depth-reduction interface (P3 contract §6) -- ONE call site, swappable method.

WHY THIS IS A MODULE AND NOT A LINE OF CODE
-------------------------------------------
P2 measured that the dominant error in the non-learned range estimate is not resolution but
the reduction of depth over the detected mask: taking the median over an EXTENDED mask on a
surface that recedes from the camera returns a value biased away from the near point.
P2 cleanup §3 then showed the size of that bias is a property of the TARGET'S SHAPE, not of
the estimator -- implied `KAPPA` spans 0.00 (any planar front face) to 2.73 (cube corner-on),
with 0.92 for the 25 mm sphere. **No `KAPPA` and no sphere-sagitta correction appears in this
module, deliberately**: for the planar ArUco the deployed estimator detects today, a sphere
correction would inject ~4.3 mm of error where the truth is ~0.

The shape-independent cure P2 measured instead (cleanup §3.1) is to SHRINK the neighbourhood:
at 518x294 and Z = 0.50 m, going from the full mask to `0.20 x` its radius cut the sphere's
error 39x (5.341 -> 0.138 mm) and the cube-45 deg's 6x (15.899 -> 2.576 mm), with 9 pixels
still in the median.

CHANGING THE DEFAULT CANNOT INVALIDATE A STORED LABEL -- P4 TEST 3, proved twice
--------------------------------------------------------------------------------
ADOPTED DEFAULT CHANGED 2026-09-01: `core_median` -> `core_percentile`. On the REAL renderer
`core_percentile` wins by ~2x on the range term, measured three times independently (P3.5 §5 at
154x112, and twice at 224x126 -- `HANDOFF_STEP9` §3). It LOSES on the analytic renderer, which
is why it was not adopted earlier; the mechanism is that a real render carries partial-coverage
edge pixels that read FARTHER, which a low percentile rejects and a median does not. The
analytic renderer has hard edges and nothing to reject. **O6 is still open and is where this
could flip back**: at `n_core ~ 3` a 10th percentile IS the minimum, and min-of-N is the
fragile choice under real ZED depth noise, which no sim measurement here can exhibit.
NOTE there are TWO default sites -- this function and `baseline_estimate.recover_point_cam`;
they must move together, and the second shadowed the first until 2026-09-01.

The older note, kept because its reasoning still stands: label
generation has zero dependency on this module. Two independent AST scans agree. The
transitive import closure of `labels.py` is `{geometry, labels}` -- neither `depth_reduce`
nor `baseline_estimate` is reachable even at import time. The reachable call graph from
`make_label` is 8 functions across those same 2 modules. The reverse control confirms the
scan can find a real edge: `baseline_estimate -> depth_reduce` is True, and
`baseline_estimate -> labels` is False. Both P3.5 reports also carry all four reductions
computed against ONE label set in a single pass, with an identical n per method.

So a dataset generated today does not need regenerating when O6 decides. (Grep is not a
substitute for the scan here: this module's own docstring names `depth_reduce` inside the
sentence explaining why the label does NOT come from depth -- exactly how the P0.6 tripwire
misfired once already.)

THE 154x112 CAVEAT THAT `0.20x` ALONE DOES NOT SURVIVE -- read before changing the default
----------------------------------------------------------------------------------------
P2's `0.20x` figure was measured at 518x294, where the 25 mm sphere at 0.50 m is ~9 px in
radius. At the ADOPTED 154x112 the same sphere is `fx * r / Z = 53.916 * 0.025 / 0.5` =
**2.70 px** in radius, so `0.20 x r_mask` is 0.54 px -- BELOW one pixel. Taken literally the
rule degenerates to the single centre pixel, which is P2's ablation B (`bilinear(depth,u,v)`),
not its baseline A, and has no noise rejection at all.

So the rule here is `r_core = max(core_radius_frac * r_mask, min_core_radius_px)` with an
explicit pixel floor, and the floor is a NAMED, MEASURED parameter rather than an accident of
the fraction. See `MIN_CORE_RADIUS_PX` for the number in force and where it was measured.

Per the contract, the STORED dataset label never passes through this function (§4.3): the
label is simulator ground truth. This is the RECOVERY path -- the round-trip test, the
non-learned baseline, and any network depth route.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Fraction of the mask's equivalent-area radius used as the reduction neighbourhood.
#: P2 cleanup §3.1's baseline-A value, measured at 518x294. PROVISIONAL: it was chosen
#: against a NOISELESS renderer and must be re-derived against real ZED depth noise before
#: deployment (contract O6).
CORE_RADIUS_FRAC: float = 0.20

#: Pixel floor on the neighbourhood radius, so `CORE_RADIUS_FRAC` cannot silently collapse to
#: a single pixel at the adopted 154x112 (see the module docstring). 1.0 px keeps the
#: 4-neighbourhood -- 5 pixels for a disk of radius 1.0 -- which is the smallest core that can
#: reject a single bad tap at all, and is the "smallest that still rejects obvious noise"
#: rather than the largest that still looks stable.
MIN_CORE_RADIUS_PX: float = 1.0

#: Method identifiers recorded per frame by anything that calls `reduce_depth`.
METHOD_CORE_MEDIAN = "core_median"          # A -- the baseline
METHOD_CENTRE_PIXEL = "centre_pixel"        # B -- ablation, n = 1
METHOD_CORE_PERCENTILE = "core_percentile"  # B -- ablation, low percentile over the core
METHOD_FULL_MASK_MEDIAN = "full_mask_median"  # B -- the negative control; this IS P2's estimator

METHODS = (METHOD_CORE_MEDIAN, METHOD_CENTRE_PIXEL, METHOD_CORE_PERCENTILE, METHOD_FULL_MASK_MEDIAN)


@dataclass(frozen=True)
class ReducedDepth:
    """`reduce_depth`'s return, contract §6.1: `(z_metres, n_px_used, method_id)`."""

    z_m: float
    n_px_used: int
    method_id: str
    core_radius_px: float


def erode4(mask: np.ndarray) -> np.ndarray:
    """4-connected single-pixel erosion; the silhouette ring is where flying pixels live.

    Duplicated in behaviour -- NOT imported -- from
    `scripts/analysis/p05_resolution_sweep.py:402`, which cannot be imported because that
    module launches a `SimulationApp` at import time. `tests/test_depth_reduce.py` extracts
    the sweep's version from source with `ast` and asserts the two agree on random masks, so
    the duplication is checked rather than trusted.
    """
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    out[1:, :] &= m[:-1, :]
    out[:-1, :] &= m[1:, :]
    out[:, 1:] &= m[:, :-1]
    out[:, :-1] &= m[:, 1:]
    out[0, :] = False
    out[-1, :] = False
    out[:, 0] = False
    out[:, -1] = False
    return out


def mask_equivalent_radius_px(mask: np.ndarray) -> float:
    """Radius of the disk with the same area as `mask`: `sqrt(n / pi)`.

    Area-equivalent rather than max-extent, because a partially occluded or frame-clipped
    blob has a max extent that no longer describes the depth spread across it.
    """
    n = int(np.count_nonzero(mask))
    return float(np.sqrt(n / np.pi)) if n else 0.0


def reduce_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    uv: tuple[float, float] | np.ndarray,
    K: np.ndarray | None = None,
    *,
    method: str = METHOD_CORE_PERCENTILE,
    core_radius_frac: float = CORE_RADIUS_FRAC,
    min_core_radius_px: float = MIN_CORE_RADIUS_PX,
    percentile: float = 10.0,
) -> ReducedDepth | None:
    """Reduce a depth image over the detected target to ONE range, contract §6.1.

    `depth` is `distance_to_image_plane` in metres (the Z component in the optical frame),
    NOT ray length -- `geometry.backproject` is only correct for Z. `mask` is the detected
    target's pixels. `uv` is the detected centroid in CENTRE convention (`index + 0.5`).
    `K` is accepted because the contract fixes this signature; the pixel-space methods here
    do not need it, and it is ignored rather than quietly repurposed.

    Returns `None` when the mask carries no finite positive depth -- a real case (a target
    visible in RGB with no depth return) that must stay distinguishable from a range of 0.
    """
    depth = np.asarray(depth, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if method not in METHODS:
        raise ValueError(f"unknown reduction method {method!r}; expected one of {METHODS}")

    valid = mask & np.isfinite(depth) & (depth > 0.0)
    if not valid.any():
        return None

    if method == METHOD_FULL_MASK_MEDIAN:
        # P2's own estimator, kept as the negative control: erode once, median over the rest.
        core = erode4(valid)
        sample = core if core.any() else valid
        return ReducedDepth(float(np.median(depth[sample])), int(sample.sum()),
                            method, mask_equivalent_radius_px(valid))

    u, v = float(uv[0]), float(uv[1])
    if method == METHOD_CENTRE_PIXEL:
        # Nearest-neighbour tap, never bilinear: a bilinear tap across the silhouette blends
        # the target with whatever is behind it.
        ui, vi = int(np.floor(u)), int(np.floor(v))
        H, W = depth.shape
        if not (0 <= vi < H and 0 <= ui < W and valid[vi, ui]):
            return None
        return ReducedDepth(float(depth[vi, ui]), 1, method, 0.0)

    r_core = max(core_radius_frac * mask_equivalent_radius_px(valid), float(min_core_radius_px))
    H, W = depth.shape
    # Pixel CENTRES, so the distance is measured in the same convention `uv` is expressed in.
    yy, xx = np.mgrid[0:H, 0:W]
    within = ((xx + 0.5 - u) ** 2 + (yy + 0.5 - v) ** 2) <= r_core**2
    core = valid & within
    if not core.any():
        # The core disk can miss every valid pixel two ways: the centroid falls OFF the mask
        # (a thin crescent under heavy partial occlusion), or `r_core` is below the 0.707 px
        # worst-case distance from an arbitrary sub-pixel point to the nearest pixel centre.
        # Fall back to the SINGLE NEAREST valid pixel -- the smallest neighbourhood, never the
        # whole mask. Falling back to the full mask here would silently hand the worst option
        # to exactly the poses the small core exists to protect, which is the "largest that
        # still looks stable" failure this module is built to avoid. `core_radius_px = 0.0`
        # records that the fallback fired.
        vy, vx = np.nonzero(valid)
        d2 = (vx + 0.5 - u) ** 2 + (vy + 0.5 - v) ** 2
        j = int(np.argmin(d2))
        core = np.zeros_like(valid)
        core[vy[j], vx[j]] = True
        r_core = 0.0

    if method == METHOD_CORE_PERCENTILE:
        z = float(np.percentile(depth[core], percentile))
    else:
        z = float(np.median(depth[core]))
    return ReducedDepth(z, int(core.sum()), method, float(r_core))
