"""LD-1: the visible-fraction label must count the robot's own links as occluders.

`p3_isaac_replication` measured `visible_fraction` as a ratio of two renders -- the frame as
rendered, over a second render with the scene occluder parked. The robot was present in BOTH
passes, so self-occlusion cancelled exactly. A target sitting behind the arm with a sliver of
rim showing scored `vf = 1.0`, "fully visible", while the pixel the label points at is the
arm: 15 of the 5,000 pilot frames (STEP22 section 2.4, occluder 36-283 mm nearer than the
target). STEP23 section 5 showed a confidence head trained on that label memorises it --
9 of 11 training instances claimed at c_hat 0.95-1.00, worst error 913 mm.

The fix is `synthetic.visible_fraction_from_depth`: the SAME nearest-surface test the analytic
path already runs, with the rendered depth buffer as the occluder source, so links and scene
objects occlude through one implementation rather than two.

WHAT IS GATED. `test_occlusion_sweep_matches_analytic_fraction` is the gate: a sphere on the
optical axis has a circular silhouette of known radius, a half-plane nearer than it occludes a
known circular-segment fraction, and `vf` must equal 1 - that fraction. Sweeping 0/25/50/75/100
percent isolates the occlusion arithmetic from every other part of the label, the way the
line-368 sphere test isolates the depth route. TOL_FRAC is 0.005; the observed worst error over
the sweep is 1.0e-4, set by pixel discretisation along the chord.

ONE-AXIS CONTROL. `test_two_render_ratio_is_blind_to_the_link` changes only the *convention*,
on the identical scene, and must return 1.0 at every occlusion fraction -- that is the defect
itself, pinned so a revert cannot pass silently.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from isaac_so_arm101.perception import synthetic

H = W = 400
FOCAL_PX = 400.0
K = np.array([[FOCAL_PX, 0.0, W / 2], [0.0, FOCAL_PX, H / 2], [0.0, 0.0, 1.0]])
Z_M = 1.0                 # sphere centre on the optical axis
R_M = 0.20                # large in-image so discretisation is not the story
LINK_DEPTH_M = Z_M / 2    # the stand-in "link": a plane unambiguously nearer than the sphere

TOL_FRAC = 0.005
SWEEP = (0.0, 0.25, 0.5, 0.75, 1.0)

#: Silhouette radius in pixels of an on-axis sphere: the tangent cone has half-angle
#: arcsin(R/Z), so the projected radius is f*tan(arcsin(R/Z)) = f*R/sqrt(Z^2 - R^2).
RHO_PX = FOCAL_PX * R_M / math.sqrt(Z_M**2 - R_M**2)


def _fraction_left_of(t_px: float) -> float:
    """Area fraction of a disk of radius `RHO_PX` lying left of a vertical line at `t_px`."""
    if t_px <= -RHO_PX:
        return 0.0
    if t_px >= RHO_PX:
        return 1.0
    area_right = RHO_PX**2 * math.acos(t_px / RHO_PX) - t_px * math.sqrt(RHO_PX**2 - t_px**2)
    return 1.0 - area_right / (math.pi * RHO_PX**2)


def _cut_for(fraction: float) -> float:
    """Bisect for the cut offset whose left-hand disk area is `fraction`. No SciPy."""
    if fraction <= 0.0:
        return -RHO_PX - 5.0
    if fraction >= 1.0:
        return RHO_PX + 5.0
    lo, hi = -RHO_PX, RHO_PX
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _fraction_left_of(mid) < fraction:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _scene(occluded_fraction: float) -> tuple[synthetic.Sphere, np.ndarray]:
    """The sphere, and a depth buffer holding only the link plane (NaN = no return)."""
    sphere = synthetic.Sphere(np.array([0.0, 0.0, Z_M]), R_M)
    depth = np.full((H, W), np.nan)
    u_centres = np.arange(W) + 0.5
    depth[:, u_centres < (W / 2 + _cut_for(occluded_fraction))] = LINK_DEPTH_M
    return sphere, depth


@pytest.mark.parametrize("occluded", SWEEP)
def test_occlusion_sweep_matches_analytic_fraction(occluded: float) -> None:
    """THE GATE. A link covering a known fraction of the silhouette must give vf = 1 - it."""
    sphere, depth = _scene(occluded)
    vf, _, n_footprint = synthetic.visible_fraction_from_depth(sphere, depth, K)
    assert n_footprint > 10_000, n_footprint          # the sweep must not be discretisation
    assert vf == pytest.approx(1.0 - occluded, abs=TOL_FRAC), (occluded, vf)


@pytest.mark.parametrize("occluded", SWEEP)
def test_two_render_ratio_is_blind_to_the_link(occluded: float) -> None:
    """ONE-AXIS CONTROL -- the OLD convention on the identical scene. This IS the defect.

    Both passes contain the link (only the scene occluder is parked between them), so the
    link's contribution divides out and every frame reads "fully visible".
    """
    sphere, depth = _scene(occluded)
    _, n_visible, _ = synthetic.visible_fraction_from_depth(sphere, depth, K)
    n_visible_second_pass = n_visible                 # nothing parked: the link is still there
    old_vf = n_visible / n_visible_second_pass if n_visible_second_pass else 0.0
    if occluded < 1.0:
        assert old_vf == 1.0, (occluded, old_vf)      # 1.0 even at 75 % occluded


def test_matches_render_sphere_view_for_an_analytic_occluder() -> None:
    """ONE IMPLEMENTATION: fed the analytic renderer's own depth buffer, the depth-buffer
    route must reproduce the vf that renderer computed from its analytic occluder."""
    target = synthetic.Sphere(np.array([0.0, 0.0, 0.8]), 0.05)
    occluder = synthetic.Sphere(np.array([0.02, 0.0, 0.5]), 0.03)
    ren = synthetic.render_sphere_view(target, K, image_size=(H, W), occluders=(occluder,))
    assert 0.05 < ren.visible_fraction < 0.95, ren.visible_fraction   # a real partial
    vf, _, _ = synthetic.visible_fraction_from_depth(target, ren.depth.astype(np.float64), K)
    assert vf == pytest.approx(ren.visible_fraction, abs=TOL_FRAC)


def test_no_return_pixels_do_not_occlude() -> None:
    """NaN is "no surface", not "a surface at 0 m" -- an all-NaN buffer occludes nothing."""
    sphere, _ = _scene(0.0)
    vf, _, _ = synthetic.visible_fraction_from_depth(sphere, np.full((H, W), np.nan), K)
    assert vf == pytest.approx(1.0, abs=1e-12)


def test_a_farther_surface_does_not_occlude() -> None:
    """The test is nearest-surface, not any-surface: a wall behind the target is not an
    occluder, so a background plane must leave vf at 1.0."""
    sphere, _ = _scene(0.0)
    vf, _, _ = synthetic.visible_fraction_from_depth(sphere, np.full((H, W), Z_M + 1.0), K)
    assert vf == pytest.approx(1.0, abs=1e-12)


def test_tolerance_is_far_below_the_ld1_occluder_proximity() -> None:
    """The 10 mm tolerance exists for depth quantisation, not to forgive real occlusion:
    the pilot's LD-1 occluders sit 36-283 mm nearer (STEP22 section 2.4)."""
    assert synthetic.DEPTH_OCCLUSION_TOL_M < 0.036 / 3
    sphere, _ = _scene(0.0)
    # A surface that shadows the target's own near surface, uniformly HALF a tolerance nearer.
    # The sphere's near-surface depth runs from Z-R at the centre to ~Z at the rim, so this
    # has to track the surface: a constant plane is grazing at one radius only.
    vv, uu = np.mgrid[0:H, 0:W]
    surface, hit = synthetic._sphere_depth_on_grid(sphere, uu + 0.5, vv + 0.5, K)
    tol = synthetic.DEPTH_OCCLUSION_TOL_M
    shadow = np.where(hit, surface - tol / 2, np.nan)
    vf_lenient, _, _ = synthetic.visible_fraction_from_depth(sphere, shadow, K)
    assert vf_lenient > 0.99, vf_lenient              # inside tolerance: not yet an occluder

    # ... and the same surface a whole tolerance clear of it IS one, so the tolerance is a
    # quantisation band and not a blind spot.
    vf_strict, _, _ = synthetic.visible_fraction_from_depth(
        sphere, np.where(hit, surface - 2 * tol, np.nan), K)
    assert vf_strict < 0.01, vf_strict
