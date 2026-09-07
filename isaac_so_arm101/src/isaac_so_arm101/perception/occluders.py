"""AP-0 -- the LEAF occluder model. ONE implementation, TWO callers (the v5-S render env and the
P3 generator), and the analytic evaluator the visibility-map instrument runs on.

WHY LEAVES. STEP30 section 3: in the pilot, occlusion is a sphere planted ON the target's ray by
rejection sampling to a wanted `visible_fraction` band, per frame, so d(vf)/d(camera pose) is
identically zero except on the 1.4 % of frames where the robot's own link is in the way. A
left-arm policy rewarded on delta-vf has nothing to learn there. A leaf configuration is FIXED IN
THE WORLD around the target, so what the camera sees is a function of where the camera is -- the
thing a viewpoint policy could act on. Whether that function is learnable is what
`scripts/vision/ap0_visibility_map.py` measures BEFORE any policy exists.

THE MODEL (spec, frozen for AP-0):
  * K thin discs, K in {3, 6, 10} as the difficulty levels (`LEAF_K_LEVELS`);
  * disc radius  U(0.03, 0.06) m               (`LEAF_RADIUS_M`)
  * disc centre  at distance U(0.05, 0.15) m from the TARGET CENTRE, direction uniform on S2
                                                (`LEAF_SHELL_M`; uniform in DISTANCE, not in
                                                volume -- stated, so no one reads it as a
                                                volume-uniform cloud);
  * disc normal  uniform on S2 (a leaf is two-sided: a plane hit from either side occludes);
  * colour       green, matte: `LEAF_COLOR` == the sphere occluder's (0.10, 0.55, 0.20), so the
                 P3 census's `_green_mask` counts leaves as occluder pixels unchanged;
  * kinematic, no collider, no physics -- placed, never simulated.
  A leaf draw is ALWAYS `LEAF_K_MAX` discs; a caller wanting K uses the FIRST K. That nests the
  three difficulty levels (K=3 is a subset of K=6 is a subset of K=10) so a comparison across K on
  one seed is paired, not three independent draws.

ONE OCCLUSION TEST. The analytic evaluator (`leaf_visible_fraction`) builds the leaves' depth
buffer and hands it to `synthetic.visible_fraction_from_depth` -- the SAME nearest-surface rule
the P3 label uses on the RENDERED depth buffer (LD-1 fix, STEP24). Nothing here re-implements
the visibility rule; the disc only contributes a depth. The batched evaluator in the instrument
script reproduces this function on windows and is asserted equal to it on random draws.

FRAMES. A `LeafDisc` carries its own frame implicitly: `sample_leaf_discs` returns discs in the
frame `target_centre` was given in; `transform_discs` moves them. The P3 generator samples in the
OPTICAL frame (its target is sampled there) and lifts to the world through the render-time camera
pose; the instrument samples in the ROOT frame and brings discs into each camera frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import synthetic

# ------------------------------------------------------------------------------ the spec
LEAF_K_LEVELS: tuple[int, ...] = (3, 6, 10)
LEAF_K_MAX: int = 10
LEAF_RADIUS_M: tuple[float, float] = (0.03, 0.06)
LEAF_SHELL_M: tuple[float, float] = (0.05, 0.15)
LEAF_COLOR: tuple[float, float, float] = (0.10, 0.55, 0.20)
#: The RENDERED disc is a cylinder of this height (a zero-thickness prim does not exist in USD
#: shapes); the ANALYTIC disc is a plane. 2 mm is a fifth of `synthetic.DEPTH_OCCLUSION_TOL_M`,
#: so the two agree under the visibility rule everywhere but at a grazing rim.
LEAF_THICKNESS_M: float = 0.002


@dataclass(frozen=True)
class LeafDisc:
    """A two-sided disc: centre (3,) m, unit normal (3,), radius m. Frame = the caller's."""

    centre: np.ndarray
    normal: np.ndarray
    radius_m: float


def _unit_sphere(rng: np.random.Generator, n: int) -> np.ndarray:
    """n directions uniform on S2 (normalised Gaussians)."""
    v = rng.normal(size=(n, 3))
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def sample_leaf_discs(
    rng: np.random.Generator,
    target_centre: np.ndarray,
    k: int = LEAF_K_MAX,
    *,
    radius_m: tuple[float, float] = LEAF_RADIUS_M,
    shell_m: tuple[float, float] = LEAF_SHELL_M,
) -> tuple[LeafDisc, ...]:
    """`k` discs around `target_centre`, in `target_centre`'s frame. Draw order is FIXED
    (directions, distances, normals, radii -- each as one vectorised call) so the first K of a
    `LEAF_K_MAX` draw are the K-disc configuration of the same seed."""
    c = np.asarray(target_centre, dtype=np.float64)
    dirs = _unit_sphere(rng, k)
    dist = rng.uniform(shell_m[0], shell_m[1], size=k)
    normals = _unit_sphere(rng, k)
    radii = rng.uniform(radius_m[0], radius_m[1], size=k)
    return tuple(LeafDisc(centre=c + dirs[i] * dist[i], normal=normals[i], radius_m=float(radii[i]))
                 for i in range(k))


def transform_discs(T: np.ndarray, discs: tuple[LeafDisc, ...]) -> tuple[LeafDisc, ...]:
    """Discs expressed in frame B -> frame A, given `T` = T_A_B (4x4)."""
    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    return tuple(LeafDisc(centre=R @ d.centre + t, normal=R @ d.normal, radius_m=d.radius_m) for d in discs)


def disc_quat_wxyz(normal: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) rotating +Z onto `normal` -- the pose of a `CylinderCfg(axis="Z")`
    prim standing in for the disc. Shortest arc; the antipodal case picks the X axis."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, n))
    if c < -1.0 + 1e-9:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(z, n)
    w = 1.0 + c
    q = np.array([w, axis[0], axis[1], axis[2]])
    return q / np.linalg.norm(q)


# ------------------------------------------------------------------------ analytic depth
def disc_depth_on_grid(
    disc: LeafDisc, uu: np.ndarray, vv: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`distance_to_image_plane` and hit mask of one disc over a pixel grid, the SAME ray
    convention as `synthetic._sphere_depth_on_grid`: pixel centres, direction
    `((u-cx)/fx, (v-cy)/fy, 1)` unnormalised so the ray parameter IS z. Two-sided."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    c = np.asarray(disc.centre, dtype=np.float64)
    n = np.asarray(disc.normal, dtype=np.float64)
    denom = dx * n[0] + dy * n[1] + n[2]
    num = float(c @ n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(denom) > 1e-12, num / denom, np.nan)
    hit = np.isfinite(t) & (t > 0.0)
    px = dx * t - c[0]
    py = dy * t - c[1]
    pz = t - c[2]
    hit &= (px * px + py * py + pz * pz) <= float(disc.radius_m) ** 2
    t = np.where(hit, t, np.nan)
    return t, hit


def analytic_depth(
    K: np.ndarray,
    image_size: tuple[int, int],
    discs: tuple[LeafDisc, ...] = (),
    spheres: tuple[synthetic.Sphere, ...] = (),
) -> np.ndarray:
    """Nearest-surface depth (H, W) of the occluders alone, NaN where nothing is hit. This is the
    analytic stand-in for the renderer's depth buffer, in the shape `visible_fraction_from_depth`
    consumes -- the target itself is NOT drawn into it, exactly as the label's rule reads the
    scene's depth as 'everything that could be nearer than the target'."""
    H, W = int(image_size[0]), int(image_size[1])
    vv, uu = np.mgrid[0:H, 0:W]
    uu = uu + 0.5
    vv = vv + 0.5
    depth = np.full((H, W), np.nan, dtype=np.float64)
    for d in discs:
        t, hit = disc_depth_on_grid(d, uu, vv, K)
        depth = np.where(hit & (np.isnan(depth) | (t < depth)), t, depth)
    for s in spheres:
        t, hit = synthetic._sphere_depth_on_grid(s, uu, vv, K)
        depth = np.where(hit & (np.isnan(depth) | (t < depth)), t, depth)
    return depth


def leaf_visible_fraction(
    target: synthetic.Sphere,
    discs: tuple[LeafDisc, ...],
    K: np.ndarray,
    image_size: tuple[int, int],
    spheres: tuple[synthetic.Sphere, ...] = (),
) -> tuple[float, int, int]:
    """(vf, n_visible, n_footprint) of `target` behind `discs` (and any `spheres`), by the label's
    own rule: `synthetic.visible_fraction_from_depth` on the analytic depth buffer."""
    depth = analytic_depth(K, image_size, discs, spheres)
    return synthetic.visible_fraction_from_depth(target, depth, K)


def render_leaf_view(
    target: synthetic.Sphere,
    K: np.ndarray,
    image_size: tuple[int, int],
    discs: tuple[LeafDisc, ...],
    background_rgb: tuple[int, int, int] = synthetic.BACKGROUND_RGB,
) -> synthetic.SphereRender:
    """An RGB + depth preview of target and leaves (flat matte green, target Lambert-shaded as in
    `synthetic.render_sphere_view`). For spot-checks and the analytic-vs-rendered comparison; the
    `visible_fraction` it carries is `leaf_visible_fraction`'s, not a second rule."""
    H, W = int(image_size[0]), int(image_size[1])
    vv, uu = np.mgrid[0:H, 0:W]
    uu = uu + 0.5
    vv = vv + 0.5
    t_t, hit_t = synthetic._sphere_depth_on_grid(target, uu, vv, K)
    rgb = np.zeros((H, W, 3), dtype=np.float64)
    rgb[:] = np.asarray(background_rgb, dtype=np.float64)
    shaded = synthetic._shade(target, t_t, hit_t, uu, vv, K)
    rgb[hit_t] = shaded[hit_t]
    depth = np.where(hit_t, t_t, np.nan)
    occ = analytic_depth(K, image_size, discs)
    in_front = np.isfinite(occ) & (~hit_t | (occ < t_t))          # what the eye sees: strict nearer
    rgb[in_front] = np.asarray(LEAF_COLOR) * 255.0 * 0.85
    depth = np.where(in_front, occ, depth)
    vf, n_vis, n_fp = synthetic.visible_fraction_from_depth(target, occ, K)
    # the mask follows the LABEL rule (tolerance `DEPTH_OCCLUSION_TOL_M`), not the strict RGB
    # compositing, so `target_mask.sum() == n_visible_px` and there is still one rule.
    nearer = np.isfinite(occ) & ((t_t - occ) > synthetic.DEPTH_OCCLUSION_TOL_M)
    return synthetic.SphereRender(
        rgb=np.clip(rgb, 0, 255).astype(np.uint8), depth=depth.astype(np.float32),
        target_mask=hit_t & ~nearer, visible_fraction=vf, n_visible_px=n_vis, n_footprint_px=n_fp)


# --------------------------------------------------------------- the pilot's sphere, as a control
@dataclass(frozen=True)
class RayPlantedSphere:
    """The pilot's occluder in the CAMERA frame, relative to the target ray: centre at
    `z_frac` of the target's z, offset `lateral_m` along camera `axis` (0 = x, 1 = y), radius
    `radius_m`. It moves WITH the camera by construction (`p3_generate_smoke_dataset._occluder_for`
    plants it per frame on the render pose's ray), which is why the pilot's vf has no viewpoint
    derivative -- the STEP30 section 3 control the instrument must reproduce at ~0 % learnable."""

    z_frac: float
    lateral_m: float
    axis: int
    radius_m: float

    def sphere_in_camera(self, p_cam: np.ndarray) -> synthetic.Sphere:
        p = np.asarray(p_cam, dtype=np.float64)
        centre = p * (self.z_frac)
        off = np.zeros(3)
        off[self.axis] = self.lateral_m
        return synthetic.Sphere(centre + off, self.radius_m, color=LEAF_COLOR)


def plan_ray_sphere_partial(
    rng: np.random.Generator, p_cam: np.ndarray, K: np.ndarray, image_size: tuple[int, int],
    tau_lo: float, tau_hi: float, target_radius_m: float = 0.025, tries: int = 40, radius_m: float | None = None,
) -> RayPlantedSphere | None:
    """`_occluder_for(want_partial=True)`'s draw, returned as the RELATIVE placement so the
    instrument can re-plant it in every camera frame: z fraction U(0.45, 0.80), radius
    U(0.03, 0.06) (or the FIXED `radius_m` a renderer that cannot rescale a spawned sphere needs --
    `p3_isaac_batched.OCC_RADIUS`), lateral offset U(-1.6, 1.6) r along x or y, accepted when the
    analytic vf lands in [tau_lo, tau_hi]. None after `tries` rejections."""
    p = np.asarray(p_cam, dtype=np.float64)
    z_frac = float(rng.uniform(0.45, 0.80))
    r_occ = float(rng.uniform(0.03, 0.06)) if radius_m is None else float(radius_m)
    for _ in range(tries):
        off = float(rng.uniform(-1.6, 1.6) * r_occ)
        axis = 0 if rng.random() < 0.5 else 1
        cand = RayPlantedSphere(z_frac=z_frac, lateral_m=off, axis=axis, radius_m=r_occ)
        vf = synthetic.render_sphere_view(synthetic.Sphere(p, target_radius_m), K, image_size=image_size,
                                          occluders=(cand.sphere_in_camera(p),)).visible_fraction
        if tau_lo <= vf <= tau_hi:
            return cand
    return None
