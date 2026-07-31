"""Procedural articulated foliage generator (USD + PhysX).

Builds a parameterised plant whose leaves are *individually movable* PhysX
articulation links, for the leaf-displacement task: one arm pushes leaves aside
to expose an occluded fruit, the other arm grasps it.

What this is not: a visual replica of any specific real tree. Geometry is
parameter-matched (leaf size, counts, compliance), not photo-matched.

Structural pattern (after Infinigen-Articulated, arXiv 2505.10755 -- pattern
only, no dependency): every branch and every leaf is a first-class articulation
link joined by a real revolute joint, never a parented ``Xform``. Joint metadata
(type, axis, stiffness, damping, range) is written per instance to the joint
prim's ``customData`` and mirrored into a sidecar ``.meta.json``. Generation is
continuously randomised rather than drawn from a handful of presets.

Authoring is done against raw USD/PhysX so no Kit/SimulationApp is needed -- see
:mod:`.usd_env`. Generating one plant takes well under a second.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .usd_env import ensure_pxr

ensure_pxr()

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, Vt  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
_UP = np.array([0.0, 0.0, 1.0])
_EPS = 1e-9

# USD angular drives and revolute limits are expressed in DEGREES, while the cfg
# (and Isaac Lab) speak radians. Everything crossing that boundary goes through
# these two factors -- see `_apply_angular_spring`.
_DEG_PER_RAD = 180.0 / math.pi
_RAD_PER_DEG = math.pi / 180.0

_WOOD_DENSITY = 700.0  # kg/m^3, green Ficus wood
_FRUIT_DENSITY = 950.0  # kg/m^3, roughly water-like berry flesh

# Physics-stability floor for the leaf collision slab. Real Ficus leaves are
# ~0.3 mm thick; PhysX convex/box contacts below ~1 mm tunnel and jitter, so the
# COLLISION proxy is thicker than the VISUAL card. Documented in the README.
_MIN_COLLISION_THICKNESS = 0.0015


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass
class FoliageGenCfg:
    """Generation parameters for one plant.

    Compliance defaults are *placeholders* derived from static-droop reasoning,
    not from measurements -- see the README checklist for what to re-measure on
    the real Ficus Benjamina. The invariant that must survive re-measurement is
    ``petiole_stiffness << branch_stiffness``: leaves have to yield to a push
    that barely moves the branch carrying them.
    """

    # -- trunk / branches ---------------------------------------------------
    trunk_height: float = 0.5
    n_branches: int = 8
    branch_length_range: tuple[float, float] = (0.15, 0.35)
    branch_levels: int = 2
    branch_stiffness: float = 1.5  # N*m/rad  (placeholder, see README)
    branch_damping: float = 0.05  # N*m*s/rad (~0.75 of critical)

    # -- leaves -------------------------------------------------------------
    leaves_per_branch_range: tuple[int, int] = (4, 10)
    leaf_length_range: tuple[float, float] = (0.04, 0.08)  # meters
    leaf_width_ratio: float = 0.4
    petiole_stiffness: float = 0.004  # N*m/rad, ~375x weaker than a branch
    petiole_damping: float = 4.0e-5  # N*m*s/rad (~0.4 of critical)
    leaf_mass: float = 0.0005  # kg

    # -- fruit --------------------------------------------------------------
    n_fruit_slots: int = 3
    fruit_radius_range: tuple[float, float] = (0.02, 0.035)
    occlusion_bias: float = 0.7
    """How strongly fruit slots are drawn toward positions screened by leaves.

    NOT a physical property -- it only reweights *sampling*. 0.0 picks fruit
    anchors uniformly among candidates; 1.0 concentrates the draw on the
    candidates with the most leaves between them and the camera. Realised as a
    softmax over occlusion z-scores with ``beta = occlusion_bias * 4``.
    """

    seed: int = 0

    # -- additions beyond the task spec (all documented in the README) -------
    trunk_radius: float = 0.022
    branch_radius_range: tuple[float, float] = (0.006, 0.011)
    branch_attach_span: tuple[float, float] = (0.35, 0.98)
    """Fraction of trunk height over which level-1 branches attach."""
    branch_elevation_range_deg: tuple[float, float] = (12.0, 55.0)
    branch_limit_deg: float = 25.0
    sub_branch_length_ratio: float = 0.55
    sub_branch_prob: float = 0.6
    sub_branches_per_branch_range: tuple[int, int] = (1, 2)
    sub_branch_angle_range_deg: tuple[float, float] = (25.0, 55.0)

    leaf_spread_range_deg: tuple[float, float] = (55.0, 95.0)
    """Angle between a leaf's long axis and its parent branch axis."""
    leaf_droop: float = 0.35  # 0-1, how much leaves sag toward -Z
    leaf_attach_span: tuple[float, float] = (0.25, 1.0)
    leaf_curvature: float = 0.25  # 0 = flat card, higher = deeper gutter
    leaf_visual_thickness: float = 0.0004
    petiole_limit_deg: float = 80.0
    petiole_armature: float = 1.0e-5
    """Added rotor inertia on petioles. Leaf links are ~0.5 g, which makes the
    spring numerically stiff; armature keeps the solver stable without needing
    a smaller physics dt."""

    camera_dir: tuple[float, float, float] = (0.0, -0.9, 0.44)
    """Unit-ish vector from the plant toward a plausible camera. Occlusion is
    scored along this direction -- 'behind leaves' is only meaningful w.r.t. a
    viewpoint."""
    occlusion_radius: float = 0.06
    """Leaves within this perpendicular distance of the fruit->camera ray count
    as occluders."""
    occlusion_depth: float = 0.45
    """How far toward the camera to look for occluding leaves."""
    fruit_candidates_per_branch: int = 3
    min_fruit_separation: float = 0.08

    solver_position_iterations: int = 16
    solver_velocity_iterations: int = 1

    def validate(self) -> None:
        """Fail loudly on parameter combinations that cannot produce a plant."""
        if self.branch_levels < 1:
            raise ValueError(f"branch_levels must be >= 1, got {self.branch_levels}")
        if self.n_branches < 1:
            raise ValueError(f"n_branches must be >= 1, got {self.n_branches}")
        if not 0.0 <= self.occlusion_bias <= 1.0:
            raise ValueError(f"occlusion_bias must be in [0, 1], got {self.occlusion_bias}")
        for name in ("branch_length_range", "leaf_length_range", "fruit_radius_range"):
            lo, hi = getattr(self, name)
            if lo > hi or lo <= 0.0:
                raise ValueError(f"{name} must satisfy 0 < lo <= hi, got {(lo, hi)}")
        lo, hi = self.leaves_per_branch_range
        if lo < 0 or lo > hi:
            raise ValueError(f"leaves_per_branch_range must satisfy 0 <= lo <= hi, got {(lo, hi)}")
        if self.leaf_mass <= 0.0:
            raise ValueError(f"leaf_mass must be > 0, got {self.leaf_mass}")
        if self.petiole_stiffness >= self.branch_stiffness:
            raise ValueError(
                "petiole_stiffness must be < branch_stiffness -- leaves have to displace "
                f"more easily than branches. Got petiole={self.petiole_stiffness}, "
                f"branch={self.branch_stiffness}."
            )


# --------------------------------------------------------------------------- #
# Build report
# --------------------------------------------------------------------------- #


@dataclass
class FruitSlotInfo:
    """One fruit attachment point and how well leaves screen it."""

    name: str
    parent_link: str
    position: tuple[float, float, float]
    radius: float
    occluding_leaves: int
    """Leaves between this fruit and the camera (the biased quantity)."""
    leaves_within_radius: int
    """Leaves within `occlusion_radius` of the fruit, direction-agnostic. This is
    the coarse geometric proxy the tests assert on."""


@dataclass
class FoliageBuildInfo:
    """Everything a downstream task cfg or a measurement comparison needs."""

    usd_path: str
    seed: int
    n_links: int
    n_joints: int
    n_branch_links: int
    n_level1_branches: int
    n_sub_branches: int
    n_leaves: int
    leaves_per_branch: list[int]
    branch_records: list[dict]
    """One entry per branch link: ``name``, ``level``, ``length``, ``radius``.
    Sub-branch lengths are deliberately below ``cfg.branch_length_range`` -- they
    are scaled off their parent -- so range checks must filter on ``level == 1``."""
    branch_length_range_used: tuple[float, float]
    leaf_length_range_used: tuple[float, float]
    leaf_width_range_used: tuple[float, float]
    fruit_slots: list[FruitSlotInfo]
    mean_occluding_leaves: float
    branch_joint_stiffness: float
    branch_joint_damping: float
    petiole_joint_stiffness: float
    petiole_joint_damping: float
    cfg: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fruit_slots"] = [asdict(f) for f in self.fruit_slots]
        return d

    def summary(self) -> str:
        """Human-readable parameter summary, for comparison against the real tree."""
        lo_b, hi_b = self.branch_length_range_used
        lo_l, hi_l = self.leaf_length_range_used
        lo_w, hi_w = self.leaf_width_range_used
        lines = [
            "=" * 68,
            f"Foliage instance  seed={self.seed}",
            "=" * 68,
            f"  USD                : {self.usd_path}",
            f"  links / joints     : {self.n_links} / {self.n_joints}",
            f"  branches           : {self.n_branch_links} "
            f"({self.n_level1_branches} level-1 + {self.n_sub_branches} sub)",
            f"  leaves             : {self.n_leaves} "
            f"(per branch: {min(self.leaves_per_branch)}-{max(self.leaves_per_branch)})",
            f"  branch length used : {lo_b:.3f} - {hi_b:.3f} m",
            f"  leaf length used   : {lo_l:.4f} - {hi_l:.4f} m",
            f"  leaf width used    : {lo_w:.4f} - {hi_w:.4f} m",
            "  compliance (per rad, as authored):",
            f"    branch  k={self.branch_joint_stiffness:.4g} N*m/rad  "
            f"c={self.branch_joint_damping:.4g} N*m*s/rad",
            f"    petiole k={self.petiole_joint_stiffness:.4g} N*m/rad  "
            f"c={self.petiole_joint_damping:.4g} N*m*s/rad",
            f"    ratio   branch/petiole = "
            f"{self.branch_joint_stiffness / self.petiole_joint_stiffness:.0f}x",
            f"  fruit slots ({len(self.fruit_slots)}):",
        ]
        for f in self.fruit_slots:
            x, y, z = f.position
            lines.append(
                f"    {f.name:<10s} on {f.parent_link:<16s} "
                f"p=({x:+.3f}, {y:+.3f}, {z:+.3f})  r={f.radius:.3f}  "
                f"occluders={f.occluding_leaves:2d}  near={f.leaves_within_radius:2d}"
            )
        lines.append(f"  mean occluding leaves : {self.mean_occluding_leaves:.2f}")
        lines.append("=" * 68)
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Small linear-algebra helpers (row-vector convention, matching Gf)
# --------------------------------------------------------------------------- #


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > _EPS else _UP.copy()


def _basis_from_z(z_axis: np.ndarray, roll: float = 0.0) -> np.ndarray:
    """Orthonormal basis (rows = local X, Y, Z in parent coords) with local +Z on
    ``z_axis``, rolled by ``roll`` radians about it."""
    z = _unit(z_axis)
    ref = _UP if abs(float(np.dot(z, _UP))) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = _unit(np.cross(ref, z))
    y = np.cross(z, x)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        x, y = c * x + s * y, -s * x + c * y
    return np.array([x, y, z])


def _quat(rot: np.ndarray) -> Gf.Quatf:
    """3x3 row-basis matrix -> ``Gf.Quatf``.

    Gf uses row vectors (``v * M``), so a matrix whose ROWS are the local axes
    expressed in parent coords is exactly the local->parent transform.
    """
    # A reflected (left-handed) basis is not a rotation, and ExtractRotation
    # converts one into a silently wrong quaternion -- links end up posed
    # plausibly but with joint frames that disagree between parent and child.
    det = float(np.linalg.det(rot))
    if det < 0.0:
        raise ValueError(f"basis is left-handed (det={det:.6f}); axis order must be cyclic")
    m = Gf.Matrix3d(*(float(v) for v in rot.reshape(9)))
    return Gf.Quatf(m.ExtractRotation().GetQuat())


class Frame:
    """A rigid pose: position plus a row-basis rotation, in stage coordinates."""

    __slots__ = ("pos", "rot")

    def __init__(self, pos: np.ndarray, rot: np.ndarray) -> None:
        self.pos = np.asarray(pos, dtype=float)
        self.rot = np.asarray(rot, dtype=float)

    def to_local_point(self, world_pt: np.ndarray) -> np.ndarray:
        return (np.asarray(world_pt, dtype=float) - self.pos) @ self.rot.T

    def to_local_rot(self, world_rot: np.ndarray) -> np.ndarray:
        return world_rot @ self.rot.T


# --------------------------------------------------------------------------- #
# Internal node bookkeeping
# --------------------------------------------------------------------------- #


@dataclass
class _Branch:
    name: str
    path: str
    frame: Frame
    axis: np.ndarray  # unit direction along the branch, stage coords
    length: float
    radius: float
    level: int
    anchor: np.ndarray  # stage-space attach point on the parent


@dataclass
class _Leaf:
    name: str
    center: np.ndarray  # stage-space leaf centroid
    length: float
    width: float


# --------------------------------------------------------------------------- #
# USD authoring primitives
# --------------------------------------------------------------------------- #


def _set_pose(prim: Usd.Prim, frame: Frame) -> None:
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*(float(c) for c in frame.pos)))
    xf.AddOrientOp().Set(_quat(frame.rot))


def _add_capsule(
    stage: Usd.Stage, path: str, length: float, radius: float, color: tuple[float, float, float]
) -> UsdGeom.Capsule:
    """Z-aligned capsule. ``length`` is the total span including both caps.

    Capsules (not cylinders) are deliberate: they are a native PhysX collision
    shape, and they match the repo's existing ``replace_cylinders_with_capsules=True``
    convention in ``DUAL_PIPER_CFG``.
    """
    cap = UsdGeom.Capsule.Define(stage, path)
    cyl_height = max(length - 2.0 * radius, 1e-4)
    cap.CreateHeightAttr(cyl_height)
    cap.CreateRadiusAttr(radius)
    cap.CreateAxisAttr(UsdGeom.Tokens.z)
    half = 0.5 * cyl_height + radius
    cap.CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(-radius, -radius, -half), Gf.Vec3f(radius, radius, half)])
    )
    cap.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    return cap


def _leaf_mesh_points(
    length: float, width: float, curvature: float, thickness: float, nu: int = 9, nv: int = 5
) -> tuple[list[Gf.Vec3f], list[int], list[int]]:
    """Lanceolate, gutter-curved leaf card centred on the link origin.

    Local frame: +X along the leaf's long axis (tip at +X/2), +Y across the
    blade, +Z the blade normal. The petiole hinge is about +Y, so the tip swings
    along +/-Z -- a face-first flap, which is how a pushed leaf actually moves.
    """
    pts: list[Gf.Vec3f] = []
    half_t = 0.5 * thickness
    for iu in range(nu):
        u = iu / (nu - 1)
        # sin(pi*u)^0.7: zero-width at petiole and tip, widest just past middle.
        profile = math.sin(math.pi * u) ** 0.7
        x = (u - 0.5) * length
        for iv in range(nv):
            v = iv / (nv - 1) - 0.5
            y = v * width * profile
            # Parabolic gutter across the blade, plus a slight overall droop.
            z = curvature * (y * y) / max(0.5 * width, _EPS) + half_t
            pts.append(Gf.Vec3f(float(x), float(y), float(z)))

    counts: list[int] = []
    indices: list[int] = []
    for iu in range(nu - 1):
        for iv in range(nv - 1):
            a = iu * nv + iv
            b = a + nv
            counts.append(4)
            indices.extend([a, b, b + 1, a + 1])
    return pts, counts, indices


def _add_leaf_geom(
    stage: Usd.Stage, link_path: str, length: float, width: float, cfg: FoliageGenCfg
) -> None:
    """Visual blade mesh + a separate box collision proxy under one leaf link."""
    pts, counts, indices = _leaf_mesh_points(
        length, width, cfg.leaf_curvature, cfg.leaf_visual_thickness
    )
    mesh = UsdGeom.Mesh.Define(stage, f"{link_path}/visual")
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    arr = np.array([[p[0], p[1], p[2]] for p in pts])
    mesh.CreateExtentAttr(
        Vt.Vec3fArray(
            [Gf.Vec3f(*(float(c) for c in arr.min(axis=0))), Gf.Vec3f(*(float(c) for c in arr.max(axis=0)))]
        )
    )
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.16, 0.42, 0.13)]))

    # Collision is a thin box, not the mesh: a convex hull of a near-zero-thickness
    # card is degenerate for PhysX, and a box is cheaper for the many-leaf counts
    # this asset reaches.
    cube = UsdGeom.Cube.Define(stage, f"{link_path}/collision")
    cube.CreateSizeAttr(2.0)  # unit cube spanning [-1, 1]; scaled below
    thick = max(cfg.leaf_visual_thickness, _MIN_COLLISION_THICKNESS)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddScaleOp().Set(Gf.Vec3f(float(0.5 * length), float(0.5 * width), float(0.5 * thick)))
    UsdGeom.Imageable(cube.GetPrim()).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    px = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    px.CreateContactOffsetAttr(0.002)
    px.CreateRestOffsetAttr(0.0)


def _make_link(
    stage: Usd.Stage, path: str, frame: Frame, *, mass: float | None, density: float | None
) -> Usd.Prim:
    """An Xform carrying ``RigidBodyAPI`` -- one articulation link."""
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    _set_pose(prim, frame)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    if mass is not None:
        mass_api.CreateMassAttr(float(mass))
    if density is not None:
        mass_api.CreateDensityAttr(float(density))
    return prim


def _joint_frames(
    joint: UsdPhysics.Joint,
    parent: Frame,
    child: Frame,
    anchor: np.ndarray,
    hinge_axis: np.ndarray,
) -> None:
    """Anchor a joint so the *current* link poses are its zero configuration.

    Builds a joint frame whose local +Z is ``hinge_axis`` (hence every joint here
    declares ``physics:axis = "Z"``), then expresses it in both bodies' frames.
    """
    joint_rot = _basis_from_z(hinge_axis)
    joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(c) for c in parent.to_local_point(anchor))))
    joint.CreateLocalRot0Attr(_quat(parent.to_local_rot(joint_rot)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*(float(c) for c in child.to_local_point(anchor))))
    joint.CreateLocalRot1Attr(_quat(child.to_local_rot(joint_rot)))


def _apply_angular_spring(
    joint_prim: Usd.Prim,
    stiffness_per_rad: float,
    damping_per_rad: float,
    armature: float = 0.0,
) -> None:
    """Attach a zero-target angular drive -- i.e. a torsional spring-damper.

    A position drive with ``targetPosition = 0`` and no external command *is* the
    spring: displace the joint and the drive pulls it back, damping bleeding off
    the overshoot. That is the swing-and-return behaviour the displacement task
    needs, and it is why these are position-driven revolute joints rather than
    free (undriven) joints, which would flop, or fixed joints, which would not
    move at all.

    USD angular drives are specified per DEGREE; the cfg is per radian.
    """
    drive = UsdPhysics.DriveAPI.Apply(joint_prim, "angular")
    drive.CreateTypeAttr("force")
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateStiffnessAttr(float(stiffness_per_rad * _RAD_PER_DEG))
    drive.CreateDampingAttr(float(damping_per_rad * _RAD_PER_DEG))

    if armature > 0.0:
        px_joint = PhysxSchema.PhysxJointAPI.Apply(joint_prim)
        # `armature` only exists on newer PhysX schemas; degrade quietly.
        create_armature = getattr(px_joint, "CreateArmatureAttr", None)
        if create_armature is not None:
            create_armature(float(armature))


def _tag_joint(
    joint_prim: Usd.Prim,
    *,
    role: str,
    joint_type: str,
    axis: str,
    stiffness: float,
    damping: float,
    lower_deg: float | None,
    upper_deg: float | None,
) -> None:
    """Per-instance joint metadata, stored consistently on every joint.

    Mirrored into the sidecar ``.meta.json`` so downstream code can read the
    articulation spec without opening the stage.
    """
    data = {
        "role": role,
        "jointType": joint_type,
        "axis": axis,
        "stiffness_nm_per_rad": float(stiffness),
        "damping_nms_per_rad": float(damping),
    }
    # VtDictionary has no null type, so an unlimited joint simply omits the keys
    # rather than storing a placeholder that readers would have to special-case.
    if lower_deg is not None:
        data["lower_deg"] = float(lower_deg)
    if upper_deg is not None:
        data["upper_deg"] = float(upper_deg)
    joint_prim.SetCustomDataByKey("foliage", data)


def _add_revolute(
    stage: Usd.Stage,
    joints_scope: str,
    name: str,
    parent_path: str,
    child_path: str,
    parent_frame: Frame,
    child_frame: Frame,
    anchor: np.ndarray,
    hinge_axis: np.ndarray,
    *,
    role: str,
    stiffness: float,
    damping: float,
    limit_deg: float,
    armature: float = 0.0,
) -> Usd.Prim:
    joint = UsdPhysics.RevoluteJoint.Define(stage, f"{joints_scope}/{name}")
    joint.CreateBody0Rel().SetTargets([Sdf.Path(parent_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(child_path)])
    joint.CreateAxisAttr(UsdGeom.Tokens.z)
    joint.CreateLowerLimitAttr(float(-limit_deg))
    joint.CreateUpperLimitAttr(float(limit_deg))
    _joint_frames(joint, parent_frame, child_frame, anchor, hinge_axis)

    prim = joint.GetPrim()
    _apply_angular_spring(prim, stiffness, damping, armature)
    _tag_joint(
        prim,
        role=role,
        joint_type="revolute",
        axis="Z",
        stiffness=stiffness,
        damping=damping,
        lower_deg=-limit_deg,
        upper_deg=limit_deg,
    )
    return prim


# --------------------------------------------------------------------------- #
# Occlusion scoring
# --------------------------------------------------------------------------- #


def count_leaves_near(leaf_centers: np.ndarray, point: np.ndarray, radius: float) -> int:
    """Leaves whose centroid lies within ``radius`` of ``point`` (no direction).

    The coarse, viewpoint-free proxy the generator reports and the tests assert
    the ``occlusion_bias`` trend on.
    """
    if len(leaf_centers) == 0:
        return 0
    return int(np.count_nonzero(np.linalg.norm(leaf_centers - point, axis=1) <= radius))


def count_occluding_leaves(
    leaf_centers: np.ndarray,
    point: np.ndarray,
    camera_dir: np.ndarray,
    radius: float,
    depth: float,
) -> int:
    """Leaves inside the cylinder from ``point`` toward the camera.

    This is the quantity ``occlusion_bias`` actually biases: a leaf only hides a
    fruit if it sits *between* the fruit and the viewer.
    """
    if len(leaf_centers) == 0:
        return 0
    rel = leaf_centers - point
    along = rel @ camera_dir
    perp = np.linalg.norm(rel - np.outer(along, camera_dir), axis=1)
    return int(np.count_nonzero((along > 0.0) & (along <= depth) & (perp <= radius)))


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


def _grow_branches(
    stage: Usd.Stage,
    links_scope: str,
    joints_scope: str,
    cfg: FoliageGenCfg,
    rng: np.random.Generator,
    trunk: _Branch,
) -> list[_Branch]:
    """Level-1 branches off the trunk, then recursive sub-branch levels."""
    branches: list[_Branch] = []

    # -- level 1: phyllotactic spiral around the trunk, jittered ------------
    lo_h, hi_h = cfg.branch_attach_span
    lo_e, hi_e = cfg.branch_elevation_range_deg
    for i in range(cfg.n_branches):
        height = cfg.trunk_height * float(rng.uniform(lo_h, hi_h))
        az = _GOLDEN_ANGLE * i + float(rng.uniform(-0.25, 0.25))
        elev = math.radians(float(rng.uniform(lo_e, hi_e)))
        direction = np.array(
            [math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)]
        )
        anchor = np.array([cfg.trunk_radius * math.cos(az), cfg.trunk_radius * math.sin(az), height])
        length = float(rng.uniform(*cfg.branch_length_range))
        radius = float(rng.uniform(*cfg.branch_radius_range))
        branches.append(
            _add_branch(
                stage, links_scope, joints_scope, cfg, f"branch_{i}", trunk,
                anchor, direction, length, radius, level=1,
            )
        )

    # -- deeper levels ------------------------------------------------------
    lo_n, hi_n = cfg.sub_branches_per_branch_range
    lo_a, hi_a = cfg.sub_branch_angle_range_deg
    frontier = list(branches)
    for level in range(2, cfg.branch_levels + 1):
        next_frontier: list[_Branch] = []
        for parent in frontier:
            if float(rng.random()) > cfg.sub_branch_prob:
                continue
            for k in range(int(rng.integers(lo_n, hi_n + 1))):
                t = float(rng.uniform(0.45, 0.9))
                anchor = parent.anchor + parent.axis * (t * parent.length)
                # Splay off the parent axis by a random angle about a random roll.
                basis = _basis_from_z(parent.axis, roll=float(rng.uniform(0, 2 * math.pi)))
                splay = math.radians(float(rng.uniform(lo_a, hi_a)))
                direction = _unit(
                    parent.axis * math.cos(splay) + basis[0] * math.sin(splay)
                )
                length = parent.length * cfg.sub_branch_length_ratio * float(rng.uniform(0.85, 1.15))
                radius = parent.radius * 0.7
                child = _add_branch(
                    stage, links_scope, joints_scope, cfg,
                    f"{parent.name}_{k}", parent, anchor, direction, length, radius, level=level,
                )
                branches.append(child)
                next_frontier.append(child)
        frontier = next_frontier

    return branches


def _add_branch(
    stage: Usd.Stage,
    links_scope: str,
    joints_scope: str,
    cfg: FoliageGenCfg,
    name: str,
    parent: _Branch,
    anchor: np.ndarray,
    direction: np.ndarray,
    length: float,
    radius: float,
    level: int,
) -> _Branch:
    direction = _unit(direction)
    rot = _basis_from_z(direction)
    frame = Frame(anchor + direction * (0.5 * length), rot)
    path = f"{links_scope}/{name}"
    _make_link(stage, path, frame, mass=None, density=_WOOD_DENSITY)
    _add_capsule(stage, f"{path}/geom", length, radius, (0.32, 0.24, 0.16))
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f"{path}/geom"))

    # Hinge horizontally-perpendicular to the branch, so it swings in the
    # vertical plane containing itself -- the natural load direction.
    hinge = _unit(np.cross(_UP, direction))
    joint_name = f"trunk_to_{name}" if level == 1 else f"branch_to_{name}"
    _add_revolute(
        stage, joints_scope, joint_name, parent.path, path, parent.frame, frame,
        anchor, hinge,
        role="branch",
        stiffness=cfg.branch_stiffness,
        damping=cfg.branch_damping,
        limit_deg=cfg.branch_limit_deg,
    )
    return _Branch(name, path, frame, direction, length, radius, level, anchor)


def _grow_leaves(
    stage: Usd.Stage,
    links_scope: str,
    joints_scope: str,
    cfg: FoliageGenCfg,
    rng: np.random.Generator,
    branches: list[_Branch],
) -> tuple[list[_Leaf], list[int]]:
    leaves: list[_Leaf] = []
    per_branch: list[int] = []
    lo_n, hi_n = cfg.leaves_per_branch_range
    lo_t, hi_t = cfg.leaf_attach_span
    lo_s, hi_s = cfg.leaf_spread_range_deg

    for branch in branches:
        n_leaves = int(rng.integers(lo_n, hi_n + 1))
        per_branch.append(n_leaves)
        for j in range(n_leaves):
            t = float(rng.uniform(lo_t, hi_t))
            anchor = branch.anchor + branch.axis * (t * branch.length)

            # Long axis: splay off the branch, then sag under its own weight.
            basis = _basis_from_z(branch.axis, roll=float(rng.uniform(0, 2 * math.pi)))
            spread = math.radians(float(rng.uniform(lo_s, hi_s)))
            long_axis = _unit(branch.axis * math.cos(spread) + basis[0] * math.sin(spread))
            long_axis = _unit(long_axis - cfg.leaf_droop * _UP)

            length = float(rng.uniform(*cfg.leaf_length_range))
            width = length * cfg.leaf_width_ratio

            # Roll the blade about its own long axis so a cluster does not present
            # one uniform hinge direction -- a single revolute per leaf only
            # deflects within its own plane, so varied rolls are what make a
            # cluster yield to a push from any approach angle.
            blade = _basis_from_z(long_axis, roll=float(rng.uniform(0, 2 * math.pi)))
            # `blade` rows are (x, y, long_axis), right-handed. The leaf frame wants
            # long_axis as its X, so take the CYCLIC rotation (z, x, y) -- reordering
            # any other way yields a left-handed (reflected) basis, which is not a
            # rotation and which Gf.ExtractRotation silently turns into garbage.
            width_axis, normal = blade[0], blade[1]
            rot = np.array([long_axis, width_axis, normal])

            center = anchor + long_axis * (0.5 * length)
            name = f"leaf_{branch.name}_{j}"
            path = f"{links_scope}/{name}"
            _make_link(stage, path, Frame(center, rot), mass=cfg.leaf_mass, density=None)
            _add_leaf_geom(stage, path, length, width, cfg)

            # Hinge about the blade's width axis -> the tip swings along the blade
            # normal, i.e. the leaf flaps face-first out of the way.
            _add_revolute(
                stage, joints_scope, f"petiole_{branch.name}_{j}",
                branch.path, path, branch.frame, Frame(center, rot),
                anchor, width_axis,
                role="petiole",
                stiffness=cfg.petiole_stiffness,
                damping=cfg.petiole_damping,
                limit_deg=cfg.petiole_limit_deg,
                armature=cfg.petiole_armature,
            )
            leaves.append(_Leaf(name, center, length, width))

    return leaves, per_branch


def _place_fruit(
    stage: Usd.Stage,
    links_scope: str,
    joints_scope: str,
    cfg: FoliageGenCfg,
    rng: np.random.Generator,
    branches: list[_Branch],
    leaves: list[_Leaf],
) -> list[FruitSlotInfo]:
    """Pick fruit anchors, biased toward positions screened by leaves.

    Fruit attaches with a FIXED joint: the task is *exposing* the fruit, not
    detaching it, so there are deliberately no break thresholds here.
    """
    leaf_centers = np.array([leaf.center for leaf in leaves]) if leaves else np.zeros((0, 3))
    cam = _unit(np.array(cfg.camera_dir, dtype=float))

    # -- candidate anchors along every branch -------------------------------
    candidates: list[tuple[_Branch, np.ndarray, float]] = []
    for branch in branches:
        for _ in range(cfg.fruit_candidates_per_branch):
            t = float(rng.uniform(0.3, 0.95))
            radius = float(rng.uniform(*cfg.fruit_radius_range))
            # Fruit hangs just below the branch it grows on.
            pos = branch.anchor + branch.axis * (t * branch.length) - _UP * (radius + branch.radius)
            candidates.append((branch, pos, radius))

    if not candidates:
        return []

    scores = np.array(
        [
            count_occluding_leaves(leaf_centers, pos, cam, cfg.occlusion_radius, cfg.occlusion_depth)
            for _, pos, _ in candidates
        ],
        dtype=float,
    )

    # Softmax over occlusion z-scores. beta=0 (occlusion_bias=0) is a uniform
    # draw; beta grows linearly with the bias, concentrating the draw on the
    # best-screened candidates. Purely a sampling weight -- no physical effect.
    std = float(scores.std())
    z = (scores - scores.mean()) / std if std > _EPS else np.zeros_like(scores)
    weights = np.exp(np.clip(cfg.occlusion_bias * 4.0 * z, -50.0, 50.0))

    chosen: list[int] = []
    chosen_pos: list[np.ndarray] = []
    remaining = weights.copy()
    # Spread fruit out: reject anything too close to an already-placed slot, and
    # relax the constraint if that leaves nothing selectable.
    for min_sep in (cfg.min_fruit_separation, 0.0):
        while len(chosen) < cfg.n_fruit_slots:
            total = float(remaining.sum())
            if total <= _EPS:
                break
            idx = int(rng.choice(len(candidates), p=remaining / total))
            remaining[idx] = 0.0
            pos = candidates[idx][1]
            if min_sep > 0.0 and any(
                float(np.linalg.norm(pos - prev)) < min_sep for prev in chosen_pos
            ):
                continue
            chosen.append(idx)
            chosen_pos.append(pos)
        if len(chosen) >= cfg.n_fruit_slots:
            break
        remaining = np.where(weights > 0, weights, 0.0)
        remaining[chosen] = 0.0

    slots: list[FruitSlotInfo] = []
    for k, idx in enumerate(chosen):
        branch, pos, radius = candidates[idx]
        name = f"fruit_{k}"
        path = f"{links_scope}/{name}"
        frame = Frame(pos, np.eye(3))
        _make_link(stage, path, frame, mass=None, density=_FRUIT_DENSITY)
        sphere = UsdGeom.Sphere.Define(stage, f"{path}/geom")
        sphere.CreateRadiusAttr(radius)
        sphere.CreateExtentAttr(
            Vt.Vec3fArray([Gf.Vec3f(-radius, -radius, -radius), Gf.Vec3f(radius, radius, radius)])
        )
        sphere.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.72, 0.13, 0.11)]))
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())

        joint = UsdPhysics.FixedJoint.Define(stage, f"{joints_scope}/fruit_fix_{k}")
        joint.CreateBody0Rel().SetTargets([Sdf.Path(branch.path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(path)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(c) for c in branch.frame.to_local_point(pos))))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        _tag_joint(
            joint.GetPrim(), role="fruit", joint_type="fixed", axis="none",
            stiffness=0.0, damping=0.0, lower_deg=None, upper_deg=None,
        )

        slots.append(
            FruitSlotInfo(
                name=name,
                parent_link=branch.name,
                position=tuple(float(c) for c in pos),
                radius=radius,
                occluding_leaves=count_occluding_leaves(
                    leaf_centers, pos, cam, cfg.occlusion_radius, cfg.occlusion_depth
                ),
                leaves_within_radius=count_leaves_near(leaf_centers, pos, cfg.occlusion_radius),
            )
        )
    return slots


def build_foliage_usd(cfg: FoliageGenCfg, output_path: str) -> FoliageBuildInfo:
    """Generate one articulated plant and write it to ``output_path``.

    Args:
        cfg: generation parameters. ``cfg.seed`` fully determines the result.
        output_path: ``.usd`` / ``.usda`` destination. Parent dirs are created.
            A sidecar ``<stem>.meta.json`` is written alongside it.

    Returns:
        A :class:`FoliageBuildInfo` describing what was generated.
    """
    cfg.validate()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    # CreateNew refuses to clobber, and regeneration-in-place is the normal
    # workflow here, so drop any previous instance first.
    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root_path = "/Foliage"
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    stage.SetDefaultPrim(root)

    # Articulation root on the top prim, matching how DUAL_PIPER_CFG configures
    # its root via ArticulationRootPropertiesCfg. Self-collisions OFF: with
    # 50-200 leaf links packed into a canopy, self-collision is the dominant
    # cost and makes the compliant leaves jitter at rest.
    UsdPhysics.ArticulationRootAPI.Apply(root)
    px_art = PhysxSchema.PhysxArticulationAPI.Apply(root)
    px_art.CreateEnabledSelfCollisionsAttr(False)
    px_art.CreateSolverPositionIterationCountAttr(cfg.solver_position_iterations)
    px_art.CreateSolverVelocityIterationCountAttr(cfg.solver_velocity_iterations)

    links_scope, joints_scope = f"{root_path}/Links", f"{root_path}/Joints"
    UsdGeom.Scope.Define(stage, links_scope)
    UsdGeom.Scope.Define(stage, joints_scope)

    # -- trunk (fixed base) -------------------------------------------------
    trunk_frame = Frame(np.array([0.0, 0.0, 0.5 * cfg.trunk_height]), np.eye(3))
    trunk_path = f"{links_scope}/trunk"
    _make_link(stage, trunk_path, trunk_frame, mass=None, density=_WOOD_DENSITY)
    _add_capsule(stage, f"{trunk_path}/geom", cfg.trunk_height, cfg.trunk_radius, (0.30, 0.22, 0.15))
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f"{trunk_path}/geom"))

    base = UsdPhysics.FixedJoint.Define(stage, f"{joints_scope}/world_to_trunk")
    base.CreateBody1Rel().SetTargets([Sdf.Path(trunk_path)])
    base.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    base.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, float(-0.5 * cfg.trunk_height)))
    _tag_joint(
        base.GetPrim(), role="base", joint_type="fixed", axis="none",
        stiffness=0.0, damping=0.0, lower_deg=None, upper_deg=None,
    )

    trunk = _Branch("trunk", trunk_path, trunk_frame, _UP.copy(), cfg.trunk_height,
                    cfg.trunk_radius, 0, np.zeros(3))

    # -- grow ---------------------------------------------------------------
    branches = _grow_branches(stage, links_scope, joints_scope, cfg, rng, trunk)
    leaves, per_branch = _grow_leaves(stage, links_scope, joints_scope, cfg, rng, branches)
    fruit_slots = _place_fruit(stage, links_scope, joints_scope, cfg, rng, branches, leaves)

    stage.GetRootLayer().Save()

    # -- report -------------------------------------------------------------
    branch_lengths = [b.length for b in branches]
    leaf_lengths = [leaf.length for leaf in leaves]
    leaf_widths = [leaf.width for leaf in leaves]
    n_level1 = sum(1 for b in branches if b.level == 1)
    n_links = 1 + len(branches) + len(leaves) + len(fruit_slots)
    n_joints = 1 + len(branches) + len(leaves) + len(fruit_slots)

    info = FoliageBuildInfo(
        usd_path=str(out.resolve()),
        seed=cfg.seed,
        n_links=n_links,
        n_joints=n_joints,
        n_branch_links=len(branches),
        n_level1_branches=n_level1,
        n_sub_branches=len(branches) - n_level1,
        n_leaves=len(leaves),
        leaves_per_branch=per_branch,
        branch_records=[
            {"name": b.name, "level": b.level, "length": b.length, "radius": b.radius}
            for b in branches
        ],
        branch_length_range_used=(min(branch_lengths), max(branch_lengths)) if branch_lengths else (0.0, 0.0),
        leaf_length_range_used=(min(leaf_lengths), max(leaf_lengths)) if leaf_lengths else (0.0, 0.0),
        leaf_width_range_used=(min(leaf_widths), max(leaf_widths)) if leaf_widths else (0.0, 0.0),
        fruit_slots=fruit_slots,
        mean_occluding_leaves=(
            float(np.mean([f.occluding_leaves for f in fruit_slots])) if fruit_slots else 0.0
        ),
        branch_joint_stiffness=cfg.branch_stiffness,
        branch_joint_damping=cfg.branch_damping,
        petiole_joint_stiffness=cfg.petiole_stiffness,
        petiole_joint_damping=cfg.petiole_damping,
        cfg=asdict(cfg),
    )
    out.with_suffix(".meta.json").write_text(json.dumps(info.to_dict(), indent=2, sort_keys=True))
    return info
