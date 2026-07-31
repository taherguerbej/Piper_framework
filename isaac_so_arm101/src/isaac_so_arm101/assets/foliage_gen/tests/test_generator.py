"""Tests for the procedural foliage generator.

These run against raw USD with no Isaac Sim / Kit app, so the whole file is
sub-second. Importing ``generator`` bootstraps the USD bindings, which may
re-execute the interpreter once -- run via::

    uv run python -m pytest src/isaac_so_arm101/assets/foliage_gen/tests -q
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

# Imported first: this bootstraps the USD bindings (see usd_env), so it must
# precede the `pxr` import below.
from isaac_so_arm101.assets.foliage_gen.generator import (
    FoliageGenCfg,
    build_foliage_usd,
    count_leaves_near,
)

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402

ROOT = "/Foliage"
LINKS = f"{ROOT}/Links"
JOINTS = f"{ROOT}/Joints"


# --------------------------------------------------------------------------- #
# Helpers / fixtures
# --------------------------------------------------------------------------- #


def _build(tmp_path, name="foliage.usda", **overrides):
    cfg = FoliageGenCfg(**overrides)
    info = build_foliage_usd(cfg, str(tmp_path / name))
    return cfg, info


def _open(info) -> Usd.Stage:
    stage = Usd.Stage.Open(info.usd_path)
    assert stage is not None, f"USD failed to open: {info.usd_path}"
    return stage


def _link_prims(stage) -> dict[str, Usd.Prim]:
    scope = stage.GetPrimAtPath(LINKS)
    return {p.GetName(): p for p in scope.GetChildren()}


def _joint_prims(stage) -> dict[str, Usd.Prim]:
    scope = stage.GetPrimAtPath(JOINTS)
    return {p.GetName(): p for p in scope.GetChildren()}


def _rel_target(prim, name) -> str | None:
    rel = prim.GetRelationship(name)
    targets = rel.GetTargets() if rel else []
    return str(targets[0]) if targets else None


@pytest.fixture(scope="module")
def default_build(tmp_path_factory):
    """One default-cfg instance shared by the read-only structural tests."""
    tmp = tmp_path_factory.mktemp("foliage_default")
    return _build(tmp)


# --------------------------------------------------------------------------- #
# 1. Valid USD
# --------------------------------------------------------------------------- #


def test_usd_is_valid_and_opens(default_build):
    _, info = default_build
    stage = _open(info)

    root = stage.GetDefaultPrim()
    assert root.GetPath() == ROOT
    assert root.HasAPI(UsdPhysics.ArticulationRootAPI), "root must be an articulation root"
    assert root.HasAPI(PhysxSchema.PhysxArticulationAPI)
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(1.0)


def test_sidecar_metadata_matches_build_info(default_build):
    _, info = default_build
    meta = json.loads(Path(info.usd_path).with_suffix(".meta.json").read_text())
    assert meta["n_leaves"] == info.n_leaves
    assert meta["seed"] == info.seed
    assert len(meta["fruit_slots"]) == len(info.fruit_slots)


# --------------------------------------------------------------------------- #
# 2. Counts within cfg ranges
# --------------------------------------------------------------------------- #


def test_level1_branch_count_matches_cfg(default_build):
    cfg, info = default_build
    assert info.n_level1_branches == cfg.n_branches


def test_leaves_per_branch_within_cfg_range(default_build):
    cfg, info = default_build
    lo, hi = cfg.leaves_per_branch_range
    assert info.leaves_per_branch, "no branches produced leaves"
    assert all(lo <= n <= hi for n in info.leaves_per_branch), info.leaves_per_branch
    assert info.n_leaves == sum(info.leaves_per_branch)


def test_level1_branch_lengths_within_cfg_range(default_build):
    cfg, info = default_build
    lo, hi = cfg.branch_length_range
    # Only level-1 branches are drawn from the cfg range; sub-branches are scaled
    # off their parent and are legitimately shorter.
    level1 = [b["length"] for b in info.branch_records if b["level"] == 1]
    assert len(level1) == cfg.n_branches
    assert all(lo <= length <= hi for length in level1), level1


def test_leaf_dimensions_within_cfg_range(default_build):
    cfg, info = default_build
    lo, hi = cfg.leaf_length_range
    used_lo, used_hi = info.leaf_length_range_used
    assert lo <= used_lo <= used_hi <= hi
    w_lo, w_hi = info.leaf_width_range_used
    assert w_lo == pytest.approx(used_lo * cfg.leaf_width_ratio)
    assert w_hi == pytest.approx(used_hi * cfg.leaf_width_ratio)


def test_branch_levels_respected(default_build):
    cfg, info = default_build
    levels = {b["level"] for b in info.branch_records}
    assert max(levels) <= cfg.branch_levels
    assert 2 in levels, "branch_levels=2 should have produced sub-branches"


def test_single_level_cfg_produces_no_sub_branches(tmp_path):
    _, info = _build(tmp_path, branch_levels=1)
    assert info.n_sub_branches == 0
    assert {b["level"] for b in info.branch_records} == {1}


# --------------------------------------------------------------------------- #
# 3. Every leaf and branch is a jointed articulation link, not a static Xform
# --------------------------------------------------------------------------- #


def test_every_branch_and_leaf_is_a_rigid_body(default_build):
    _, info = default_build
    stage = _open(info)
    links = _link_prims(stage)
    assert len(links) == info.n_links
    for name, prim in links.items():
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI), f"{name} is a static Xform, not a rigid body"


def test_every_branch_and_leaf_has_a_revolute_joint(default_build):
    _, info = default_build
    stage = _open(info)
    links, joints = _link_prims(stage), _joint_prims(stage)

    # Every link except the trunk must be the child (body1) of exactly one joint.
    driven: dict[str, str] = {}
    for jname, jprim in joints.items():
        child = _rel_target(jprim, "physics:body1")
        assert child is not None, f"joint {jname} has no body1"
        child_name = child.rsplit("/", 1)[-1]
        assert child_name not in driven, f"{child_name} is driven by two joints"
        driven[child_name] = jname

    for name in links:
        if name == "trunk":
            assert driven[name] == "world_to_trunk"
            continue
        assert name in driven, f"{name} has no joint -- it would be a free/static body"

    # Branches and leaves specifically must be REVOLUTE (they have to swing).
    for name, jname in driven.items():
        if name.startswith(("branch_", "leaf_")):
            assert joints[jname].IsA(UsdPhysics.RevoluteJoint), (
                f"{name} is joined by {joints[jname].GetTypeName()}, expected a revolute joint"
            )


def test_branch_and_petiole_joints_have_spring_drives(default_build):
    cfg, info = default_build
    stage = _open(info)
    rad_per_deg = math.pi / 180.0

    n_petiole = n_branch = 0
    for jname, jprim in _joint_prims(stage).items():
        if not jprim.IsA(UsdPhysics.RevoluteJoint):
            continue
        assert jprim.HasAPI(UsdPhysics.DriveAPI, "angular"), f"{jname} has no angular drive"
        drive = UsdPhysics.DriveAPI(jprim, "angular")
        # targetPosition 0 is what makes the drive a return-to-rest spring.
        assert drive.GetTargetPositionAttr().Get() == pytest.approx(0.0)
        stiffness = drive.GetStiffnessAttr().Get()
        expected = cfg.petiole_stiffness if jname.startswith("petiole") else cfg.branch_stiffness
        # USD authors angular drives per DEGREE; the cfg is per radian.
        assert stiffness == pytest.approx(expected * rad_per_deg, rel=1e-4)
        n_petiole += jname.startswith("petiole")
        n_branch += jname.startswith(("trunk_to_", "branch_to_"))

    assert n_petiole == info.n_leaves
    assert n_branch == info.n_branch_links


def test_petioles_are_weaker_than_branches(default_build):
    """The core mechanic: leaves must displace far more easily than branches."""
    cfg, info = default_build
    stage = _open(info)
    joints = _joint_prims(stage)
    petiole = UsdPhysics.DriveAPI(joints["petiole_branch_0_0"], "angular").GetStiffnessAttr().Get()
    branch = UsdPhysics.DriveAPI(joints["trunk_to_branch_0"], "angular").GetStiffnessAttr().Get()
    assert petiole < branch
    assert branch / petiole > 10.0, "petiole should be at least an order of magnitude softer"
    assert cfg.petiole_limit_deg > cfg.branch_limit_deg, "leaves need more travel than branches"


def test_joint_zero_configuration_is_geometrically_consistent(default_build):
    """The two joint frames must coincide in world space at the authored pose.

    If they disagree, PhysX yanks the plant into a different shape on the first
    step -- the asset would look right in the stage and be wrong in sim.
    """
    _, info = default_build
    stage = _open(info)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    for jname, jprim in _joint_prims(stage).items():
        if not jprim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.Joint(jprim)
        parent = stage.GetPrimAtPath(_rel_target(jprim, "physics:body0"))
        child = stage.GetPrimAtPath(_rel_target(jprim, "physics:body1"))

        def world_anchor(body, pos_attr, rot_attr):
            xf = cache.GetLocalToWorldTransform(body)
            local = joint.GetPrim().GetAttribute(pos_attr).Get()
            quat = joint.GetPrim().GetAttribute(rot_attr).Get()
            pos = xf.Transform(Gf.Vec3d(local[0], local[1], local[2]))
            # Hinge axis is the joint frame's local +Z, rotated into world.
            axis = Gf.Rotation(Gf.Quatd(quat)).TransformDir(Gf.Vec3d(0, 0, 1))
            axis = xf.ExtractRotation().TransformDir(axis)
            return np.array([pos[0], pos[1], pos[2]]), np.array([axis[0], axis[1], axis[2]])

        p0, a0 = world_anchor(parent, "physics:localPos0", "physics:localRot0")
        p1, a1 = world_anchor(child, "physics:localPos1", "physics:localRot1")
        assert np.allclose(p0, p1, atol=1e-5), f"{jname}: anchors disagree {p0} vs {p1}"
        assert np.allclose(a0, a1, atol=1e-5), f"{jname}: hinge axes disagree {a0} vs {a1}"


def test_leaf_links_carry_explicit_mass_and_collision(default_build):
    cfg, info = default_build
    stage = _open(info)
    leaves = [p for n, p in _link_prims(stage).items() if n.startswith("leaf_")]
    assert len(leaves) == info.n_leaves
    for prim in leaves:
        mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
        assert mass == pytest.approx(cfg.leaf_mass)
        collision = stage.GetPrimAtPath(f"{prim.GetPath()}/collision")
        assert collision.IsValid() and collision.HasAPI(UsdPhysics.CollisionAPI)
        # The visual blade must NOT also collide, or every leaf gets two shapes.
        visual = stage.GetPrimAtPath(f"{prim.GetPath()}/visual")
        assert visual.IsValid() and not visual.HasAPI(UsdPhysics.CollisionAPI)


# --------------------------------------------------------------------------- #
# 4. Determinism
# --------------------------------------------------------------------------- #


def _topology(info) -> dict:
    return {
        "links": info.n_links,
        "joints": info.n_joints,
        "leaves_per_branch": info.leaves_per_branch,
        "branches": [(b["name"], b["level"], round(b["length"], 9)) for b in info.branch_records],
        "fruit": [(f.name, f.parent_link, tuple(round(c, 9) for c in f.position)) for f in info.fruit_slots],
    }


def test_same_seed_gives_identical_topology(tmp_path):
    _, a = _build(tmp_path, name="a.usda", seed=7)
    _, b = _build(tmp_path, name="b.usda", seed=7)
    assert _topology(a) == _topology(b)


def test_same_seed_gives_byte_identical_usd(tmp_path):
    _, a = _build(tmp_path, name="a.usda", seed=7)
    _, b = _build(tmp_path, name="b.usda", seed=7)
    assert Path(a.usd_path).read_bytes() == Path(b.usd_path).read_bytes()


def test_different_seeds_give_different_topology(tmp_path):
    _, a = _build(tmp_path, name="a.usda", seed=1)
    _, b = _build(tmp_path, name="b.usda", seed=2)
    assert _topology(a) != _topology(b)


# --------------------------------------------------------------------------- #
# 5. leaf_length_range drives real mesh dimensions
# --------------------------------------------------------------------------- #


def _leaf_mesh_spans(info) -> list[tuple[float, float]]:
    """(length along +X, width along +Y) of every leaf blade, read from the USD."""
    stage = _open(info)
    spans = []
    for name, prim in _link_prims(stage).items():
        if not name.startswith("leaf_"):
            continue
        pts = np.array(UsdGeom.Mesh(stage.GetPrimAtPath(f"{prim.GetPath()}/visual")).GetPointsAttr().Get())
        spans.append((float(pts[:, 0].ptp()), float(pts[:, 1].ptp())))
    return spans


def test_leaf_length_range_changes_mesh_dimensions(tmp_path):
    small_range, large_range = (0.02, 0.03), (0.10, 0.14)
    _, small = _build(tmp_path, name="small.usda", seed=3, leaf_length_range=small_range)
    _, large = _build(tmp_path, name="large.usda", seed=3, leaf_length_range=large_range)

    small_spans, large_spans = _leaf_mesh_spans(small), _leaf_mesh_spans(large)
    assert small_spans and large_spans

    # Every generated blade must actually measure within its requested range...
    for length, _ in small_spans:
        assert small_range[0] <= length <= small_range[1] + 1e-6
    for length, _ in large_spans:
        assert large_range[0] <= length <= large_range[1] + 1e-6

    # ...and the two populations must be cleanly separated, not merely different.
    assert max(length for length, _ in small_spans) < min(length for length, _ in large_spans)


def test_leaf_width_ratio_changes_mesh_dimensions(tmp_path):
    narrow_ratio, wide_ratio = 0.25, 0.8
    _, narrow = _build(tmp_path, name="narrow.usda", seed=3, leaf_width_ratio=narrow_ratio)
    _, wide = _build(tmp_path, name="wide.usda", seed=3, leaf_width_ratio=wide_ratio)
    # Same seed -> same leaf lengths, so widths scale purely with the ratio.
    for (n_len, n_w), (w_len, w_w) in zip(_leaf_mesh_spans(narrow), _leaf_mesh_spans(wide), strict=True):
        assert n_len == pytest.approx(w_len)
        assert w_w > n_w
        assert w_w / n_w == pytest.approx(wide_ratio / narrow_ratio, rel=1e-3)


def test_leaf_collision_proxy_tracks_leaf_size(tmp_path):
    """The box proxy must resize with the blade, or physics stops matching visuals."""
    _, info = _build(tmp_path, seed=3, leaf_length_range=(0.10, 0.14))
    stage = _open(info)
    for name, prim in _link_prims(stage).items():
        if not name.startswith("leaf_"):
            continue
        pts = np.array(UsdGeom.Mesh(stage.GetPrimAtPath(f"{prim.GetPath()}/visual")).GetPointsAttr().Get())
        scale = UsdGeom.Xformable(stage.GetPrimAtPath(f"{prim.GetPath()}/collision")).GetOrderedXformOps()[0].Get()
        # Cube size=2 spans [-1,1], so its half-extent equals the scale component.
        assert scale[0] == pytest.approx(0.5 * float(pts[:, 0].ptp()), rel=1e-4)


# --------------------------------------------------------------------------- #
# 6. Fruit slots
# --------------------------------------------------------------------------- #


def test_fruit_slots_are_separate_rigid_bodies_on_fixed_joints(default_build):
    cfg, info = default_build
    stage = _open(info)
    links, joints = _link_prims(stage), _joint_prims(stage)

    assert len(info.fruit_slots) == cfg.n_fruit_slots
    lo_r, hi_r = cfg.fruit_radius_range

    for k, slot in enumerate(info.fruit_slots):
        prim = links[slot.name]
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI), "fruit must be its own rigid body"
        geom = stage.GetPrimAtPath(f"{prim.GetPath()}/geom")
        assert geom.IsA(UsdGeom.Sphere) and geom.HasAPI(UsdPhysics.CollisionAPI)
        assert lo_r <= UsdGeom.Sphere(geom).GetRadiusAttr().Get() <= hi_r

        joint = joints[f"fruit_fix_{k}"]
        # FIXED, deliberately: the task is exposing the fruit, not detaching it.
        assert joint.IsA(UsdPhysics.FixedJoint)
        assert not joint.HasAPI(UsdPhysics.DriveAPI, "angular")
        assert _rel_target(joint, "physics:body1") == str(prim.GetPath())
        assert _rel_target(joint, "physics:body0").endswith(slot.parent_link)


def test_fruit_slots_are_spread_apart(default_build):
    cfg, info = default_build
    positions = [np.array(f.position) for f in info.fruit_slots]
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            assert np.linalg.norm(positions[i] - positions[j]) >= cfg.min_fruit_separation - 1e-9


def test_occlusion_bias_increases_leaf_screening(tmp_path):
    """Higher occlusion_bias must place fruit behind more leaves, on average.

    Coarse geometric check across a fixed set of seeds, exactly as specified:
    count leaf bodies near each fruit slot and compare the means. Both the
    viewpoint-aware occluder count (what the sampler biases) and the
    direction-agnostic nearby count (the blunt proxy) must rise.
    """
    seeds = range(12)

    def means(bias):
        near, occluders = [], []
        for seed in seeds:
            _, info = _build(tmp_path, name=f"b{bias}_{seed}.usda", seed=seed, occlusion_bias=bias)
            near += [f.leaves_within_radius for f in info.fruit_slots]
            occluders += [f.occluding_leaves for f in info.fruit_slots]
        return float(np.mean(near)), float(np.mean(occluders))

    unbiased_near, unbiased_occ = means(0.0)
    biased_near, biased_occ = means(0.8)

    assert biased_occ > unbiased_occ * 1.5, (
        f"occlusion_bias barely moved the occluder count: {unbiased_occ:.2f} -> {biased_occ:.2f}"
    )
    assert biased_near > unbiased_near * 1.15, (
        f"occlusion_bias barely moved nearby-leaf count: {unbiased_near:.2f} -> {biased_near:.2f}"
    )


def test_count_leaves_near_matches_reported_slot_counts(default_build):
    """The reported proxy is reproducible from the USD, not just bookkeeping."""
    cfg, info = default_build
    stage = _open(info)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    centers = np.array(
        [
            [t[0], t[1], t[2]]
            for n, p in _link_prims(stage).items()
            if n.startswith("leaf_")
            for t in [cache.GetLocalToWorldTransform(p).ExtractTranslation()]
        ]
    )
    for slot in info.fruit_slots:
        recomputed = count_leaves_near(centers, np.array(slot.position), cfg.occlusion_radius)
        assert recomputed == slot.leaves_within_radius


# --------------------------------------------------------------------------- #
# 7. Config validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"branch_levels": 0}, "branch_levels"),
        ({"n_branches": 0}, "n_branches"),
        ({"occlusion_bias": 1.5}, "occlusion_bias"),
        ({"leaf_length_range": (0.08, 0.04)}, "leaf_length_range"),
        ({"leaves_per_branch_range": (9, 4)}, "leaves_per_branch_range"),
        ({"leaf_mass": 0.0}, "leaf_mass"),
        ({"petiole_stiffness": 5.0}, "petiole_stiffness"),
    ],
)
def test_invalid_cfg_is_rejected(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        _build(tmp_path, **overrides)


def test_regeneration_overwrites_in_place(tmp_path):
    """Regenerating to the same path is the normal workflow and must not fail."""
    _, first = _build(tmp_path, name="x.usda", seed=1)
    _, second = _build(tmp_path, name="x.usda", seed=2)
    assert first.usd_path == second.usd_path
    assert _open(second) is not None
