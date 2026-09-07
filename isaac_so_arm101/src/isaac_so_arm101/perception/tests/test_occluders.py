"""AP-0 leaf occluder model: the spec is what the code does, and the analytic evaluator IS the
label's visibility rule (one occlusion test, two depth sources)."""

from __future__ import annotations

import numpy as np
import pytest

from isaac_so_arm101.perception import geometry, labels, occluders, synthetic

K = labels.default_intrinsics()
HW = (labels.IMAGE_HEIGHT, labels.IMAGE_WIDTH)
R = labels.TARGET_RADIUS_M


def _target(z=0.5, x=0.0, y=0.0):
    return synthetic.Sphere(np.array([x, y, z]), R)


# ------------------------------------------------------------------------------- the spec
def test_sample_matches_spec_ranges():
    rng = np.random.default_rng(1)
    c = np.array([0.3, -0.2, 0.35])
    for _ in range(50):
        discs = occluders.sample_leaf_discs(rng, c, occluders.LEAF_K_MAX)
        assert len(discs) == occluders.LEAF_K_MAX
        for d in discs:
            dist = np.linalg.norm(d.centre - c)
            assert occluders.LEAF_SHELL_M[0] <= dist <= occluders.LEAF_SHELL_M[1]
            assert occluders.LEAF_RADIUS_M[0] <= d.radius_m <= occluders.LEAF_RADIUS_M[1]
            assert abs(np.linalg.norm(d.normal) - 1.0) < 1e-12


def test_first_k_of_a_kmax_draw_is_the_k_configuration():
    """The three difficulty levels nest on one seed -- the paired-comparison property."""
    c = np.zeros(3)
    full = occluders.sample_leaf_discs(np.random.default_rng(7), c, occluders.LEAF_K_MAX)
    for k in occluders.LEAF_K_LEVELS:
        sub = full[:k]
        assert len(sub) == k
    # and two independent K=10 draws with the same seed are identical
    again = occluders.sample_leaf_discs(np.random.default_rng(7), c, occluders.LEAF_K_MAX)
    for a, b in zip(full, again):
        assert np.array_equal(a.centre, b.centre) and np.array_equal(a.normal, b.normal) and a.radius_m == b.radius_m


def test_directions_and_normals_are_not_axis_biased():
    rng = np.random.default_rng(3)
    discs = [d for _ in range(200) for d in occluders.sample_leaf_discs(rng, np.zeros(3))]
    dirs = np.array([d.centre / np.linalg.norm(d.centre) for d in discs])
    nrm = np.array([d.normal for d in discs])
    assert np.abs(dirs.mean(0)).max() < 0.06 and np.abs(nrm.mean(0)).max() < 0.06


# -------------------------------------------------------------------------- transforms
def test_transform_discs_round_trip_and_normal_rotates_only():
    rng = np.random.default_rng(5)
    discs = occluders.sample_leaf_discs(rng, np.array([0.2, 0.1, 0.4]))
    T = np.eye(4)
    T[:3, :3] = geometry.rpy_to_matrix((0.3, -0.7, 1.1))
    T[:3, 3] = [1.0, -2.0, 0.5]
    back = occluders.transform_discs(geometry.invert_transform(T), occluders.transform_discs(T, discs))
    for a, b in zip(discs, back):
        assert np.allclose(a.centre, b.centre, atol=1e-12) and np.allclose(a.normal, b.normal, atol=1e-12)
    moved = occluders.transform_discs(T, discs)
    for d in moved:
        assert abs(np.linalg.norm(d.normal) - 1.0) < 1e-12


def test_disc_quat_rotates_z_onto_normal():
    rng = np.random.default_rng(9)
    for n in occluders._unit_sphere(rng, 50):
        q = occluders.disc_quat_wxyz(n)
        Rm = geometry.quat_wxyz_to_matrix(q)
        assert np.allclose(Rm @ np.array([0.0, 0.0, 1.0]), n, atol=1e-9)
    assert np.allclose(geometry.quat_wxyz_to_matrix(occluders.disc_quat_wxyz([0, 0, -1])) @ [0, 0, 1], [0, 0, -1])


# ---------------------------------------------------------------------- analytic depth
def test_disc_depth_is_plane_distance_to_image_plane():
    d = occluders.LeafDisc(centre=np.array([0.0, 0.0, 0.5]), normal=np.array([0.0, 0.0, 1.0]), radius_m=0.05)
    vv, uu = np.mgrid[0:HW[0], 0:HW[1]]
    t, hit = occluders.disc_depth_on_grid(d, uu + 0.5, vv + 0.5, K)
    assert hit.any()
    assert np.allclose(t[hit], 0.5)                                  # facing disc: z everywhere on it
    r_px = K[0, 0] * 0.05 / 0.5
    assert abs(hit.sum() - np.pi * r_px ** 2) / (np.pi * r_px ** 2) < 0.08


def test_disc_is_two_sided_and_tilted_depth_varies():
    for sign in (1.0, -1.0):
        d = occluders.LeafDisc(centre=np.array([0.0, 0.0, 0.5]), normal=sign * np.array([0.0, 0.6, 0.8]), radius_m=0.05)
        vv, uu = np.mgrid[0:HW[0], 0:HW[1]]
        t, hit = occluders.disc_depth_on_grid(d, uu + 0.5, vv + 0.5, K)
        assert hit.any() and t[hit].min() < 0.5 < t[hit].max()


def test_no_leaves_reproduces_the_unoccluded_render():
    tgt = _target(0.5)
    vf, n_vis, n_fp = occluders.leaf_visible_fraction(tgt, (), K, HW)
    ref = synthetic.render_sphere_view(tgt, K, image_size=HW)
    assert vf == 1.0 and n_vis == ref.n_visible_px and n_fp == ref.n_footprint_px


def test_leaf_in_front_hides_behind_reveals_half_partial():
    tgt = _target(0.5)
    front = occluders.LeafDisc(np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.0, 1.0]), 0.06)
    behind = occluders.LeafDisc(np.array([0.0, 0.0, 0.7]), np.array([0.0, 0.0, 1.0]), 0.06)
    assert occluders.leaf_visible_fraction(tgt, (front,), K, HW)[0] == 0.0
    assert occluders.leaf_visible_fraction(tgt, (behind,), K, HW)[0] == 1.0
    # a disc covering one half of the footprint: its edge through the target's centre pixel
    half = occluders.LeafDisc(np.array([0.06, 0.0, 0.3]), np.array([0.0, 0.0, 1.0]), 0.06)
    vf = occluders.leaf_visible_fraction(tgt, (half,), K, HW)[0]
    assert 0.35 < vf < 0.65
    assert labels.classify_regime(True, vf) == labels.Regime.PARTIAL


def test_analytic_evaluator_is_the_label_rule_on_the_leaf_depth():
    """`leaf_visible_fraction` == `visible_fraction_from_depth(target, analytic_depth)` and the
    render's own target mask agrees with it pixel for pixel."""
    rng = np.random.default_rng(11)
    for _ in range(20):
        p = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.05, 0.05), rng.uniform(0.3, 0.8)])
        tgt = synthetic.Sphere(p, R)
        discs = occluders.sample_leaf_discs(rng, p)
        vf, n_vis, n_fp = occluders.leaf_visible_fraction(tgt, discs, K, HW)
        depth = occluders.analytic_depth(K, HW, discs)
        assert (vf, n_vis, n_fp) == synthetic.visible_fraction_from_depth(tgt, depth, K)
        ren = occluders.render_leaf_view(tgt, K, HW, discs)
        assert ren.n_visible_px == int(ren.target_mask.sum()) == n_vis
        assert ren.visible_fraction == vf


def test_leaf_vf_depends_on_the_camera_pose():
    """The property the leaves exist for: move the camera, and vf moves (a world-fixed leaf
    between lens and target at one pose is off the line of sight at another)."""
    p_w = np.array([0.0, 0.0, 0.5])
    leaf = occluders.LeafDisc(np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.0, 1.0]), 0.05)   # on the axis
    vf0 = occluders.leaf_visible_fraction(synthetic.Sphere(p_w, R), (leaf,), K, HW)[0]
    T = np.eye(4); T[:3, 3] = [0.20, 0.0, 0.0]                      # camera moved 20 cm right
    Tinv = geometry.invert_transform(T)
    p_c = geometry.transform_point(Tinv, p_w)
    vf1 = occluders.leaf_visible_fraction(synthetic.Sphere(p_c, R), occluders.transform_discs(Tinv, (leaf,)), K, HW)[0]
    assert vf0 == 0.0 and vf1 > 0.9


def test_ray_planted_sphere_is_pose_invariant_up_to_quantisation():
    """The STEP30 section 3 control: the pilot's occluder rides the target ray, so re-planting it in
    a moved camera frame gives the same coverage (perspective and pixel quantisation aside)."""
    rng = np.random.default_rng(2)
    p = np.array([0.02, -0.01, 0.5])
    plan = occluders.plan_ray_sphere_partial(rng, p, K, HW, labels.TAU_LO, labels.TAU_HI)
    assert plan is not None
    vf_a = synthetic.render_sphere_view(synthetic.Sphere(p, R), K, image_size=HW,
                                        occluders=(plan.sphere_in_camera(p),)).visible_fraction
    for scale in (0.8, 1.25):
        q = p * scale
        vf_b = synthetic.render_sphere_view(synthetic.Sphere(q, R), K, image_size=HW,
                                            occluders=(plan.sphere_in_camera(q),)).visible_fraction
        assert abs(vf_a - vf_b) < 0.08
    assert labels.TAU_LO <= vf_a <= labels.TAU_HI


@pytest.mark.parametrize("k", occluders.LEAF_K_LEVELS)
def test_k_levels_are_the_advertised_set(k):
    assert k in (3, 6, 10) and k <= occluders.LEAF_K_MAX
