"""Offline guards for the P0.5 resolution sweep.

These pin the arithmetic the sweep depends on so the experiment stays reproducible
without a GPU: the fixed-FOV construction, the candidate resolutions, and the
placement rule that keeps every test target inside the narrowest vertical field.

They deliberately do NOT import the sweep script (it launches a SimulationApp at
import time) -- the constants are re-derived here from the vision-env module,
which is the source of truth, so a drift in either shows up as a failure.
"""

from __future__ import annotations

import ast
import math
import pathlib

import numpy as np
import pytest

from isaac_so_arm101.perception import geometry

# `import isaaclab` fails without a live SimulationApp, so the vision-env constants
# are read from source rather than imported. Same discipline as
# teacher_compat/tests/test_oracle_mode.py -- it still fails if the value drifts.
_VISION_CFG = (pathlib.Path(__file__).resolve().parents[1].parent
               / "training" / "dual_piper_vision_env_cfg.py")


def _module_constant(name: str) -> float:
    """Literal value of a module-level assignment, without importing the module."""
    tree = ast.parse(_VISION_CFG.read_text())
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name and node.value is not None:
                return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {_VISION_CFG.name}")

# THE FROZEN P2 MEASUREMENT DESIGN -- the six candidate widths and the field they were
# measured at. This is a HISTORICAL record, not the live constant: every assertion in this
# file re-derives P2's own geometry, and `p05_results/prereg_predicted_floor.csv` was frozen
# against exactly these numbers. The sweep's LIVE field moved to 52.640 deg on 2026-09-01
# (the real ZED's, HANDOFF_STEP10) and is checked separately by `test_matches_sweep_script`;
# it is deliberately NOT propagated here, because doing so would silently re-baseline a
# pre-registration.
RESOLUTIONS = [(98, 70), (154, 112), (224, 168), (308, 224), (448, 322), (518, 294)]
HALF_FOV_DEG = 55.0   # P2's field. NOT the current camera constant -- see above.
H_APERTURE = 20.955
PATCH = 14  # DINOv2


def _focal() -> float:
    return (0.5 * H_APERTURE) / math.tan(math.radians(HALF_FOV_DEG))


def _fx(w: int) -> float:
    return w * _focal() / H_APERTURE


def _tan_v(w: int, h: int) -> float:
    return (0.5 * H_APERTURE * h / w) / _focal()


def test_aperture_matches_vision_env():
    """The sweep must use the env's own aperture, not a hardcoded number."""
    assert _module_constant("CAMERA_HORIZONTAL_APERTURE") == pytest.approx(H_APERTURE)


def test_focal_solver_formula_is_unchanged():
    """_focal_length_for_half_fov is the inverse of half_fov = atan(aperture/2f).
    Re-derived here rather than imported; the sweep calls the real one."""
    src = _VISION_CFG.read_text()
    assert "return (0.5 * horizontal_aperture) / math.tan(math.radians(half_fov_deg))" in src
    assert _focal() == pytest.approx(7.3364, abs=1e-3)


def test_horizontal_fov_is_identical_at_every_resolution():
    """Fixed FOV is the whole premise: only sampling density may vary."""
    for w, h in RESOLUTIONS:
        half = math.degrees(math.atan((0.5 * H_APERTURE) / _focal()))
        assert half == pytest.approx(HALF_FOV_DEG, abs=1e-9), f"{w}x{h} drifted"


def test_fx_scales_linearly_with_width():
    """fx = W * f / aperture. If this breaks, cm-per-pixel claims are wrong."""
    for w, h in RESOLUTIONS:
        assert _fx(w) == pytest.approx(w * 0.35009, rel=1e-3)
    assert _fx(98) == pytest.approx(34.3, abs=0.1)     # STRATEGY §7.5 table
    assert _fx(518) < 183.23                            # still short of the real ZED


def test_all_resolutions_are_patch_divisible():
    """A non-divisible edge silently drops a DINOv2 patch row/column."""
    for w, h in RESOLUTIONS:
        assert w % PATCH == 0 and h % PATCH == 0, f"{w}x{h} not divisible by {PATCH}"


def test_vertical_fov_is_not_constant_and_518_is_the_narrowest():
    """The candidate set is not iso-aspect. The sweep must place targets inside the
    NARROWEST vertical field or the wide-aspect row silently loses its targets."""
    tans = {f"{w}x{h}": _tan_v(w, h) for w, h in RESOLUTIONS}
    narrow = min(tans, key=tans.get)
    assert narrow == "518x294", f"narrowest vertical field moved to {narrow}"
    assert math.degrees(math.atan(tans["518x294"])) == pytest.approx(39.0, abs=0.2)
    assert math.degrees(math.atan(tans["98x70"])) == pytest.approx(45.6, abs=0.2)


def test_test_targets_land_inside_every_frustum():
    """Every (distance, position) the sweep uses must project in-bounds on all six."""
    tan_h = math.tan(math.radians(HALF_FOV_DEG))
    tan_v_min = min(_tan_v(w, h) for w, h in RESOLUTIONS)
    positions = [(0.0, 0.0), (0.45, 0.0), (0.0, 0.45), (0.70, 0.50)]
    for Z in (0.30, 0.50, 0.75):
        for fxf, fyf in positions:
            p = np.array([fxf * tan_h * Z, fyf * tan_v_min * Z, Z])
            for w, h in RESOLUTIONS:
                u = _fx(w) * p[0] / p[2] + w / 2.0
                v = _fx(w) * p[1] / p[2] + h / 2.0   # square pixels => fy == fx
                assert 0.0 <= u <= w, f"u={u:.1f} out of [0,{w}] at Z={Z} {fxf},{fyf}"
                assert 0.0 <= v <= h, f"v={v:.1f} out of [0,{h}] at Z={Z} {fxf},{fyf}"


def test_backproject_inverts_projection_exactly():
    """The recovery arithmetic itself must contribute no error; anything the sweep
    measures is then rendering/detection/depth, not the transform."""
    for w, h in RESOLUTIONS:
        fx = _fx(w)
        K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]])
        for p in (np.array([0.0, 0.0, 0.5]), np.array([0.12, -0.07, 0.33])):
            u = K[0, 0] * p[0] / p[2] + K[0, 2]
            v = K[1, 1] * p[1] / p[2] + K[1, 2]
            back = geometry.backproject((u, v), p[2], K)
            np.testing.assert_allclose(back, p, atol=1e-12)


def test_sphere_centre_correction_is_one_radius_along_the_ray():
    """Depth gives the NEAR SURFACE; omitting the correction biases every estimate
    toward the camera by exactly the radius."""
    radius = 0.025
    centre = np.array([0.1, 0.05, 0.6])
    rng = np.linalg.norm(centre)
    surface = centre * (rng - radius) / rng
    recovered = surface + radius * (surface / np.linalg.norm(surface))
    np.testing.assert_allclose(recovered, centre, atol=1e-12)
    assert np.linalg.norm(surface - centre) == pytest.approx(radius)


def test_target_radius_is_the_one_p1_will_train_on():
    assert _module_constant("TARGET_MARKER_RADIUS") == pytest.approx(0.025)


def test_sweep_uses_the_env_target_not_a_bespoke_sphere():
    """A study run against a different sphere size would not bound P1."""
    src = (pathlib.Path(__file__).resolve().parents[4]
           / "scripts/analysis/p05_resolution_sweep.py")
    if not src.exists():
        pytest.skip("sweep script not present")
    assert "RADIUS = TARGET_MARKER_RADIUS" in src.read_text()


@pytest.mark.parametrize("Z", [0.30, 0.50, 0.75])
def test_sphere_pixel_diameter_matches_strategy_arithmetic(Z):
    """STRATEGY §7.5: a 5 cm target is ~2.45 px at 98x70 @0.7 m. Guards the claim
    that the smallest resolution is at the detectability limit."""
    diam_px = 2 * 0.025 / Z * _fx(98)
    assert diam_px < 6.0
    if Z >= 0.70:
        assert diam_px < 2.6


def test_matches_sweep_script():
    """The sweep script is the artifact; this test must not drift from it."""
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[4] / "scripts/analysis/p05_resolution_sweep.py"
    if not src.exists():
        pytest.skip("sweep script not present")
    text = src.read_text()
    assert "RESOLUTIONS = [(98, 70), (154, 112), (224, 168), (308, 224), (448, 322), (518, 294)]" in text
    # The sweep's pinned field is now the CAMERA's, corrected 2026-09-01. The mirror above
    # deliberately stays at P2's 55.0; this is the one assertion that tracks the live value.
    assert "HALF_FOV_DEG = 52.640" in text
    assert "DISTANCES = [(\"near\", 0.30), (\"nominal\", 0.50), (\"far\", 0.75)]" in text


def _sweep_src() -> str:
    src = (pathlib.Path(__file__).resolve().parents[4]
           / "scripts/analysis/p05_resolution_sweep.py")
    if not src.exists():
        pytest.skip("sweep script not present")
    return src.read_text()


def test_sweep_disables_dlss_by_default():
    """IsaacLab's RenderCfg defaults to DLSS, which renders internally at ~58% of the
    requested size and neural-upscales (observed 57x41 for a 98x70 camera, with a
    300 px minimum-input clamp). That makes sampling density differ from the requested
    resolution AND differ differently below vs above 300 px -- a confound correlated
    exactly with the variable under study. A resolution sweep run under DLSS measures
    DLSS."""
    src = _sweep_src()
    assert '"--antialiasing"' in src
    assert 'default="Off"' in src, "the sweep must default to antialiasing Off"


def test_sweep_verifies_the_antialiasing_setting_took():
    """simulation_context.py applies antialiasing_mode inside a bare `except Exception:
    pass`, so a failure leaves DLSS silently active. The sweep must read the carb
    setting back and abort on mismatch rather than trust the call."""
    src = _sweep_src()
    assert '"/rtx/post/aa/op"' in src
    assert "raise SystemExit" in src
    assert "_force_antialiasing" in src


def test_antialiasing_map_matches_replicator():
    """Mapping is omni.replicator.core.scripts.settings.set_render_rtx_realtime."""
    src = _sweep_src()
    assert '"off": 0' in src and '"dlss": 3' in src and '"dlaa": 4' in src


def test_sweep_carries_the_place_mount_negative_control():
    """Without it the study is a self-consistency loop: the target is placed and
    recovered through the same constant, so the mount cancels and the pipeline would
    score clean for any mount. Ported from static_depth_test.py."""
    src = _sweep_src()
    assert '"--place-mount"' in src
    assert "recovered_injected_mm" in src
    assert "p_opt_recov" in src, "truth must be the recovery-frame position, not the placed one"


# --------------------------------------------------------------------------- #
# §5.2 DEPTH CONVENTION — the study's most likely silent bug.
#
# Isaac offers two depth annotators that differ by 1/cos(theta) off-axis:
#   distance_to_image_plane  -> Z, the perpendicular distance to the image plane
#   distance_to_camera       -> ray LENGTH from the optical centre
# geometry.backproject() multiplies the normalised pixel offset by its `depth_m`
# argument, which is the definition of Z. Feeding it ray length inflates the recovered
# point by 1/cos(theta), producing error that GROWS TOWARD THE IMAGE EDGES — the exact
# signature the image-position axis of the study exists to attribute to a projection or
# FOV limit. The bug would therefore be reported as a perception finding.
# --------------------------------------------------------------------------- #

def test_backproject_consumes_Z_not_ray_length():
    """Pin the contract: the depth argument is the point's Z, not ||p||."""
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 35.0], [0.0, 0.0, 1.0]])
    p = np.array([0.30, -0.20, 0.60])          # strongly off-axis
    u = K[0, 0] * p[0] / p[2] + K[0, 2]
    v = K[1, 1] * p[1] / p[2] + K[1, 2]

    np.testing.assert_allclose(geometry.backproject((u, v), p[2], K), p, atol=1e-12)

    ray_len = float(np.linalg.norm(p))
    assert ray_len > p[2]
    wrong = geometry.backproject((u, v), ray_len, K)
    # The wrong convention is not a small perturbation: it scales the whole point.
    np.testing.assert_allclose(wrong, p * (ray_len / p[2]), atol=1e-12)
    # Magnitude of the mistake: ||p|| * (ray/Z - 1), i.e. 11.7 cm on a 60 cm target here.
    expected_gap = float(np.linalg.norm(p)) * (ray_len / p[2] - 1.0)
    assert np.linalg.norm(wrong - p) == pytest.approx(expected_gap, rel=1e-12)
    assert expected_gap > 0.10, "the two conventions must be far apart at this off-axis angle"


def test_ray_length_error_grows_with_off_axis_angle():
    """Why the confusion masquerades as a projection/FOV finding: on-axis it is nearly
    free, at the frame edge it is large. A study that mixed the two would report an
    off-axis error term that is pure units."""
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 35.0], [0.0, 0.0, 1.0]])
    Z = 0.6
    errs = []
    for x in (0.0, 0.10, 0.20, 0.30):
        p = np.array([x, 0.0, Z])
        u = K[0, 0] * p[0] / p[2] + K[0, 2]
        v = K[1, 2]
        wrong = geometry.backproject((u, v), float(np.linalg.norm(p)), K)
        errs.append(float(np.linalg.norm(wrong - p)))
    assert errs[0] == pytest.approx(0.0, abs=1e-12)
    assert errs == sorted(errs), "the ray-length error must grow monotonically off-axis"
    assert errs[-1] > 10 * max(errs[1], 1e-9) or errs[-1] > 0.05


def test_sweep_declares_and_uses_distance_to_image_plane():
    """The sweep must name the annotator once and request that one from the camera."""
    src = _sweep_src()
    assert 'DEPTH_ANNOTATOR = "distance_to_image_plane"' in src
    assert 'data_types=["rgb", DEPTH_ANNOTATOR]' in src
    # The other annotator may be discussed, never requested: as a quoted string it would
    # be an actual data_types entry.
    assert '"distance_to_camera"' not in src
    assert src.count('"distance_to_image_plane"') == 1, (
        "the annotator must be named once, at DEPTH_ANNOTATOR, not repeated inline")


def test_sweep_ground_truth_depth_is_a_Z_not_a_range():
    """`depth_true` must be the near-surface Z. Built as Z * (range - r)/range: the
    surface point is that fraction along the ray, so every component including Z scales
    by it. Re-derived here so a rewrite to `range - r` fails."""
    src = _sweep_src()
    assert "depth_true = float(p_opt_recov[2] * (rng_m - RADIUS) / rng_m)" in src

    centre = np.array([0.18, -0.11, 0.55])
    radius = 0.025
    rng = float(np.linalg.norm(centre))
    surface = centre * (rng - radius) / rng
    assert surface[2] == pytest.approx(centre[2] * (rng - radius) / rng, abs=1e-15)
    assert surface[2] != pytest.approx(rng - radius, abs=1e-4), (
        "near-surface Z is not the scalar range minus the radius, except on-axis")


# --------------------------------------------------------------------------- #
# §5.3 depth sampling, §4.2 paired design, §6 pre-registration
# --------------------------------------------------------------------------- #

def test_sweep_medians_depth_over_an_eroded_mask_and_never_interpolates():
    """Boundary pixels blend target and background depth. At 98x70 the boundary ring IS
    most of the blob, so an un-eroded median carries a resolution-dependent bias."""
    src = _sweep_src()
    assert "def _erode(" in src
    assert "core = _erode(m_valid)" in src
    assert "np.median(depth[sample_mask])" in src
    for interp in ("cv2.resize", "map_coordinates", "grid_sample", "bilinear="):
        assert interp not in src, f"depth must be sampled nearest-neighbour only ({interp})"


def test_erosion_drops_the_boundary_ring_of_a_disk():
    """Behaviour check on the actual helper shape: a 4-connected erosion of a filled
    disk keeps the interior and drops the rim."""
    n = 21
    yy, xx = np.mgrid[0:n, 0:n]
    disk = ((xx - 10) ** 2 + (yy - 10) ** 2) <= 36          # r = 6 px
    m = disk
    out = m.copy()
    out[1:, :] &= m[:-1, :]
    out[:-1, :] &= m[1:, :]
    out[:, 1:] &= m[:, :-1]
    out[:, :-1] &= m[:, 1:]
    out[0, :] = out[-1, :] = False
    out[:, 0] = out[:, -1] = False
    assert out.sum() < disk.sum()
    assert out[10, 10]                                       # centre survives
    assert not (out & ~disk).any()                           # never grows


def test_sweep_samples_poses_not_repeats():
    """N must come from distinct poses. Re-rendering one pose resamples render noise."""
    src = _sweep_src()
    assert '"--poses-per-cell"' in src
    assert "default=100" in src
    assert "def sample_poses(" in src
    assert "np.random.default_rng(args_cli.seed)" in src, "the pose set must be seeded"
    assert "REGIONS = [" in src


def test_sweep_carries_the_preregistered_prediction_per_row():
    """§6: predicted floor sits beside the measured one, so no cell can be explained
    after the fact."""
    src = _sweep_src()
    assert "d_px_pred" in src and "floor_pred_mm" in src
    assert "f_px_pred = (w / 2.0) / TAN_H" in src


def test_predicted_floor_formula_matches_the_frozen_preregistration():
    """The per-row prediction must be the same arithmetic the pre-registration froze."""
    prereg = (pathlib.Path(__file__).resolve().parents[4]
              / "p05_results" / "prereg_predicted_floor.csv")
    if not prereg.exists():
        pytest.skip("pre-registration not generated")
    import csv as _csv
    rows = list(_csv.DictReader(prereg.open()))
    assert len(rows) == 18, "6 resolutions x 3 distances"
    for r in rows:
        w, Z = int(r["width"]), float(r["Z_m"])
        f = (w / 2.0) / math.tan(math.radians(HALF_FOV_DEG))
        d_px = f * 0.05 / Z
        n_mask = math.pi * (d_px / 2.0) ** 2
        floor_mm = (Z / f) / math.sqrt(n_mask) * 1000.0
        # The frozen CSV rounds to 4 dp; the tolerance is that rounding, nothing looser.
        assert float(r["f_px"]) == pytest.approx(f, abs=5e-5)
        assert float(r["d_px_pred"]) == pytest.approx(d_px, abs=5e-5)
        assert float(r["floor_pred_mm"]) == pytest.approx(floor_mm, abs=5e-5)


def test_sweep_control_perturbs_the_render_path_only():
    """§8: the perturbation must land on the camera SPAWN transform while placement and
    recovery keep the nominal mount. If both paths shared it, the control would be
    measuring nothing."""
    src = _sweep_src()
    assert "def _render_mount(" in src
    assert "cams = spawn_cameras(rm_p, rm_q)" in src
    assert "PLACE_P, R_PLACE = CAM_P, R_OPT" in src, "placement must stay nominal"
    assert "p_opt_recov = R_RENDER.T @ (p_w - RENDER_P)" in src


def test_sweep_reports_the_uncorrected_sanity_column():
    """§5.1: the one-radius correction must be auditable, not assumed."""
    src = _sweep_src()
    assert "err_uncorrected_mm" in src


def test_uncorrected_error_is_one_radius_regardless_of_distance():
    """Why the sanity column matters: skip the correction and EVERY resolution reports a
    floor of about the radius, so the sweep looks flat and the study concludes nothing."""
    radius = 0.025
    for Z in (0.30, 0.50, 0.75):
        for off in (0.0, 0.25):
            centre = np.array([off * Z, 0.0, Z])
            rng = float(np.linalg.norm(centre))
            surface = centre * (rng - radius) / rng
            assert np.linalg.norm(surface - centre) == pytest.approx(radius, abs=1e-12)


def test_sweep_validates_placements_before_rendering():
    """§4.1: clipped, sunken or arm-occluded targets would be scored as resolution
    effects, so the sweep must refuse to run rather than report them."""
    src = _sweep_src()
    assert "PLACEMENT VALIDATION" in src
    assert "worst_margin_px" in src and "worst_ground" in src and "worst_arm" in src
    assert "ABORT:" in src and "placement violations" in src
