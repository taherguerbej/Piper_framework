"""P3 -- the perception dataset LABEL, and the P0.6 frustum/regime labeller.

Implements `P3_DATASET_CONTRACT_2026-08-30.md` §4 (label definition) and §5 (visibility).
Nothing here is new policy: every FROZEN decision below is quoted from that document, and
every value it leaves OPEN is either taken as an explicit smoke-run provisional (marked, with
the contract's own justification) or left as a keyword argument the caller must choose.

THE FIVE THINGS THE LABEL IS
----------------------------
1. QUANTITY -- the target's CENTRE position, a 3-vector. Position only; **no orientation.**
   `v5-S` consumes a unit bearing plus a normalised range (`dual_piper_v5s_obs.py:145,160`)
   and `v5-R` consumes a position plus staleness and confidence
   (`dual_piper_v5r_obs.py:99,116,137`). Neither consumer reads a target ORIENTATION, so
   none is invented here (contract §3.2; P1 inventory §2.1-2.2).

2. FRAME -- the ROS OPTICAL frame, origin at the left lens: `+X` image right, `+Y` image
   down, `+Z` forward along the view axis. That is `geometry.py`'s documented convention,
   used unchanged; this module introduces no second convention.

   WHY OPTICAL AND NOT BASE, stated rather than assumed. Hand-eye/mount error enters a
   base-frame label through `T_link6_optical`, so a base-frame label would BAKE the current
   nominal mount into the learned weights and a later hand-eye correction would invalidate
   the network. In the optical frame the mount appears only in the downstream
   camera->base conversion, which is four lines
   (`dual_piper_v5r_obs.py:52 adapter_estimate_to_rightbase`) and is independently
   correctable. This matters here specifically: the mount constant is duplicated 13 ways
   with only one pair under test (P1 §3.1), the real hand-eye solve has never been run, and
   the real ZED's `fx` is measured 5.8 % low. The consumer contract agrees --
   `STAGE0 §7.1` carries `point_cam` in the optical frame over the wire.

3. UNITS -- METRES, unnormalised. Fixed analytic scaling only; never dataset statistics, so
   sim and deployment cannot drift apart through a statistic (contract §10).

4. NOT VISIBLE -- **not a position and not zero.** Zero is a valid in-frame position (it is
   the lens itself) and must never mean absence. Absence is carried by `regime` and by
   `position_weight`, which is EXACTLY 0.0 for HIDDEN. P4 enforces zero position gradient by
   multiplying that weight into the per-sample loss; `regression_target()` below is the one
   supported way to build the pair, and it returns NaN for the position of every HIDDEN
   sample so that a forgotten mask fails LOUDLY instead of training the network to invent a
   position for an absent target.

5. DEPTH -- the stored label's range does NOT come from the depth image at all. It is
   simulator ground truth composed forward through the render-time camera pose (§4.3). The
   depth image is reduced only on the RECOVERY side, by `depth_reduce.reduce_depth`, over a
   SMALL neighbourhood (contract §6; P2 cleanup §3.1) with no shape model and no `KAPPA`.

THIS MODULE IS §7.7's THIRD MASTER
----------------------------------
`estimator.py` may follow a MEASURED mount; the policy observation may not. This labeller is
the third consumer of that transform and it reads the NOMINAL one -- it never imports
`runtime_calibration`, and `contract/tests/test_stage0_contract.py` invariant 4 asserts that.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

from . import geometry

# --------------------------------------------------------------------------- camera, FROZEN

#: The adopted resolution. Raised from 154x112 on 2026-09-01: under EVERY shrunk depth
#: reduction, on BOTH the analytic and the real renderer, 224x126 wins the 3-D median and
#: every tail statistic at every standoff (`HANDOFF_STEP8` §3.1, `HANDOFF_STEP9` §2). It is
#: also exact 16:9, so it reproduces the real ZED's frustum in both axes and the
#: scale-to-width resize wastes no pixels. P2's 154x112 optimum was a CROSSING produced by
#: the full-mask estimator, and that crossing is an artefact (`HANDOFF_STEP7` §6).
IMAGE_WIDTH: int = 224
IMAGE_HEIGHT: int = 126

#: Horizontal HALF-field of the CAMERA -- the optical field, `atan((W/2)/fx)`.
#:
#: 52.640 deg is DERIVED, never chosen: `atan((480/2)/183.23)` from the real ZED's published
#: `camera_info` at its 480x270 reference resolution. The "5.8% fx defect" that made 183.23
#: suspect was CLOSED on 2026-09-01 -- it was resolved on 2026-07-15 in a different repo and
#: the finding never propagated here (`HANDOFF_STEP10` §1-§3). Raised from 55.0 the same day.
#:
#: THIS IS NOT THE REWARD CONE. `dual_piper_teacher_obs.POINTING_CONE_HALF_FOV_DEG` (55.0) is a
#: separate quantity -- a CIRCULAR policy visibility threshold that `v5-S`'s `model_399` was
#: trained against and whose value must not follow this one. The two shared the name
#: `HALF_FOV_DEG` until 2026-09-01 and were split precisely so this constant could move
#: alone. `tests/test_labels.py` pins the three CAMERA sites to each other (labels, the
#: sweep, and `dual_piper_vision_env_cfg`) and asserts the cone is NOT one of them.
HALF_FOV_DEG: float = 52.640

#: The SIM target's own radius, and the schema default for `TargetLabel.radius_m`.
#: One home for a number that was duplicated four ways (this module, the smoke generator,
#: and two test modules). It must equal `dual_piper_vision_env_cfg.TARGET_MARKER_RADIUS`;
#: that cfg cannot be imported here (it needs a live `SimulationApp`), so
#: `tests/test_labels.py::test_target_radius_matches_the_sim_asset` reads it from source
#: and asserts agreement. Contract §12 test 9's premise: omitting the near-surface-to-centre
#: offset leaves a -25 mm bias, larger than the whole 20 mm budget.
TARGET_RADIUS_M: float = 0.025


def default_intrinsics(width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> np.ndarray:
    """`K` at the adopted resolution: `fx = fy = 53.9160`, `cx, cy = 77.0, 56.0`.

    Derived, never typed. The VERTICAL half-field follows and is NOT 55 deg -- it is
    `atan(56/53.916) = 46.09 deg`, 9 deg tighter than the circular cone `v5-S` gates on.
    That disagreement is the whole reason P0.6 exists (contract §5.1).
    """
    return geometry.intrinsics_from_half_fov(width, height, HALF_FOV_DEG)


def vertical_half_fov_deg(K: np.ndarray, height: int = IMAGE_HEIGHT) -> float:
    """Derived vertical half-field of the rectangular image, in degrees."""
    return float(np.degrees(np.arctan((0.5 * height) / K[1, 1])))


# --------------------------------------------- HOW A REAL FRAME BECOMES A 154x112 INPUT
#
# THE CONVENTION IS: uniform scale to width 154, then symmetric zero-PAD to 112 rows.
# NOT a stretch, and NOT a crop. P4 TEST 2.3. Nothing in this repo resizes a frame yet --
# the deployment path is P6 -- so this block exists to be read BEFORE that code is written,
# because the naive choice costs 6x to 60x the entire error budget and looks harmless.
#
# The label side is unaffected: `make_label` projects through the sim's own `K`, so
# in-dataset ground-truth error is zero by construction. This is a DEPLOYMENT error --
# a real ZED frame resized to 154x112 and read by a network whose pixel->ray map is K_sim.
#
# The real ZED publishes fx = fy = 183.23, cx = 240.9, cy = 139.4 at 480x270
# (52.64 deg horizontal half-field, 36.38 deg vertical). K_sim here is fx = fy = 53.9160
# at 154x112 (55.00 deg horizontal, 46.09 deg vertical). Vertical error at Z = 0.50 m,
# against a measured 2.04 mm floor, as a function of the offset from the principal point:
#
#   operation                                fx_eff  fy_eff  fy ratio   5px    45px
#   ---------------------------------------  ------  ------  --------  -----  -------
#   naive stretch (sx=154/480, sy=112/270)    58.79   76.01     1.410  13.5mm 121.3mm
#   crop 480->371 to 11:8, then scale         76.01   76.01     1.410  13.5mm 121.3mm
#   SCALE BY WIDTH (sx=sy=154/480), then pad  58.79   58.79     1.090   3.8mm  34.6mm
#   uniform scale to f_sim, then pad          53.92   53.92     1.000   0.0mm   0.0mm
#
# WHY CROPPING IS THE WRONG OPERATION, since it is the intuitive one and it is a trap.
# Cropping 16:9 down to 11:8 removes WIDTH (480 -> 371). It cannot touch the vertical
# mapping, so it reproduces the stretch error EXACTLY while also throwing away 23% of the
# horizontal field. There is in any case nothing to crop: the real camera is NARROWER than
# the sim on BOTH axes (52.64 vs 55.00, 36.38 vs 46.09). Fitting a narrower field into a
# wider one is padding, always.
#
# THE RESIDUAL IS NOT ZERO, and the third row is not the end of the story. Scaling by
# width leaves fy_eff = 58.79 against K_sim's 53.92, a ratio of 1.090. Exact agreement
# needs a uniform scale to f_sim itself (row 4), which places 141x79 of content in a
# 154x112 canvas -- 34% of the frame black, in pixels the network never saw in training.
# That residual is the 154:112 = 1.375 aspect ratio disagreeing with the ZED's 1.778, and
# no resize convention can remove it. It is a TRAINING-CAMERA question, filed as such, and
# it is the reason the FOV constants are not touched here (see `HALF_FOV_DEG` above).


# ------------------------------------------------------- frustum / regime thresholds

#: Near plane for the frustum test. **Contract O5 decided here, and it is a DECISION, not a
#: measurement**: the alternatives were `CAMERA_CLIPPING_RANGE[0] = 0.01 m` (what the renderer
#: will actually return) and the working range `0.10 m` (`STAGE0 §7.2`, the declared support of
#: `point_cam` over the wire). 0.10 m is taken, because a label inside 0.10 m would assert
#: `in_frustum` for a point whose own interface contract says its range is out of support --
#: the consumer would be handed a position it is not defined to accept. Consequence, stated:
#: `in_frustum` is a SUPPORT boundary here, slightly stricter than "renderable". Flip this one
#: constant to 0.01 to get the other reading; nothing else changes.
Z_NEAR_M: float = 0.10

#: Declared support of `point_cam` over the wire, `STAGE0 §7.1-7.2`.
RANGE_MIN_M: float = 0.10
RANGE_MAX_M: float = 2.00

#: Visible-fraction regime boundaries. **OPEN in the contract (§5.2, O1) and PROVISIONAL
#: here.** `STAGE0 §4.8` expected the P0.5 re-run to set them from the occlusion fraction at
#: which the geometric floor degrades past budget; P2 contains no occluded frame, so there is
#: no measurement behind these. Usable for the smoke run only, exactly as §4.8 says.
TAU_LO: float = 0.10
TAU_HI: float = 0.90


class Regime(enum.IntEnum):
    """Contract §5.2 / `STAGE0 §4.4`. Stored as `uint8`."""

    CLEAR = 0
    PARTIAL = 1
    HIDDEN = 2


# ------------------------------------------------------------------------ the labeller


def in_frustum(
    point_cam: np.ndarray,
    K: np.ndarray,
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
    z_near: float = Z_NEAR_M,
) -> bool:
    """RECTANGULAR frustum test from the ACTUAL intrinsics -- contract §5.1, FROZEN.

        in_frustum(p) := z > z_near  and  0 <= u < W  and  0 <= v < H

    Deliberately NOT the circular 55 deg cone. The cone stays exactly where it is, as `v5-S`'s
    reward and gate definition (`dual_piper_v5s_obs.py:71`); this is the second master, and
    `STRATEGY_V2 §P0.6`'s exit criterion is that the two must DISAGREE where geometry says
    they should -- a labeller that agreed everywhere would be broken. They disagree over a
    9 deg vertical band (46.09 deg image vs 55 deg cone) and in the image corners.
    """
    p = np.asarray(point_cam, dtype=np.float64)
    if not np.all(np.isfinite(p)) or float(p[2]) <= float(z_near):
        return False
    u, v = geometry.project(p, K)
    return bool(0.0 <= u < float(width) and 0.0 <= v < float(height))


def in_view_cone(point_cam: np.ndarray, half_fov_deg: float = HALF_FOV_DEG) -> bool:
    """`v5-S`'s CIRCULAR visibility cone, reproduced for comparison only.

    `angle(optical +Z, ray) < half_fov_deg` -- the definition at `dual_piper_v5s_obs.py:71`
    and in the v3 parametric stand-in. Never used to build a label; it exists so the
    disagreement with `in_frustum` is a tested quantity rather than an assumption.
    """
    p = np.asarray(point_cam, dtype=np.float64)
    n = float(np.linalg.norm(p))
    if n < 1e-9 or not np.all(np.isfinite(p)):
        return False
    return bool(np.degrees(np.arccos(np.clip(float(p[2]) / n, -1.0, 1.0))) < float(half_fov_deg))


def classify_regime(
    is_in_frustum: bool,
    visible_fraction: float,
    tau_lo: float = TAU_LO,
    tau_hi: float = TAU_HI,
) -> Regime:
    """Contract §5.2, as a PURE FUNCTION of `(in_frustum, visible_fraction, tau_lo, tau_hi)`.

    Pure by construction so no post-hoc filter can reassign a regime and decouple the label
    from its definition (contract test 7). HIDDEN absorbs "outside the frustum", "fully
    occluded" and "clipped away" through one mechanism, because `visible_fraction` is
    mask coverage and a half-clipped target already scores ~0.5 with no special case.
    """
    if not is_in_frustum or visible_fraction < tau_lo:
        return Regime.HIDDEN
    if visible_fraction > tau_hi:
        return Regime.CLEAR
    return Regime.PARTIAL


def position_weight(regime: Regime, visible_fraction: float) -> float:
    """Per-sample weight P4 multiplies into the position loss. Contract §5.2 / §10.

    CLEAR -> 1.0, PARTIAL -> `visible_fraction`, HIDDEN -> **exactly 0.0**, not a small
    weight. Without the exact zero the network is trained to invent a position for an absent
    target, which is the one failure nothing downstream can catch.
    """
    if regime == Regime.HIDDEN:
        return 0.0
    if regime == Regime.PARTIAL:
        return float(visible_fraction)
    return 1.0


@dataclass(frozen=True)
class TargetLabel:
    """One frame's label. Contract §3.2.

    `point_cam` is AUTHORITATIVE; `uv` and `z` are DERIVED from it by projection and are
    stored only so the loss can be swapped without re-deriving them. `uv` may fall outside
    the image (that is meaningful: it says where an out-of-frame target would have landed)
    and is NaN when the target is at or behind the pupil.

    `radius_m` is the target's OWN radius, stored per frame (P4 §7.1). It is metadata for
    the label, not a network input and not derivable from `point_cam`: the non-learned
    range route needs it as the near-surface-to-centre offset
    (`baseline_estimate.py:104-129`), and the held-out 3/4/6 cm eval set (contract §13.1)
    varies it while the main set holds it at `TARGET_RADIUS_M`. Carried in the schema from
    the start because it is nearly free -- NOT because regeneration is expensive. P4 TEST 0
    measured the main set at ~2.5 wall-clock hours end-to-end, dominated by per-placement
    settling rather than rendering, so a later extension would have been affordable anyway.
    """

    point_cam: np.ndarray          # (3,) float64, metres, ROS optical frame -- AUTHORITATIVE
    uv: np.ndarray                 # (2,) float64, pixels, centre convention -- derived
    z: float                       # metres, = point_cam[2] -- derived
    range_m: float                 # ||point_cam||
    bearing_deg: float             # angle to optical +Z
    in_frustum: bool
    visible_fraction: float
    regime: Regime
    position_weight: float
    radius_m: float                # the target's own radius, metres -- see below

    def as_record(self) -> dict:
        """Flat dict for a manifest row / npz column, dtypes per contract §3.2."""
        return {
            "point_cam_x": float(self.point_cam[0]),
            "point_cam_y": float(self.point_cam[1]),
            "point_cam_z": float(self.point_cam[2]),
            "u_star": float(self.uv[0]),
            "v_star": float(self.uv[1]),
            "z_star": float(self.z),
            "range_m": float(self.range_m),
            "bearing_deg": float(self.bearing_deg),
            "in_frustum": bool(self.in_frustum),
            "visible_fraction": float(self.visible_fraction),
            "regime": int(self.regime),
            "position_weight": float(self.position_weight),
            "radius_m": float(self.radius_m),
        }


def point_cam_from_world(target_pos_w: np.ndarray, T_world_optical: np.ndarray) -> np.ndarray:
    """`target_pos_w` -> the optical frame. THE label's one composition site.

    `T_world_optical` must be the RENDER-TIME pose, recomposed from `body_pos_w`/`body_quat_w`
    after the step that produced the frame -- never `Camera.data.pos_w` and never the prim's
    USD transform, both of which are stale at the link6 rest pose (344.6 mm / 78.4 deg off).
    Freezing the pose before settling cost 17.244 mm / 3.0806 deg in P0.5; the fixed pipeline
    holds 0.1803 mm. This function cannot check that for you -- the caller owns it, and the
    generator records `cam_pose_residual_mm` per frame so a regression is caught on frame 1.
    """
    return geometry.transform_point(geometry.invert_transform(T_world_optical), target_pos_w)


def make_label(
    target_pos_w: np.ndarray,
    T_world_optical: np.ndarray,
    K: np.ndarray,
    visible_fraction: float,
    *,
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
    z_near: float = Z_NEAR_M,
    tau_lo: float = TAU_LO,
    tau_hi: float = TAU_HI,
    radius_m: float = TARGET_RADIUS_M,
) -> TargetLabel:
    """Compose the label FORWARD from ground truth. Contract §4.2.

        target_pos_w --T_world_optical^-1--> point_cam*   [AUTHORITATIVE]
                                               |-- project(K) --> (u*, v*)
                                               \\-- [2]          --> z*

    Deriving `(u*, v*, z*)` from `point_cam*` rather than the other way round makes
    disagreement impossible by construction; deriving `point_cam*` from `(u, v, z)` would make
    the label depend on the intrinsics convention twice.

    `visible_fraction` is supplied by the renderer (mask coverage, contract §5.2 method (a)):
    target-mask pixel count divided by the count the same pose would give with occluders
    removed. It is computed on the RGB/instance mask, never on depth validity -- a target
    visible in RGB with no depth return is CLEAR with a degenerate depth route, and conflating
    that with occlusion would hide it.
    """
    point_cam = np.asarray(point_cam_from_world(target_pos_w, T_world_optical), dtype=np.float64)
    uv = geometry.project(point_cam, K)
    rng = float(np.linalg.norm(point_cam))
    bearing = float(np.degrees(np.arccos(np.clip(point_cam[2] / max(rng, 1e-12), -1.0, 1.0))))
    frustum = in_frustum(point_cam, K, width, height, z_near)
    vf = float(np.clip(visible_fraction, 0.0, 1.0))
    regime = classify_regime(frustum, vf, tau_lo, tau_hi)
    return TargetLabel(
        point_cam=point_cam,
        uv=np.asarray(uv, dtype=np.float64),
        z=float(point_cam[2]),
        range_m=rng,
        bearing_deg=bearing,
        in_frustum=frustum,
        visible_fraction=vf,
        regime=regime,
        position_weight=position_weight(regime, vf),
        radius_m=float(radius_m),
    )


# ------------------------------------------------------------------ the P4 loss interface


def regression_target(labels) -> tuple[np.ndarray, np.ndarray]:
    """`(target (N,3), weight (N,))` -- the ONE supported way to build a position loss.

    **HIDDEN rows come back as NaN, deliberately.** The contract requires HIDDEN samples to
    contribute exactly zero position gradient (§10, FROZEN). A dataset that stores a finite
    position for a hidden target relies on every future loss author remembering to apply the
    mask, and a forgotten mask is silent -- the network simply learns to guess. Returning NaN
    makes the same mistake produce a NaN loss on the first batch.

    P4 applies it as `loss = (weight * huber(pred, nan_to_num(target))).sum() / weight.sum()`
    -- or any equivalent that multiplies `weight` in BEFORE reducing. The true position of a
    hidden target is still in the dataset as `point_cam_star` for analysis; it is this
    LOSS-FACING accessor that refuses to hand it over unmasked.
    """
    tgt = np.array([np.asarray(l.point_cam, dtype=np.float64) for l in labels], dtype=np.float64)
    w = np.array([float(l.position_weight) for l in labels], dtype=np.float64)
    tgt[w == 0.0] = np.nan
    return tgt, w
