#!/usr/bin/env python3
"""P3 step 4 -- the ~500-frame SMOKE dataset, and the checks that make it worth keeping.

CPU only. No `isaaclab`, no `SimulationApp`, no GPU. Frames are rendered by the analytic
sphere renderer added to `perception/synthetic.py`, which is exact by construction and
therefore measures the LABEL CHAIN rather than renderer noise.

  READ THIS BEFORE TRUSTING THE NUMBERS: this path does NOT exercise Isaac's renderer,
  PhysX, the `distance_to_image_plane` annotator, anti-aliasing, or the render-time pose
  recomposition that P0.5 got wrong. Contract §12 tests 1, 4 and 5 are renderer tests and
  are NOT closed by this script. `cam_pose_residual_mm` is written as 0.0 because in an
  analytic renderer the render-time pose IS the planned pose -- the field is a placeholder
  here and only means something on the Isaac path.

What IS established: the label composition, the frame conventions, the projection and
pixel-centre convention, the frustum/regime labeller, the visibility mechanism, the depth
reduction, and their agreement with an independent recovery from the rendered image.

Everything sampled is cited to the file that owns it; nothing is a fresh guess:

  * camera pose      the LEFT arm's 0.9 envelope -- `bridge.action_space.training_envelope`,
                     which is D1, which IS `v5-S`'s action space
                     (`training/mdp/dual_piper_normalised_action.py`). A pose outside it is a
                     pose the searcher cannot command.
  * target placement the P0.5 sweep's own design -- three distance bands (0.30/0.50/0.75 m,
                     +-4 %) x four image regions as fractions of the half-field
                     (`scripts/analysis/p05_resolution_sweep.py:DISTANCES/REGIONS`).
  * regime mix       CLEAR 60 / PARTIAL 15 / HIDDEN 25, from `v5-S`'s measured
                     `in_view_frac` 0.7786 static / 0.8081 moving at model_399
                     (`HANDOFF_stage3h_v5s_standard_2026-08-29.md`).
  * splits           by `episode_id`, 80/10/10 (contract §9).

Usage:  python scripts/vision/p3_generate_smoke_dataset.py [--frames 500] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from isaac_so_arm101.bridge import action_space                       # noqa: E402
from isaac_so_arm101.perception import (                              # noqa: E402
    baseline_estimate,
    depth_reduce,
    fk,
    geometry,
    labels,
    synthetic,
)

RADIUS_M = labels.TARGET_RADIUS_M    # == dual_piper_vision_env_cfg.TARGET_MARKER_RADIUS
FRAMES_PER_EPISODE = 10

# SCREENING OVERRIDE (--resolution). The pinned constants in `labels.py` are deliberately NOT
# edited: `test_labels.py::test_resolution_is_the_p2_optimum` reads them, and until a new
# resolution is APPROVED the pinned value must stay the one the repo believes. These two names
# are what the rest of this script uses, so a candidate resolution can be MEASURED without any
# constant moving anywhere. `--half-fov-deg` has no counterpart here on purpose: the field stays
# `labels.HALF_FOV_DEG`, which is the training constant in force.
IMG_W: int = labels.IMAGE_WIDTH
IMG_H: int = labels.IMAGE_HEIGHT

# v3 / v5-R / v5-S `right_ee_pose` command box, ROBOT-ROOT frame
# (`training/dual_piper_teacher_env_cfg.py:102-104`). Recorded per frame as `in_command_box`
# so the generated placements can be compared against what the policies actually visit; NOT
# used to constrain sampling -- see `sample_frame` for why.
COMMAND_BOX = {"x": (0.25, 0.40), "y": (-0.30, -0.05), "z": (0.25, 0.45)}


def _left_base_offset_in_root() -> np.ndarray:
    """`left_base_link` origin in the ROOT (`base_link`) frame, parsed from the URDF.

    This is `OFFSET_LEFT`, and it is the SAME 0.15 m that the still-open pre-acquisition
    prior defect is about (`STAGE0 §4.5b`; `test_stage0_contract.py` invariant 2). The
    generator works entirely in the left-base frame -- that is FK's root -- so the command
    box has to be brought into it before any comparison, or the report silently compares two
    different frames and reports 0 overlap for the wrong reason.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(fk._URDF_PATH).getroot()
    j = next(n for n in root.iter("joint") if n.get("name") == "left_base_joint")
    o = j.find("origin")
    assert (o.get("rpy") or "0 0 0").split() == ["0", "0", "0"], "left_base_joint is rotated"
    return np.array([float(x) for x in o.get("xyz").split()], dtype=np.float64)


OFFSET_LEFT = _left_base_offset_in_root()

# Target regime mix. PROVISIONAL, and it depends on tau_lo/tau_hi, which are OPEN.
MIX = {"CLEAR": 0.60, "PARTIAL": 0.15, "HIDDEN": 0.25}

# P2's measured floor at 154x112 (HANDOFF_P2_closeout §5) and the pre-registered gates built
# on it (P3_LABEL_SPEC_AND_PREREG §7). Do not edit these to make a run pass.
P2 = {"med_3d_mm": 3.159, "p95_3d_mm": 4.460,
      "med_bearing_deg": 0.1214, "p95_bearing_deg": 0.2481,
      "med_range_mm": 2.760, "p95_range_mm": 4.296}
GATES = {"G1_p95_3d_mm": 1.5 * P2["p95_3d_mm"], "G2_med_3d_mm": 1.5 * P2["med_3d_mm"],
         "G3_p95_bearing_deg": 1.5 * P2["p95_bearing_deg"],
         "G4_p95_range_mm": 1.5 * P2["p95_range_mm"], "G5_mean_pixel_bias_px": 0.15}
EARLY_ABORT_MED_MM = 9.5

REGIONS = [("center", 0.00, 0.12, 0.00, 0.12), ("horiz", 0.36, 0.54, 0.00, 0.10),
           ("vert", 0.00, 0.10, 0.36, 0.54), ("edge", 0.62, 0.76, 0.42, 0.56)]
DISTANCES = [0.30, 0.50, 0.75]


# --------------------------------------------------------------------------- camera pose


def sample_camera_pose(rng: np.random.Generator, env, q_prev=None, walk_rad=0.05):
    """`(T_base_optical, q)` -- a camera pose the searcher could actually command.

    `q` is drawn inside the 0.9 envelope (or random-walked within it, so frames inside one
    episode are the near-duplicates that make episode-level splitting necessary), then
    composed FK(q) @ T_link6_optical. The mount constant is the NOMINAL one from
    `geometry.py`; this labeller must never follow a measured mount (§7.7 third master).
    """
    if q_prev is None:
        q = env.soft_lo + rng.random(6) * (env.soft_hi - env.soft_lo)
    else:
        q = np.clip(q_prev + rng.normal(0.0, walk_rad, 6), env.soft_lo, env.soft_hi)
    T_base_optical = fk.left_base_to_link6(q) @ geometry.T_link6_optical()
    return T_base_optical, q


# ------------------------------------------------------------------------- target placement


def _p_cam_in_frustum(rng, K) -> np.ndarray:
    """A target centre in the optical frame, on the P0.5 sweep's own (distance x region) grid."""
    tan_h = math.tan(math.radians(labels.HALF_FOV_DEG))
    tan_v = (0.5 * IMG_H) / K[1, 1]
    Z = float(rng.choice(DISTANCES)) * float(rng.uniform(0.96, 1.04))
    _, ax_lo, ax_hi, ay_lo, ay_hi = REGIONS[int(rng.integers(len(REGIONS)))]
    fx_frac = float(rng.uniform(ax_lo, ax_hi)) * float(rng.choice([-1.0, 1.0]))
    fy_frac = float(rng.uniform(ay_lo, ay_hi)) * float(rng.choice([-1.0, 1.0]))
    return np.array([fx_frac * tan_h * Z, fy_frac * tan_v * Z, Z])


def _p_cam_out_of_frustum(rng, K) -> np.ndarray:
    """Outside the image: past an edge, or behind the camera. Both are HIDDEN, and both are
    states the searcher genuinely reaches -- it loses the target off an edge, and after a
    large wrist rotation the target is behind the lens."""
    tan_h = math.tan(math.radians(labels.HALF_FOV_DEG))
    tan_v = (0.5 * IMG_H) / K[1, 1]
    Z = float(rng.choice(DISTANCES)) * float(rng.uniform(0.96, 1.04))
    if rng.random() < 0.2:
        return np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), -Z])
    over = float(rng.uniform(1.15, 2.5))
    if rng.random() < 0.5:
        return np.array([over * tan_h * Z * rng.choice([-1.0, 1.0]),
                         rng.uniform(-0.5, 0.5) * tan_v * Z, Z])
    return np.array([rng.uniform(-0.5, 0.5) * tan_h * Z,
                     over * tan_v * Z * rng.choice([-1.0, 1.0]), Z])


def _occluder_for(rng, p_cam: np.ndarray, want_partial: bool, K) -> synthetic.Sphere | None:
    """An occluder placed to produce the wanted regime, by rejection on the RENDERED coverage.

    Rejection on the actual render rather than an analytic overlap, because contract §5.2's
    whole argument for mask coverage is that the renderer is the authority.
    """
    z_occ = float(p_cam[2]) * float(rng.uniform(0.45, 0.80))
    r_occ = float(rng.uniform(0.03, 0.06))
    scale = z_occ / float(p_cam[2])
    centre_on_ray = p_cam * scale
    for _ in range(40):
        if want_partial:
            # slide it across the target's line of sight until the coverage lands in the band
            off = rng.uniform(-1.6, 1.6) * r_occ
        else:
            off = rng.uniform(-0.25, 0.25) * r_occ
        axis = np.array([1.0, 0.0, 0.0]) if rng.random() < 0.5 else np.array([0.0, 1.0, 0.0])
        occ = synthetic.Sphere(centre_on_ray + axis * off, r_occ, color=(0.10, 0.55, 0.20))
        r = synthetic.render_sphere_view(synthetic.Sphere(p_cam, RADIUS_M), K,
                                         image_size=(IMG_H, IMG_W), occluders=(occ,))
        vf = r.visible_fraction
        if want_partial and labels.TAU_LO <= vf <= labels.TAU_HI:
            return occ
        if not want_partial and vf < labels.TAU_LO:
            return occ
    return None


def sample_frame(rng, K, env, q_prev, want: str):
    """One frame. Returns `(render, label, T_base_optical, q, p_cam, target_pos_w)`.

    DEVIATION, stated per standing rule 4. The target is sampled in the OPTICAL frame and the
    world position is DERIVED, rather than sampling a world point in the `right_ee_pose`
    command box and keeping only the poses that see it. Sampling both ends independently has
    near-zero acceptance -- a uniformly drawn posture in the 0.9 envelope almost never points
    the lens at a 0.15 x 0.25 x 0.20 m box, because pointing at it is the thing `v5-S` was
    *trained* to do and an untrained draw is not. What the network sees is `p_cam` alone, so
    `p_cam` is the distribution that must be right; the world position is recorded and its
    overlap with the command box is REPORTED (`in_command_box`) rather than enforced.
    The only world-frame constraint applied is a floor check, so no target is underground.
    """
    T, q = sample_camera_pose(rng, env, q_prev)
    for _ in range(60):
        if want == "HIDDEN" and rng.random() < 0.5:
            p_cam = _p_cam_out_of_frustum(rng, K)
            occ = None
        else:
            p_cam = _p_cam_in_frustum(rng, K)
            occ = _occluder_for(rng, p_cam, want == "PARTIAL", K) if want != "CLEAR" else None
            if want != "CLEAR" and occ is None:
                continue
        p_w = geometry.transform_point(T, p_cam)
        if p_w[2] < 0.02:                      # never place the target underground
            T, q = sample_camera_pose(rng, env, q_prev)
            continue
        render = synthetic.render_sphere_view(
            synthetic.Sphere(p_cam, RADIUS_M), K, image_size=(IMG_H, IMG_W),
            occluders=(occ,) if occ else ())
        lab = labels.make_label(p_w, T, K, render.visible_fraction,
                                width=IMG_W, height=IMG_H)
        if lab.regime.name == want:
            return render, lab, T, q, p_cam, p_w
    return None


# ------------------------------------------------------------------------------- reporting


def _pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def round_trip_stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    err = np.array([r["err_mm"] for r in rows])
    bear = np.array([r.get("recover_bearing_deg", np.nan) for r in rows])
    rng_err = np.abs([r["range_err_mm"] for r in rows])
    return {
        "n": len(rows),
        "med_3d_mm": float(np.median(err)), "p95_3d_mm": _pct(err, 95),
        "max_3d_mm": float(err.max()) if len(err) else float("nan"),
        "med_bearing_deg": float(np.median(bear)), "p95_bearing_deg": _pct(bear, 95),
        "med_range_mm": float(np.median(rng_err)), "p95_range_mm": _pct(rng_err, 95),
        "mean_du_px": float(np.mean([r.get("du", np.nan) for r in rows])),
        "mean_dv_px": float(np.mean([r.get("dv", np.nan) for r in rows])),
        "median_n_core_px": float(np.median([r["n_core_px"] for r in rows])),
    }


def save_overlays(out: Path, frames, K, n=12):
    """Frames with the LABEL drawn on them: white cross at the projected label, black cross at
    the recovered centroid. A human can see at a glance whether the label lands on the target.
    """
    import imageio.v3 as iio
    out.mkdir(parents=True, exist_ok=True)
    idx = []
    for i, f in enumerate(frames[:n]):
        k = 6
        img = np.repeat(np.repeat(f["rgb"], k, axis=0), k, axis=1)
        _cross(img, f["label"].uv, k, (255, 255, 255))
        if f["est_uv"] is not None:
            _cross(img, f["est_uv"], k, (0, 0, 0), arm=5)
        name = f"{i:02d}_{f['regime']}_r{f['label'].range_m:.2f}m.png"
        iio.imwrite(out / name, img)
        idx.append({"file": name, "regime": f["regime"],
                    "point_cam": [round(float(x), 5) for x in f["label"].point_cam],
                    "uv_star": [round(float(x), 3) for x in f["label"].uv],
                    "visible_fraction": round(float(f["label"].visible_fraction), 4),
                    "position_weight": round(float(f["label"].position_weight), 4)})
    (out / "overlay_index.json").write_text(json.dumps(idx, indent=2))


def _cross(img, uv, k, colour, arm=8):
    if uv is None or not np.all(np.isfinite(uv)):
        return
    H, W = img.shape[:2]
    cu, cv = int(round(uv[0] * k)), int(round(uv[1] * k))   # uv is already pixel-CENTRE
    for d in range(-arm, arm + 1):
        if 0 <= cv < H and 0 <= cu + d < W:
            img[cv, cu + d] = colour
        if 0 <= cv + d < H and 0 <= cu < W:
            img[cv + d, cu] = colour


# ------------------------------------------------------------------------------------ main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20260830)
    ap.add_argument("--out", type=Path, default=Path("p3_results/smoke"))
    ap.add_argument("--resolution", type=str, default=None, metavar="WxH",
                    help="SCREENING OVERRIDE. Render and label at this resolution instead of "
                         "the pinned labels.IMAGE_WIDTH/HEIGHT. The half-field is NOT "
                         "overridden -- it stays labels.HALF_FOV_DEG (the training constant), "
                         "so this changes fx exactly as adding pixels does. Nothing in "
                         "labels.py, dual_piper_vision_env_cfg.py or any test is edited.")
    args = ap.parse_args()

    global IMG_W, IMG_H
    if args.resolution:
        IMG_W, IMG_H = (int(v) for v in args.resolution.strip().lower().split("x"))

    rng = np.random.default_rng(args.seed)
    K = labels.default_intrinsics(IMG_W, IMG_H)
    env = action_space.training_envelope(arm="left")
    n_ep = max(1, args.frames // FRAMES_PER_EPISODE)

    # Largest-remainder allocation over the WHOLE set, then shuffled and chunked into
    # episodes. Per-episode rounding of 0.15 x 10 would silently deliver 20 % PARTIAL.
    total = n_ep * FRAMES_PER_EPISODE
    exact = {k: MIX[k] * total for k in MIX}
    alloc = {k: int(math.floor(v)) for k, v in exact.items()}
    for k in sorted(MIX, key=lambda k: exact[k] - alloc[k], reverse=True):
        if sum(alloc.values()) >= total:
            break
        alloc[k] += 1
    schedule = [k for k, n_k in alloc.items() for _ in range(n_k)]
    rng.shuffle(schedule)

    # NOT MODELLED, and P4 inherits it: within an episode the regimes are i.i.d., where a real
    # rollout loses the target in RUNS. The main set draws 40 % of its frames from teacher
    # rollouts (contract §8 source 1), which carry that temporal structure for free; this
    # smoke set exists to verify the label, not the trajectory statistics.
    frames, rows, skipped = [], [], 0
    for ep in range(n_ep):
        q_prev = None
        order = schedule[ep * FRAMES_PER_EPISODE:(ep + 1) * FRAMES_PER_EPISODE]
        for step, want in enumerate(order):
            got = sample_frame(rng, K, env, q_prev, want)
            if got is None:
                skipped += 1
                continue
            render, lab, T, q, p_cam, p_w = got
            q_prev = q
            est = baseline_estimate.recover_point_cam(render.rgb, render.depth, K, RADIUS_M)
            p_root = p_w + OFFSET_LEFT       # left_base -> root, so the box comparison is legal
            rec = {
                "episode_id": ep, "step_id": step,
                **lab.as_record(),
                "regime_name": lab.regime.name,
                "in_command_box": bool(
                    COMMAND_BOX["x"][0] <= p_root[0] <= COMMAND_BOX["x"][1]
                    and COMMAND_BOX["y"][0] <= p_root[1] <= COMMAND_BOX["y"][1]
                    and COMMAND_BOX["z"][0] <= p_root[2] <= COMMAND_BOX["z"][1]),
                "target_x_leftbase": p_w[0], "target_y_leftbase": p_w[1],
                "target_z_leftbase": p_w[2],
                "cam_pose_residual_mm": 0.0,   # placeholder: analytic renderer, see docstring
                "detected": est is not None,
            }
            if est is not None:
                err = est.point_cam - lab.point_cam
                cosang = float(np.dot(est.point_cam, lab.point_cam)
                               / max(np.linalg.norm(est.point_cam) * lab.range_m, 1e-12))
                rec.update({
                    "err_mm": float(np.linalg.norm(err) * 1e3),
                    "range_err_mm": float((np.linalg.norm(est.point_cam) - lab.range_m) * 1e3),
                    "recover_bearing_deg": float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))),
                    "du": float(est.uv[0] - lab.uv[0]), "dv": float(est.uv[1] - lab.uv[1]),
                    "n_core_px": est.n_core_px, "core_radius_px": est.core_radius_px,
                })
            rows.append(rec)
            frames.append({"rgb": render.rgb, "depth": render.depth, "label": lab,
                           "regime": lab.regime.name,
                           "est_uv": est.uv if est is not None else None,
                           "T_world_optical": T, "q": q, "episode_id": ep})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- splits by EPISODE, 80/10/10 (contract §9) ---------------------------------------
    eps = sorted({r["episode_id"] for r in rows})
    perm = np.random.default_rng(args.seed + 1).permutation(len(eps))
    n_tr, n_va = int(0.8 * len(eps)), int(0.1 * len(eps))
    split_of = {}
    for i, j in enumerate(perm):
        split_of[eps[j]] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    for r in rows:
        r["split"] = split_of[r["episode_id"]]

    np.savez_compressed(
        out / "smoke.npz",
        rgb=np.stack([f["rgb"] for f in frames]),
        depth=np.stack([f["depth"] for f in frames]).astype(np.float16),
        point_cam_star=np.stack([f["label"].point_cam for f in frames]).astype(np.float32),
        uv_star=np.stack([f["label"].uv for f in frames]).astype(np.float32),
        regime=np.array([int(f["label"].regime) for f in frames], dtype=np.uint8),
        visible_fraction=np.array([f["label"].visible_fraction for f in frames], np.float32),
        position_weight=np.array([f["label"].position_weight for f in frames], np.float32),
        in_frustum=np.array([f["label"].in_frustum for f in frames], dtype=bool),
        T_world_optical=np.stack([f["T_world_optical"] for f in frames]).astype(np.float32),
        left_q=np.stack([f["q"] for f in frames]).astype(np.float32),
        episode_id=np.array([f["episode_id"] for f in frames], dtype=np.int32),
        K=K.astype(np.float32),
    )
    keys = sorted({k for r in rows for k in r})
    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    save_overlays(out / "overlays", frames, K)

    # --- report ---------------------------------------------------------------------------
    det = [r for r in rows if r["detected"] and r["regime_name"] == "CLEAR"]
    st = round_trip_stats(det)
    counts = {k: sum(r["regime_name"] == k for r in rows) for k in ("CLEAR", "PARTIAL", "HIDDEN")}
    n = len(rows)
    rngs = np.array([r["range_m"] for r in rows])
    bears = np.array([r["bearing_deg"] for r in rows])

    verdict = {
        "G1_p95_3d_mm": (st["p95_3d_mm"], GATES["G1_p95_3d_mm"]),
        "G2_med_3d_mm": (st["med_3d_mm"], GATES["G2_med_3d_mm"]),
        "G3_p95_bearing_deg": (st["p95_bearing_deg"], GATES["G3_p95_bearing_deg"]),
        "G4_p95_range_mm": (st["p95_range_mm"], GATES["G4_p95_range_mm"]),
        "G5_mean_du_px": (abs(st["mean_du_px"]), GATES["G5_mean_pixel_bias_px"]),
        "G5_mean_dv_px": (abs(st["mean_dv_px"]), GATES["G5_mean_pixel_bias_px"]),
    }
    print(f"\nP3 SMOKE DATASET  {n} frames / {len(eps)} episodes   ({skipped} draws abandoned)")
    print(f"  resolution   {IMG_W}x{IMG_H}  fx {K[0,0]:.4f}  half-FOV {labels.HALF_FOV_DEG:.1f} deg"
          + ("" if args.resolution is None else
             f"   <- OVERRIDE, pinned is {labels.IMAGE_WIDTH}x{labels.IMAGE_HEIGHT}"))
    print(f"  regime mix   CLEAR {counts['CLEAR']/n:.3f}  PARTIAL {counts['PARTIAL']/n:.3f}"
          f"  HIDDEN {counts['HIDDEN']/n:.3f}   (target 0.60 / 0.15 / 0.25 +-0.07)")
    print(f"  splits       " + "  ".join(
        f"{s} {sum(r['split']==s for r in rows)}" for s in ("train", "val", "test")))
    print(f"  detected     {sum(r['detected'] for r in rows)}/{n}"
          f"   ({sum(r['detected'] and r['regime_name']=='CLEAR' for r in rows)}/{counts['CLEAR']} of CLEAR)")
    print(f"  range m      min {rngs.min():.3f}  p5 {_pct(rngs,5):.3f}  med "
          f"{np.median(rngs):.3f}  p95 {_pct(rngs,95):.3f}  max {rngs.max():.3f}")
    print(f"  bearing deg  min {bears.min():.2f}  med {np.median(bears):.2f}  "
          f"p95 {_pct(bears,95):.2f}  max {bears.max():.2f}")
    print(f"  in v3 command box: {sum(r['in_command_box'] for r in rows)}/{n}")
    print(f"\n  ROUND TRIP on generated CLEAR frames (n={st['n']}):")
    print(f"    3-D      med {st['med_3d_mm']:.3f} mm   p95 {st['p95_3d_mm']:.3f} mm"
          f"   max {st['max_3d_mm']:.3f} mm     [P2 floor {P2['med_3d_mm']}/{P2['p95_3d_mm']}]")
    print(f"    bearing  med {st['med_bearing_deg']:.4f} deg  p95 {st['p95_bearing_deg']:.4f}"
          f"      [P2 {P2['med_bearing_deg']}/{P2['p95_bearing_deg']}]")
    print(f"    range    med {st['med_range_mm']:.3f} mm  p95 {st['p95_range_mm']:.3f} mm"
          f"      [P2 {P2['med_range_mm']}/{P2['p95_range_mm']}]")
    print(f"    pixel    mean du {st['mean_du_px']:+.4f}  dv {st['mean_dv_px']:+.4f} px"
          f"   median n_core {st['median_n_core_px']:.0f} px")
    print("\n  PRE-REGISTERED GATES")
    ok = True
    for name, (got, bar) in verdict.items():
        passed = got <= bar
        ok &= passed
        print(f"    {name:<22} {got:8.4f}  <=  {bar:7.4f}   {'PASS' if passed else 'FAIL'}")
    early = st["med_3d_mm"] > EARLY_ABORT_MED_MM
    print(f"    early-abort (med<={EARLY_ABORT_MED_MM} mm)  "
          f"{st['med_3d_mm']:8.4f}              {'FAIL' if early else 'PASS'}")
    print(f"\n  OVERALL: {'PASS' if ok and not early else 'FAIL'}")

    # --- depth-reduction method comparison, on the frames just generated ------------------
    print("\n  DEPTH REDUCTION -- same frames, method swapped (contract §6.2)")
    print(f"    {'method':<20}{'med 3-D mm':>12}{'p95 3-D mm':>12}{'med |range| mm':>16}{'med n_px':>10}")
    method_table = {}
    for m in depth_reduce.METHODS:
        mr = []
        for f in frames:
            if f["regime"] != "CLEAR":
                continue
            e = baseline_estimate.recover_point_cam(f["rgb"], f["depth"], K, RADIUS_M, method=m)
            if e is None:
                continue
            mr.append({"err_mm": float(np.linalg.norm(e.point_cam - f["label"].point_cam) * 1e3),
                       "range_err_mm": float(np.linalg.norm(e.point_cam) - f["label"].range_m) * 1e3,
                       "n_core_px": e.n_core_px})
        s = round_trip_stats(mr)
        method_table[m] = {k: v for k, v in s.items() if v == v or isinstance(v, int)}
        print(f"    {m:<20}{s['med_3d_mm']:12.3f}{s['p95_3d_mm']:12.3f}"
              f"{s['med_range_mm']:16.3f}{s['median_n_core_px']:10.0f}")

    (out / "report.json").write_text(json.dumps({
        "frames": n, "episodes": len(eps), "seed": args.seed, "skipped_draws": skipped,
        "resolution": f"{IMG_W}x{IMG_H}", "fx_px": float(K[0, 0]),
        "half_fov_deg": labels.HALF_FOV_DEG,
        "resolution_is_override": bool(args.resolution),
        "regime_counts": counts, "round_trip_clear": st, "gates": {
            k: {"value": v[0], "bar": v[1], "pass": bool(v[0] <= v[1])} for k, v in verdict.items()},
        "overall_pass": bool(ok and not early),
        "p2_reference": P2, "methods": method_table,
        "range_m": {"min": float(rngs.min()), "p5": _pct(rngs, 5), "median": float(np.median(rngs)),
                    "p95": _pct(rngs, 95), "max": float(rngs.max())},
        "bearing_deg": {"min": float(bears.min()), "median": float(np.median(bears)),
                        "p95": _pct(bears, 95), "max": float(bears.max())},
        "in_command_box": int(sum(r["in_command_box"] for r in rows)),
    }, indent=2))
    # --- contract test 11: no episode appears in more than one split ---------------------
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["episode_id"], set()).add(r["split"])
    leaked = {e: sp for e, sp in by_ep.items() if len(sp) > 1}
    assert not leaked, f"episode-level split integrity violated: {leaked}"
    print(f"\n  split integrity: {len(by_ep)} episodes, none spanning two splits  PASS")

    print(f"  wrote {out}/smoke.npz, manifest.csv, report.json, overlays/")
    return 0 if (ok and not early) else 1


if __name__ == "__main__":
    raise SystemExit(main())
