"""Predict a static_depth_test.py run offline -- no Isaac, no GPU, ~50 ms.

Why this exists: an Isaac run costs ~2 minutes of GPU and cannot be done while anything
else is using the card. This reproduces the pixel arithmetic of CHECK 1/4/5 in plain
numpy, so a control can be sized (how many degrees do I need to clear the gate?) and
sanity-checked before spending the GPU on it.

Validated 2026-08-17 against two live runs: the composed camera poses reproduce their
CHECK 1 to 1e-6 m, and the predicted "truth" pixels matched the live 5-degree control to
0.01 px (169.81 / 198.67 / 148.97 / 228.86 / 115.70). Trust it for sizing; it is NOT a
substitute for the render -- it knows nothing about occlusion, exposure or the annotator,
which is exactly what sank the urdf-vs-preflip control (see the report).

    .venv/bin/python scripts/analysis/predict_mount_error.py            # sweep nudge angles
    .venv/bin/python scripts/analysis/predict_mount_error.py --place preflip

The link6 PhysX pose is hardcoded from the recorded passing run -- the arms are static at
DUAL_PIPER_CFG defaults, so it is a constant. Re-read it off CHECK 1 if the defaults ever
change.
"""

from __future__ import annotations

import argparse

import numpy as np

# link6 pose at DUAL_PIPER_CFG defaults, verbatim from CHECK 1 of the passing run.
LINK6_POS = np.array([0.048184, 0.074746, 0.5657])
LINK6_QUAT = np.array([-0.850187, -0.120694, -0.219008, 0.463305])  # wxyz

# Must stay in sync with static_depth_test.py's MOUNTS.
MOUNTS = {
    "urdf": (np.array([-0.08374, 0.001113, 0.035]),
             np.array([0.92388, 0.0, 0.0, -0.382683])),
    "preflip": (np.array([-0.079498, 0.005355, 0.061]),
                np.array([0.653282, -0.653282, 0.270597, -0.270597])),
}

# Must stay in sync with static_depth_test.py's SPHERES / intrinsics / gates.
SPHERES = [("red", (0.0, 0.0, 0.40)), ("green", (0.15, -0.12, 0.60)),
           ("blue", (-0.15, -0.12, 0.80)), ("yellow", (0.30, 0.12, 0.60)),
           ("magenta", (-0.30, 0.12, 0.60)), ("white", (0.0, 0.0, -0.40))]
FX = FY = 112.0878
CX, CY = 160.0, 120.0
WIDTH, HEIGHT = 320, 240
PIXEL_GATE = 5.0


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qmat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def compose(pos, quat):
    """link6 (x) mount -> world, matching isaaclab.combine_frame_transforms."""
    return LINK6_POS + qmat(LINK6_QUAT) @ pos, qmul(LINK6_QUAT, quat)


def nudge_mount(base: str, deg: float, mm: float):
    bp, bq = MOUNTS[base]
    h = np.radians(deg) / 2.0
    return bp + qmat(bq)[:, 0] * (mm * 1e-3), qmul(bq, np.array([np.cos(h), 0.0, np.sin(h), 0.0]))


def report(spawn_name: str, place_pos, place_quat, label: str) -> None:
    cp, cq = compose(*MOUNTS[spawn_name])
    pp, pq = compose(place_pos, place_quat)
    r_spawn, r_place = qmat(cq), qmat(pq)
    ang = 2 * np.degrees(np.arccos(np.clip(abs(cq @ pq), -1.0, 1.0)))
    print(f"\n{label}  -> injected {np.linalg.norm(pp - cp)*1e3:.4f} mm, {ang:.4f} deg")

    worst, all_in = 0.0, True
    for name, p_opt in SPHERES:
        x, y, z = p_opt
        p_world = pp + r_place @ np.array(p_opt)
        p_cam = r_spawn.T @ (p_world - cp)
        u_pred, v_pred = (FX*x/z + CX, FY*y/z + CY) if z > 0 else (np.nan, np.nan)
        if p_cam[2] <= 1e-6:
            print(f"   {name:8s} pred ({u_pred:7.2f},{v_pred:7.2f})  "
                  f"BEHIND the spawn lens, optical z {p_cam[2]:+.3f} m")
            continue
        u_t, v_t = FX*p_cam[0]/p_cam[2] + CX, FY*p_cam[1]/p_cam[2] + CY
        in_frame = 0 <= u_t < WIDTH and 0 <= v_t < HEIGHT
        all_in &= in_frame
        gap = np.hypot(u_t - u_pred, v_t - v_pred) if z > 0 else np.nan
        if z > 0:
            worst = max(worst, gap)
        print(f"   {name:8s} pred ({u_pred:7.2f},{v_pred:7.2f})  "
              f"truth ({u_t:7.2f},{v_t:7.2f})  gap {gap:6.2f} px  "
              f"{'in frame' if in_frame else 'OFF-FRAME'}")
    print(f"   worst gap {worst:.2f} px vs {PIXEL_GATE} px gate -> "
          f"{'gates FIRE' if worst > PIXEL_GATE else 'gates stay SILENT'}; "
          f"every visible sphere in frame: {all_in}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spawn", default="urdf", choices=sorted(MOUNTS))
    ap.add_argument("--place", default="nudge", choices=[*sorted(MOUNTS), "nudge"])
    ap.add_argument("--nudge-deg", type=float, nargs="*", default=[2.0, 5.0, 10.0])
    ap.add_argument("--nudge-mm", type=float, default=0.0)
    a = ap.parse_args()

    if a.place == "nudge":
        for deg in a.nudge_deg:
            pos, quat = nudge_mount(a.spawn, deg, a.nudge_mm)
            report(a.spawn, pos, quat, f"--place-mount nudge --nudge-deg {deg}")
    else:
        report(a.spawn, *MOUNTS[a.place], f"--place-mount {a.place}")


if __name__ == "__main__":
    main()
