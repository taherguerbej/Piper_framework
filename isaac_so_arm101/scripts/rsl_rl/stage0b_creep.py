#!/usr/bin/env python3
"""STAGE-0b item D -- classify the right-arm creep from one cell's logs.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0b_creep.py CELL

Pre-registered classification (operator, 2026-09-09):
  creep with NO contact or proximity, correlating with sustained left-arm motion -> solver coupling;
  contact or proximity co-occurring                                              -> self-collision.
If the logs cannot separate the two, this says so rather than claiming a mechanism.

WHAT THE LOGS CAN AND CANNOT SEE. `inter_all_min` is the minimum distance over ALL left x right BODY
ORIGIN pairs -- origins, not surfaces, so it is an upper bound on true clearance and a link can be in
contact while its origin is far. The asset is built with `activate_contact_sensors=False`
(`robots/dual_piper/dual_piper.py`), so there is NO contact force anywhere in these logs. A negative
proximity result therefore CANNOT rule self-collision out; it can only fail to support it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BAR = 0.01


def main() -> int:
    cell = Path(sys.argv[1])
    j = json.loads((cell / "ap1_osc.json").read_text()); z = np.load(cell / "per_env.npz")
    QR, QRC, QL = z["q_right"], z["q_right_cmd"], z["q_left"]
    T, N, _ = QR.shape
    inter = z["inter_all_min"] if "inter_all_min" in z.files else None
    cbf = z["cbf_env"] if "cbf_env" in z.files else None
    drift = np.abs(QR - QR[0]).max(axis=2)                     # (T, N)
    final = drift.max(0)
    creep = final > BAR
    lspeed = np.abs(np.diff(QL, axis=0)).max(2)                # (T-1, N) left per-step joint motion
    print(f"STAGE-0b item D -- {cell.name}: {T} steps x {N} envs")
    print(f"  q_right_cmd bitwise constant: {bool(np.all(QRC == QRC[0]))}")
    print(f"  envs over the {BAR} rad bar: {int(creep.sum())}/{N} ({creep.mean():.3f});  max drift {final.max():.4f} rad")
    if not creep.any():
        print("  no creep env in this cell -- nothing to classify"); return 0
    print(f"\n| env | max drift | step of onset | left speed at onset (rad/step) | left speed, quiet envs | "
          f"inter-arm min ALL links (m) | at onset | CBF activity at onset |")
    print("|" + "---|" * 8)
    quiet = ~creep
    for n in np.nonzero(creep)[0]:
        d = drift[:, n]; on = int(np.argmax(d > 0.002)) if (d > 0.002).any() else 0
        w = slice(max(on - 5, 0), min(on + 15, T - 1))
        ls = float(np.mean(lspeed[w, n])) if on < T - 1 else float("nan")
        lq = float(np.mean(lspeed[w][:, quiet])) if quiet.any() else float("nan")
        im = float(inter[:, n].min()) if inter is not None else float("nan")
        io = float(inter[w, n].min()) if inter is not None else float("nan")
        cb = float(np.mean(cbf[w, n])) if cbf is not None else float("nan")
        print(f"| {n} | {final[n]:.4f} | {on} | {ls:.4f} | {lq:.4f} | {im:.3f} | {io:.3f} | {cb:.3f} |")
    # the two population comparisons the classification rests on
    ls_c = np.nanmean([np.mean(lspeed[:, n]) for n in np.nonzero(creep)[0]])
    ls_q = np.nanmean([np.mean(lspeed[:, n]) for n in np.nonzero(quiet)[0]])
    print(f"\n  mean left-arm speed  creep envs {ls_c:.4f} vs quiet envs {ls_q:.4f} rad/step  "
          f"(ratio {ls_c/max(ls_q,1e-9):.2f}x)")
    if inter is not None:
        mn_c = np.min([inter[:, n].min() for n in np.nonzero(creep)[0]])
        mn_q = np.min([inter[:, n].min() for n in np.nonzero(quiet)[0]])
        print(f"  min all-link ORIGIN distance  creep envs {mn_c:.3f} m vs quiet envs {mn_q:.3f} m")
        print(f"  -> proximity {'DOES NOT' if mn_c > 0.05 else 'MAY'} co-occur with the creep at the origin level")
    print(f"\n  drift growth: is it still growing at the end? "
          f"|q[-1] - q[-30]| max over creep envs = {np.abs(QR[-1] - QR[-30])[creep].max():.5f} rad")
    print("\n  NOTE: origins are not surfaces and there are no contact sensors in this asset, so a large\n"
          "  origin distance cannot rule self-collision out -- see this file's docstring.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
