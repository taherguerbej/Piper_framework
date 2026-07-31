#!/usr/bin/env python
"""Multi-panel diagnosis figure: closed-loop vs open-loop, same axes.

`plot_deploy_log.py` gives the numbers; this gives the picture. Four stacked
panels sharing a time axis, so a feature in one trace can be read against the
same instant in the others:

  1. EE distance to target      — the symptom (divergence + vibration)
  2. barrier_defl               — REAL filter work (saturation removed)
  3. sat                        — benign qdot_max clamping, plotted separately
                                  because it swamps everything if summed in
  4. limiting barrier group     — which constraint was binding, as a step trace

    python tools/plot_loop_diagnosis.py cmp_sim.npz cmp_replay.npz --save diag.png
    python tools/plot_loop_diagnosis.py cmp_*.npz --zoom 15 25 --save zoom.png
"""

from __future__ import annotations

import argparse

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    raise SystemExit("matplotlib required: pip install matplotlib")


def label_for(path, d):
    hz = float(d["policy_hz"]) if "policy_hz" in d.files else float("nan")
    mode = str(d["mode"]) if "mode" in d.files else "?"
    kind = "OPEN-loop replay" if "replay" in mode else "CLOSED-loop policy"
    extra = "" if np.isnan(hz) else f", {hz:g} Hz"
    return f"{path}  [{kind}{extra}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--save", default="loop_diagnosis.png")
    ap.add_argument("--zoom", type=float, nargs=2, default=None,
                    metavar=("T0", "T1"), help="restrict to a time window")
    args = ap.parse_args()

    data = [(p, np.load(p, allow_pickle=False)) for p in args.logs]
    names = None
    for _, d in data:
        if "group_names" in d.files:
            names = [str(s) for s in d["group_names"]]
            break
    names = names or []

    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 2, 1.6]})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for k, (path, d) in enumerate(data):
        c = colors[k % len(colors)]
        t = np.asarray(d["t"])
        m = np.ones_like(t, dtype=bool)
        if args.zoom:
            m = (t >= args.zoom[0]) & (t <= args.zoom[1])
        lab = label_for(path, d)

        axes[0].plot(t[m], np.asarray(d["ee_dist"])[m], lw=1.3, color=c, label=lab)
        axes[1].plot(t[m], np.asarray(d["barrier_defl"])[m], lw=1.0, color=c)
        axes[2].plot(t[m], np.asarray(d["sat"])[m], lw=1.0, color=c)
        if "limiting_group" in d.files:
            g = np.asarray(d["limiting_group"])[m]
            # jitter each run slightly so overlapping step traces stay readable
            axes[3].plot(t[m], g + 0.12 * k, lw=1.4, color=c, drawstyle="steps-post")

    axes[0].set_ylabel("right-EE distance\nto target [m]")
    axes[0].set_title("Closed-loop vs open-loop: symptom, filter work, saturation, "
                      "binding constraint", fontsize=11)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].set_ylabel("barrier_defl\n[rad/s]  (real filter work)")
    axes[2].set_ylabel("sat [rad/s]\n(qdot_max clamp, benign)")
    axes[3].set_ylabel("limiting\nbarrier group")
    axes[3].set_xlabel("t [s]")
    if names:
        axes[3].set_yticks(range(len(names)))
        axes[3].set_yticklabels(names, fontsize=7)
    for a in axes:
        a.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.save, dpi=130)
    print(f"[plot_loop_diagnosis] wrote {args.save}")

    # a compact text summary alongside, so the figure is never read alone
    print("\nper-run summary (post first-convergence where applicable):")
    for path, d in data:
        dist = np.asarray(d["ee_dist"])
        bar = np.asarray(d["barrier_defl"])
        sat = np.asarray(d["sat"])
        print(f"  {path:<24} min {dist.min():.4f} m  final {dist[-1]:.4f} m  "
              f"barrier med {np.median(bar):.4f}  sat med {np.median(sat):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
