#!/usr/bin/env python
"""Diff two run logs: open-loop replay vs closed-loop deploy.

Both loops write the shared schema from `oscbf/dual_arm/run_log.py`, so the same
field names exist in both files and can be overlaid directly.

    python tools/compare_runs.py --a replay.npz --b deploy.npz --save cmp.png

PANEL 1 is the primary plot: per-joint q and q_des against the 90% envelope. The
whole diagnosis rests on where q_des sits relative to those dashed lines — if the
target is outside the envelope the controller can never arrive, and everything
else (saturation, barrier work, vibration) follows from that.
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

JOINTS = [f"L j{i+1}" for i in range(6)] + [f"R j{i+1}" for i in range(6)]
AT_ENVELOPE = 1e-3      # margin below which a joint counts as "on the boundary"


def envelope(factor=0.9):
    """90% envelope bounds, computed the same way the CBF and Isaac Lab do."""
    from oscbf.core.manipulator import load_piper
    r = load_piper(with_collision=True)
    lo, hi = np.asarray(r.joint_lower_limits), np.asarray(r.joint_upper_limits)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * factor
    return np.concatenate([mid - half] * 2), np.concatenate([mid + half] * 2)


def load(path):
    d = np.load(path, allow_pickle=False)
    missing = [k for k in ("t", "q", "q_des", "sat", "barrier_defl") if k not in d.files]
    if missing:
        raise SystemExit(f"{path}: missing fields {missing} — was it written by "
                         "run_log.RunLogger? Re-run with --log.")
    return d


def summarise(name, d, elo, ehi):
    t, q, qd = np.asarray(d["t"]), np.asarray(d["q"]), np.asarray(d["q_des"])
    print(f"\n=== {name} ===")
    mode = str(d["mode"]) if "mode" in d.files else "?"
    loop = str(d["loop"]) if "loop" in d.files else "?"
    print(f"  {len(t)} steps, {t[-1]:.1f} s   mode={mode}  loop={loop}")

    margin = np.minimum(q - elo, ehi - q)
    at_env = (margin < AT_ENVELOPE).mean(axis=0) * 100.0
    out_des = ((qd < elo) | (qd > ehi)).mean(axis=0) * 100.0
    pinned = [f"{JOINTS[j]} {at_env[j]:.0f}%" for j in range(12) if at_env[j] > 1]
    outside = [f"{JOINTS[j]} {out_des[j]:.0f}%" for j in range(12) if out_des[j] > 1]
    print(f"  joints AT envelope (>1% of steps): {', '.join(pinned) or 'none'}")
    print(f"  q_des OUTSIDE envelope (>1%):      {', '.join(outside) or 'none'}")

    bd = np.asarray(d["barrier_defl"])
    print(f"  barrier_defl  median {np.median(bd):.4f}   max {bd.max():.4f}")
    if "action" in d.files:
        a = np.abs(np.asarray(d["action"]))
        if np.isfinite(a).any():
            print(f"  |action|      max {np.nanmax(a):.2f}   "
                  f"99th pct {np.nanpercentile(a, 99):.2f}   "
                  f"(action space is +/-1)")
        else:
            print("  |action|      n/a (open loop, no policy)")
    if "limiting_group" in d.files and "group_names" in d.files:
        names = [str(s) for s in d["group_names"]]
        g = np.asarray(d["limiting_group"])
        jl = names.index("joint_limit") if "joint_limit" in names else -1
        hit = np.flatnonzero(g == jl)
        print(f"  first joint_limit-bound at: "
              + (f"t = {t[hit[0]]:.2f} s" if hit.size else "never"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="run A (e.g. open-loop replay)")
    ap.add_argument("--b", required=True, help="run B (e.g. closed-loop deploy)")
    ap.add_argument("--save", default="compare_runs.png")
    ap.add_argument("--factor", type=float, default=0.9)
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    elo, ehi = envelope(args.factor)
    for nm, d in ((args.a, A), (args.b, B)):
        summarise(nm, d, elo, ehi)

    fig = plt.figure(figsize=(16, 20))
    gs = fig.add_gridspec(6, 4, height_ratios=[2.2, 2.2, 2.2, 1.5, 1.5, 1.2],
                          hspace=0.45, wspace=0.25)

    # ---- PANEL 1: per-joint q and q_des vs envelope (12 subplots) ---------
    for j in range(12):
        ax = fig.add_subplot(gs[j // 4, j % 4])
        for d, c, lab in ((A, "tab:blue", "A"), (B, "tab:red", "B")):
            t = np.asarray(d["t"])
            ax.plot(t, np.asarray(d["q"])[:, j], color=c, lw=1.1, label=f"{lab} q")
            ax.plot(t, np.asarray(d["q_des"])[:, j], color=c, lw=0.9, ls=":",
                    alpha=0.8, label=f"{lab} q_des")
        ax.axhline(elo[j], color="k", ls="--", lw=0.8)
        ax.axhline(ehi[j], color="k", ls="--", lw=0.8)
        ax.set_title(JOINTS[j], fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        if j == 0:
            ax.legend(fontsize=6, ncol=2)
    fig.text(0.5, 0.905,
             "Panel 1 — per-joint q (solid) and q_des (dotted) vs the 90% "
             "envelope (dashed).  A = blue, B = red.",
             ha="center", fontsize=11)

    # ---- PANEL 2: |action| histogram --------------------------------------
    ax = fig.add_subplot(gs[3, 0:2])
    for d, c, lab in ((A, "tab:blue", args.a), (B, "tab:red", args.b)):
        if "action" in d.files:
            a = np.abs(np.asarray(d["action"])).ravel()
            a = a[np.isfinite(a)]
            if a.size:
                ax.hist(a, bins=60, alpha=0.55, color=c, label=lab)
    ax.axvline(1.0, color="k", ls="--", lw=1.4)
    ax.text(1.02, ax.get_ylim()[1] * 0.9, "action space limit  |a| = 1",
            fontsize=8, va="top")
    ax.set_xlabel("|action|"); ax.set_ylabel("count")
    ax.set_title("Panel 2 — raw action magnitude", fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.25)

    # ---- PANEL 3: EE distance --------------------------------------------
    ax = fig.add_subplot(gs[3, 2:4])
    for d, c, lab in ((A, "tab:blue", args.a), (B, "tab:red", args.b)):
        if "ee_dist" in d.files:
            ax.plot(np.asarray(d["t"]), np.asarray(d["ee_dist"]), color=c,
                    lw=1.2, label=lab)
    ax.set_xlabel("t [s]"); ax.set_ylabel("EE dist [m]")
    ax.set_title("Panel 3 — right-EE distance to target", fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.25)

    # ---- PANEL 4: sat and barrier_defl (log y — B is ~30x A) -------------
    ax = fig.add_subplot(gs[4, 0:4])
    for d, c, lab in ((A, "tab:blue", args.a), (B, "tab:red", args.b)):
        t = np.asarray(d["t"])
        ax.semilogy(t, np.maximum(np.asarray(d["sat"]), 1e-6), color=c, lw=1.0,
                    label=f"{lab} sat")
        ax.semilogy(t, np.maximum(np.asarray(d["barrier_defl"]), 1e-6), color=c,
                    lw=1.0, ls="--", label=f"{lab} barrier_defl")
    ax.set_xlabel("t [s]"); ax.set_ylabel("rad/s (log)")
    ax.set_title("Panel 4 — saturation (solid) vs real barrier work (dashed). "
                 "Log axis: the two runs differ by ~30x.", fontsize=10)
    ax.legend(fontsize=7, ncol=4); ax.grid(alpha=0.25, which="both")

    # ---- PANEL 5: limiting group strips -----------------------------------
    ax = fig.add_subplot(gs[5, 0:4])
    names = None
    for d in (A, B):
        if "group_names" in d.files:
            names = [str(s) for s in d["group_names"]]
            break
    for k, (d, c, lab) in enumerate(((A, "tab:blue", args.a), (B, "tab:red", args.b))):
        if "limiting_group" not in d.files:
            continue
        ax.plot(np.asarray(d["t"]), np.asarray(d["limiting_group"]) + 0.08 * k,
                color=c, lw=1.6, drawstyle="steps-post", label=lab)
    if names:
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("t [s]")
    ax.set_title("Panel 5 — limiting barrier group", fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.25)

    fig.savefig(args.save, dpi=110, bbox_inches="tight")
    print(f"\n[compare_runs] wrote {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
