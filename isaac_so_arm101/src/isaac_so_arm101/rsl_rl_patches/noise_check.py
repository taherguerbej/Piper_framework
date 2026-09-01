"""End-of-training check for the clipped-action noise runaway (Stage 3k).

Reads the per-dimension exploration noise this package already logs and prints a plain
warning if any dimension has climbed back up off its own floor -- the signature of the
runaway documented in :mod:`~isaac_so_arm101.rsl_rl_patches.noise_std` and
`HANDOFF_stage3i_v5s_collapse_2026-08-29.md`.

**It prints. It never raises, never blocks, and never changes training.**

THE STATISTIC, AND WHY IT IS NOT THE CROSS-DIMENSION SPREAD
-----------------------------------------------------------
The obvious check -- spread of the six final values, `max/min` -- does not separate, and
on the runs on disk it is worse than useless:

    run                          final spread   rise   has the runaway?
    3j_entropy0 (entropy_coef=0)      173.51     1.01   NO  (sigma collapsed to 0.001-0.016)
    3j_ceiling  (the fix working)       9.46     1.31   NO  (d1 held flat by the ceiling)
    v5-S standard @399 (SHIPPED)        6.22     1.47   not yet
    v5-R baseline (harmless)            6.91     3.55   yes
    v5-S collapse run @1499            19.38     4.41   yes
    v5-R j5clip                        27.32     8.31   yes

The **highest** spread on disk belongs to the run with the **least** noise -- five dims at
0.001-0.016 make `max/min` enormous. Spread also fires on the shipped checkpoint and on the
arm where the ceiling *fixed* the problem. It measures anisotropy, and an anisotropic policy
is normal.

What is not normal is a dimension whose sigma **grows while the policy converges**. Healthy
dims decay from `init_noise_std` and stay down; the runaway dim turns around and climbs
linearly and without bound. So the statistic is, per dimension,

    rise = final_std / min_std_over_the_run

which is 1.00-1.47 on every quiet run above and 3.24-9.10 on every run with the runaway --
an empty gap between 1.47 and 3.24. The threshold sits at **2.0**, roughly centred in it.

Two guards, both from that same table: a dimension is ignored unless its final std is at
least `MIN_FINAL_STD` (a dim that decayed to 0.002 and recovered to 0.006 is noise, not a
runaway -- this is what keeps `3j_entropy0` quiet), and no verdict is reported from fewer
than `MIN_POINTS` checkpoints, since a rise needs a history to be visible in.

Usage:

    # automatic -- printed at the end of every training run by noise_std.py
    # manual, on any run directory that has model_*.pt (works on runs predating the logging)
    python -m isaac_so_arm101.rsl_rl_patches.noise_check logs/rsl_rl/<experiment>/<run>
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

#: A dimension is flagged when its final std is this multiple of its own minimum.
RISE_THRESHOLD = 2.0
#: Dimensions quieter than this at the end are ignored -- too small to matter.
MIN_FINAL_STD = 0.05
#: Fewer points than this cannot show a rise; report no verdict rather than a wrong one.
MIN_POINTS = 3


@dataclass
class Report:
    """What the check found. `flagged` is the only thing a caller needs to branch on."""

    iters: list[int] = field(default_factory=list)
    final: list[float] = field(default_factory=list)
    floor: list[float] = field(default_factory=list)
    rise: list[float] = field(default_factory=list)
    flagged: list[int] = field(default_factory=list)
    spread: float = float("nan")
    verdict: bool = False  # False when there was not enough history to judge

    @property
    def n_points(self) -> int:
        return len(self.iters)


def analyse(history) -> Report:
    """`history` is an iterable of `(iteration, per-dim std)`, oldest first."""
    points = [(int(it), [float(abs(v)) for v in vec]) for it, vec in history]
    points.sort(key=lambda p: p[0])
    rep = Report(iters=[it for it, _ in points])
    if not points:
        return rep

    n_dims = len(points[-1][1])
    rep.final = list(points[-1][1])
    rep.floor = [min(vec[i] for _, vec in points if len(vec) > i) for i in range(n_dims)]
    rep.rise = [f / fl if fl > 0 else float("inf") for f, fl in zip(rep.final, rep.floor)]
    if min(rep.final) > 0:
        rep.spread = max(rep.final) / min(rep.final)

    if len(points) < MIN_POINTS:
        return rep  # verdict stays False: not enough history to judge
    rep.verdict = True
    rep.flagged = [
        i
        for i in range(n_dims)
        if rep.rise[i] >= RISE_THRESHOLD and rep.final[i] >= MIN_FINAL_STD
    ]
    return rep


def format_report(rep: Report, label: str = "") -> str:
    """Plain text, no colour, no traceback. Always shows the numbers."""
    head = f"[noise-std check] {label}".rstrip()
    if not rep.iters:
        return f"{head}\n  no per-dimension noise history -- nothing to check."
    lines = [
        head,
        f"  {rep.n_points} checkpoints over iterations {rep.iters[0]}-{rep.iters[-1]}"
        + (f"; cross-dim spread {rep.spread:.2f} (context only, not the criterion)"
           if rep.spread == rep.spread else ""),
        f"  {'dim':>5} {'final':>9} {'floor':>9} {'rise':>7}",
    ]
    for i, (f, fl, r) in enumerate(zip(rep.final, rep.floor, rep.rise)):
        mark = "  <-- RUNAWAY" if i in rep.flagged else ""
        lines.append(f"  {'d' + str(i):>5} {f:>9.4f} {fl:>9.4f} {r:>7.2f}{mark}")
    if not rep.verdict:
        lines.append(
            f"  no verdict: needs at least {MIN_POINTS} checkpoints to see a rise."
        )
    elif rep.flagged:
        dims = ", ".join(f"d{i}" for i in rep.flagged)
        lines.append(
            f"  WARNING: {dims} grew >= {RISE_THRESHOLD:.1f}x above its own floor while "
            f"training converged.\n"
            "  That is the clipped-action noise runaway (HANDOFF_stage3i_v5s_collapse_"
            "2026-08-29.md).\n"
            "  It does NOT invalidate this run -- v5-R has it and never collapsed. Check "
            "whether\n"
            "  that joint's RMS |a| approaches 1, and bound it with RSL_RL_STD_CEILING if "
            "you need to.\n"
            "  Do NOT respond by tightening the action clip: that makes it faster (3i "
            "S3.3)."
        )
    else:
        lines.append("  OK: no dimension grew back off its floor.")
    return "\n".join(lines)


def from_run_dir(run_dir: str):
    """`(iteration, std vector)` for every `model_*.pt` in a run directory."""
    import torch  # local: keeps the pure analysis importable without torch

    out = []
    files = glob.glob(os.path.join(run_dir, "model_*.pt"))
    for f in sorted(files, key=lambda p: int(re.search(r"model_(\d+)\.pt", p).group(1))):
        it = int(re.search(r"model_(\d+)\.pt", f).group(1))
        sd = torch.load(f, map_location="cpu", weights_only=False)["model_state_dict"]
        if "std" in sd:
            vec = sd["std"].detach().abs().flatten().tolist()
        elif "log_std" in sd:
            vec = sd["log_std"].detach().exp().flatten().tolist()
        else:
            continue
        out.append((it, vec))
    return out


def main(argv=None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__.strip().splitlines()[-1].strip())
        return 2
    for run_dir in args:
        rep = analyse(from_run_dir(run_dir))
        print(format_report(rep, label=run_dir))
        print()
    return 0  # never non-zero on a finding: this is a warning, not a gate


if __name__ == "__main__":
    raise SystemExit(main())
