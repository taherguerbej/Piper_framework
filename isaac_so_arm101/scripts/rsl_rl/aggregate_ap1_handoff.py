"""AP-1 B.6 -- the three-phase hand-off, both J6 configurations.

RECOVER (OSC, A = 0.30) from a random step -> return J6 to v5-S's value in the null space of the
pointing task -> hand back to v5-S. The J6-LOCKED run is the control: its return phase has nothing
to return, so the difference between the two is what the J6 return costs.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "p3_results/ap1_osc"
SEEDS = [12345, 12346, 12347]


def span(v):
    v = [x for x in v if x == x]
    return (min(v), max(v)) if v else (float("nan"),) * 2


f3 = lambda s: f"{s[0]:.3f}-{s[1]:.3f}"
f1 = lambda s: f"{s[0]:.1f}-{s[1]:.1f}"
rows = []
for j6 in ("free", "locked"):
    rs = []
    for s in SEEDS:
        p = OUT / f"handoff_j6{j6}_seed{s}" / "ap1_osc.json"
        if p.exists():
            rs.append(json.loads(p.read_text()))
    if not rs:
        continue
    h = [r["handoff"] for r in rs]
    g = lambda k: [x[k] for x in h]
    # per-step recovery curve of v5-S after the hand-back, from the dumps
    curves = []
    for s in SEEDS:
        f = OUT / f"handoff_j6{j6}_seed{s}" / "per_env.npz"
        if not f.exists():
            continue
        z = np.load(f); th = z["theta_deg"]; src = z["src"]
        i_back = int(np.nonzero(src == 0)[0][np.searchsorted(np.nonzero(src == 0)[0], int(np.nonzero(src != 0)[0][-1]))]) if (src != 0).any() else 0
        curves.append((th, i_back))
    rows.append({
        "j6": j6, "n": len(rs),
        "recover_start": span([r["recover_start"] for r in h]),
        "j6_return_steps_med": span(g("j6_return_steps_med")), "j6_return_steps_p90": span(g("j6_return_steps_p90")),
        "j6_return_converged": span(g("j6_return_frac_converged")),
        "point_dist_med": span(g("pointing_disturbance_deg_med_during_return")),
        "point_dist_p95": span(g("pointing_disturbance_deg_p95_during_return")),
        "point_at_handback": span(g("pointing_deg_at_handback")),
        "tight30": span(g("tight_next30")), "tight100": span(g("tight_next100")),
        "recovered_in_30": span(g("frac_envs_recovered_in_30")), "tight_at_30": span(g("frac_envs_tight_at_30")),
        "steady": span(g("tight_steady_state_ref")),
        "recover_tight": span([r["tight_lt15_frac"] for r in rs]),
        "recover_drift_p90": span([r["range_drift_rel_p90"] for r in rs]),
    })

L = ["| J6 | n | RECOVER tight<15 | RECOVER drift p90 | J6 return steps med / p90 | converged | pointing during return med / p95 deg | pointing at hand-back deg |",
     "|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['j6']} | {r['n']} | {f3(r['recover_tight'])} | {f3(r['recover_drift_p90'])} | "
             f"{f1(r['j6_return_steps_med'])} / {f1(r['j6_return_steps_p90'])} | {f3(r['j6_return_converged'])} | "
             f"{f1(r['point_dist_med'])} / {f1(r['point_dist_p95'])} | {f1(r['point_at_handback'])} |")
L += ["", "| J6 | v5-S tight next 30 | next 100 | steady-state ref | envs tight within 30 steps | envs tight AT step 30 | bar |",
      "|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['j6']} | {f3(r['tight30'])} | {f3(r['tight100'])} | {f3(r['steady'])} | "
             f"{f3(r['recovered_in_30'])} | {f3(r['tight_at_30'])} | >= 0.95 |")
txt = "\n".join(L)
(OUT / "handoff.md").write_text(txt + "\n")
(OUT / "handoff.json").write_text(json.dumps(rows, indent=2, default=list))
print(txt)
