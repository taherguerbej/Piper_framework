"""AP-1c close, task 3: the executor-feasibility map, and j4 time-at-bound aware vs unaware.

The map. `v_tan = A*vmax*(cos(phase)*rt + sin(phase)*up)`, so the orbit phase IS the commanded direction
in the camera's local tangent basis (rt ~ horizontal against world z, up ~ vertical). Binning the executed
/ commanded ratio by phase therefore answers "pushing which way on the viewing sphere is blocked, and by
which joint" -- the feasibility structure a policy would live in, which is the result, not the orbit.
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "p3_results/ap1c"
SEEDS = [12345, 12346, 12347]
NB = 12


def at_bound(d, tol):
    z = np.load(d / "per_env.npz"); i0 = int(z["ctrl_start"]); q = z["q_left"][i0:]
    lo, hi = z["limits_lo"], z["limits_hi"]
    m = np.minimum(q - lo[None, None], hi[None, None] - q)
    return (m < tol).mean((0, 1)), (m[150:] < tol).mean((0, 1))


rows = {}
for tag, pre in (("unaware", "j6free_A0.30_seed"), ("wall-aware", "wall_j6free_A0.30_seed")):
    per = []
    for s in SEEDS:
        d = OUT / f"{pre}{s}"
        if not (d / "per_env.npz").exists():
            continue
        a02, l02 = at_bound(d, 0.02); a05, l05 = at_bound(d, 0.05)
        r = json.loads((d / "ap1_osc.json").read_text())
        e = {"seed": s, "j4_002_all": float(a02[3]), "j4_002_late": float(l02[3]),
             "j4_005_all": float(a05[3]), "j4_005_late": float(l05[3]),
             "per_joint_005_late": l05.tolist(), "tight": r["tight_lt15_frac"],
             "recover": r.get("frac_partial_start_reaching_CLEAR_in_1rev"), "in_view": r["in_view_frac"],
             "inter_arm": r["inter_arm_min_m"], "wall": r.get("wall_exec")}
        per.append(e)
    rows[tag] = per

sp = lambda v: (min(v), max(v))
L = ["### j4 time-at-bound and the co-primaries, wall-aware vs unaware (A = 0.30 free, K = 3, 3 seeds)", "",
     "| executor | j4 < 0.02 rad of bound | j4 < 0.05 rad | j4 < 0.05, after step 150 | tight<15 | in_view | inter-arm min | recovery in 1 rev |",
     "|---|---|---|---|---|---|---|---|"]
f = lambda t: f"{t[0]:.3f}-{t[1]:.3f}"
for tag, per in rows.items():
    if not per:
        continue
    g = lambda k: [p[k] for p in per]
    L.append(f"| {tag} | {f(sp(g('j4_002_all')))} | {f(sp(g('j4_005_all')))} | {f(sp(g('j4_005_late')))} | "
             f"{f(sp(g('tight')))} | {f(sp(g('in_view')))} | {f(sp(g('inter_arm')))} | {f(sp(g('recover')))} |")

# ---- the map
maps = {}
for s in SEEDS:
    d = OUT / f"wall_j6free_A0.30_seed{s}"
    if not (d / "wall_exec.npz").exists():
        continue
    w = np.load(d / "wall_exec.npz")
    ph = w["phase"]; rr = w["ratio"]; de = w["dir_err_deg"]; wj = w["wall_joint"]      # (T,N) & (T,N,6)
    b = np.clip((ph / (2 * np.pi) * NB).astype(int), 0, NB - 1)
    m = []
    for k in range(NB):
        sel = b == k
        if not sel.any():
            continue
        m.append({"bin_deg": (k * 360 / NB, (k + 1) * 360 / NB), "ratio_mean": float(rr[sel].mean()),
                  "ratio_p05": float(np.percentile(rr[sel], 5)), "blocked": float((rr[sel] < 0.5).mean()),
                  "dir_err_med": float(np.median(de[sel])),
                  "wall_joint": wj[sel].mean(0).tolist()})
    maps[s] = m
if maps:
    m0 = maps[SEEDS[0]]
    L += ["", "### The feasibility map — commanded direction on the viewing sphere (orbit phase, local tangent basis)", "",
          "phase 0 deg = +rt (horizontal, perpendicular to world z); 90 deg = +up. Spans over 3 seeds.", "",
          "| phase bin | executed/commanded (mean) | p05 | frac < 0.5 | direction error med | dominant wall joint (frac of steps) |",
          "|---|---|---|---|---|---|"]
    for k in range(len(m0)):
        rm = sp([maps[s][k]["ratio_mean"] for s in maps]); bl = sp([maps[s][k]["blocked"] for s in maps])
        dm = sp([maps[s][k]["dir_err_med"] for s in maps])
        wjm = np.mean([maps[s][k]["wall_joint"] for s in maps], axis=0)
        j = int(np.argmax(wjm))
        L.append(f"| {m0[k]['bin_deg'][0]:.0f}-{m0[k]['bin_deg'][1]:.0f} | {f(rm)} | "
                 f"{f(sp([maps[s][k]['ratio_p05'] for s in maps]))} | {f(bl)} | {f(dm)} | j{j+1} ({wjm[j]:.2f}) |")
txt = "\n".join(L)
(OUT / "wall_map.md").write_text(txt + "\n")
(OUT / "wall_map.json").write_text(json.dumps({"rows": rows, "maps": maps}, indent=2, default=list))
print(txt)
