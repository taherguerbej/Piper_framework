"""AP-1c close, task 2: the RECOVER co-primary table of amendment (o), assembled from data already on
disk (no new rollouts). Co-primaries: in_view, LIVE-zone, range inside [0.90, 1.10] r0 ON EVERY ENV,
inter-arm >= 0.20 m, recovery within one revolution. `tight<15` is TRACK's metric and is reported in a
separate column, not as a RECOVER bar."""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "p3_results/ap1c"
CELLS = [("free", "0"), ("free", "0.20"), ("free", "0.30"), ("free", "0.45"), ("locked", "0.30")]
SEEDS = [12345, 12346, 12347]
BAND = (0.90, 1.10)
BARS = {"in_view": 0.99, "live": 0.95, "inter_arm": 0.20}


def band_stats(d):
    z = np.load(d / "per_env.npz"); i0 = int(z["ctrl_start"]); RG = z["range_m"]
    r0 = RG[i0 - 1]; rel = RG[i0:] / np.maximum(r0[None], 1e-9)
    per_env_ok = (rel.min(0) >= BAND[0]) & (rel.max(0) <= BAND[1])
    return {"envs_in_band": int(per_env_ok.sum()), "n_env": int(rel.shape[1]),
            "min_rel": float(rel.min()), "max_rel": float(rel.max())}


def main(prefix="", label=""):
    lz = {f"{r['j6']}_{r['A']}": r for r in json.loads((OUT / "livezone.json").read_text())}
    agg = {f"{r['j6']}_{r['A']}": r for r in json.loads((OUT / "aggregate.json").read_text())["rows"]}
    L = [f"RECOVER co-primaries (amendment (o)). Bars: in_view >= {BARS['in_view']}, LIVE-zone >= {BARS['live']}, "
         f"range inside [{BAND[0]}, {BAND[1]}] r0 on EVERY env, inter-arm >= {BARS['inter_arm']} m. "
         "`tight<15` is TRACK's metric, reported not barred.", "",
         "| J6 | A | in_view | **LIVE-zone** | envs in [0.90,1.10] r0 | min/max r/r0 | inter-arm min (m) | recovery in 1 rev | tight<15 (TRACK) | **(o) verdict** |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for j6, A in CELLS:
        k = f"{j6}_{A}"
        if k not in lz or k not in agg:
            continue
        bs = [band_stats(OUT / f"{prefix}j6{j6}_A{A}_seed{s}") for s in SEEDS if (OUT / f"{prefix}j6{j6}_A{A}_seed{s}" / "per_env.npz").exists()]
        n_env = bs[0]["n_env"]; inband = [b["envs_in_band"] for b in bs]
        iv, live = agg[k]["in_view"], lz[k]["live"]
        ia = agg[k]["inter_arm"]; rec = agg[k]["recover"]; tg = agg[k]["tight"]
        ok = (iv[0] >= BARS["in_view"] and live[0] >= BARS["live"]
              and all(x == n_env for x in inband) and ia[0] >= BARS["inter_arm"])
        fails = [n for n, c in (("in_view", iv[0] >= BARS["in_view"]), ("LIVE", live[0] >= BARS["live"]),
                                ("range band", all(x == n_env for x in inband)), ("inter-arm", ia[0] >= BARS["inter_arm"])) if not c]
        rows.append({"j6": j6, "A": A, "live": live, "in_view": iv, "envs_in_band": inband, "n_env": n_env,
                     "min_rel": min(b["min_rel"] for b in bs), "max_rel": max(b["max_rel"] for b in bs),
                     "inter_arm": ia, "recover": rec, "tight": tg, "pass": bool(ok), "fails": fails})
        f = lambda t: f"{t[0]:.4f}-{t[1]:.4f}"
        L.append(f"| {j6} | {A} | {f(iv)} | **{f(live)}** | {'/'.join(map(str, inband))} of {n_env} | "
                 f"{min(b['min_rel'] for b in bs):.3f}/{max(b['max_rel'] for b in bs):.3f} | {f(ia)} | {f(rec)} | {f(tg)} | "
                 f"{'**PASS**' if ok else '**FAIL** (' + ', '.join(fails) + ')'} |")
    txt = "\n".join(L)
    (OUT / f"recover_metrics{label}.md").write_text(txt + "\n")
    (OUT / f"recover_metrics{label}.json").write_text(json.dumps(rows, indent=2, default=list))
    print(txt)


if __name__ == "__main__":
    main()
