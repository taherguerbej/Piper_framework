#!/usr/bin/env python3
"""STEP52 (e): A_max — is A = 0.45 admissible with the (o) projection?

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap3_e.py --root p3_results/ap3

The four (o) co-primaries on the A = 0.45 wall-aware sweep, 3 seeds, K = 3, against their bars:
LIVE-zone >= 0.95 (`ap1c_livezone`'s trilateration, unchanged), in_view >= 0.99, the range band on
EVERY env, inter-arm >= 0.20 m. PASS -> A_max = 0.45; FAIL -> 0.30. A_max bounds the policy's
|(a1, a2)|; it is not a behaviour.

The comparators are the same cells at A = 0.30 (`p3_results/ap1c/wall_j6free_A0.30_seed*`) and the
UNAWARE A = 0.45 cells of STEP49 (`p3_results/ap1c/j6free_A0.45_seed*`), which failed LIVE-zone at
0.908-0.916 — the question is whether the projection rescues that.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap1_common as C  # noqa: E402
from ap1c_livezone import livezone  # noqa: E402

SEEDS = (12345, 12346, 12347)
BARS = {"livezone": 0.95, "in_view": 0.99, "inter_arm_m": 0.20}


def rows_for(cells, chain, dev, label):
    per = []
    for d in cells:
        if not (d / "per_env.npz").exists():
            continue
        lz = livezone(d, chain, dev)
        j = json.loads((d / "ap1_osc.json").read_text())
        z = np.load(d / "per_env.npz")
        i0 = int(z["ctrl_start"]); r = z["range_m"][i0:].astype(np.float64)
        rel = r / np.maximum(r[0:1], 1e-9)
        per.append({"cell": d.name, "live": lz["live"], "live_env_min": lz["live_per_env_min"],
                    "envs_below": lz["envs_live_below_0.95"], "in_view": j["in_view_frac"],
                    "inter_arm": j["inter_arm_min_m"], "tight": j["tight_lt15_frac"],
                    "band_envs": int(((rel >= 0.90) & (rel <= 1.10)).all(0).sum()), "n_env": r.shape[1],
                    "r_min": float(rel.min()), "r_max": float(rel.max()),
                    "recover_1rev": j.get("frac_partial_start_reaching_CLEAR_in_1rev"),
                    "check_px": lz["check_max_dtheta_deg"] * np.pi / 180.0 * float(C.CAM1[0])})
    return {"label": label, "per": per}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "p3_results/ap3")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()
    dev = torch.device("cpu")
    chain = C.LeftChain(dev)
    assert chain.check(n=50, verbose=False)["pass"]
    groups = [
        rows_for([args.root / "e_amax" / f"j6free_A0.45_seed{s}" for s in args.seeds], chain, dev,
                 "A = 0.45, projection ON (this step)"),
        rows_for([ROOT / "p3_results/ap1c" / f"wall_j6free_A0.30_seed{s}" for s in args.seeds], chain, dev,
                 "A = 0.30, projection ON (STEP50, the comparator)"),
        rows_for([ROOT / "p3_results/ap1c" / f"j6free_A0.45_seed{s}" for s in args.seeds], chain, dev,
                 "A = 0.45, projection OFF (STEP49, which failed)"),
    ]
    L = ["### (e) A_max — A = 0.45 with the (o) projection, 3 seeds, K = 3", "",
         "| cells | LIVE-zone (min–max) | ≥ 0.95 | in_view | envs in band | r/r0 min / max | inter-arm min (m) | tight<15 | recovery in 1 rev |",
         "|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for g in groups:
        if not g["per"]:
            L.append(f"| {g['label']} | — not run — | | | | | | | |")
            continue
        k = lambda f: [p[f] for f in [f] for p in g["per"]]
        live = [p["live"] for p in g["per"]]; iv = [p["in_view"] for p in g["per"]]
        ia = [p["inter_arm"] for p in g["per"]]; ti = [p["tight"] for p in g["per"]]
        band = [f"{p['band_envs']}/{p['n_env']}" for p in g["per"]]
        rc = [p["recover_1rev"] for p in g["per"] if p["recover_1rev"] is not None]
        out[g["label"]] = {"live": [min(live), max(live)], "in_view": [min(iv), max(iv)], "inter_arm_min": min(ia),
                           "tight": [min(ti), max(ti)], "band": band, "n_seeds": len(g["per"]),
                           "pass": bool(min(live) >= BARS["livezone"] and min(iv) >= BARS["in_view"]
                                        and min(ia) >= BARS["inter_arm_m"]
                                        and all(p["band_envs"] == p["n_env"] for p in g["per"]))}
        L.append(f"| {g['label']} | {min(live):.4f}–{max(live):.4f} | {'**PASS**' if min(live) >= 0.95 else 'FAIL'} | "
                 f"{min(iv):.4f}–{max(iv):.4f} | {', '.join(band)} | "
                 f"{min(p['r_min'] for p in g['per']):.3f} / {max(p['r_max'] for p in g['per']):.3f} | "
                 f"{min(ia):.3f} | {min(ti):.3f}–{max(ti):.3f} | "
                 f"{(f'{min(rc):.3f}–{max(rc):.3f}' if rc else '–')} |")
    a45 = out.get("A = 0.45, projection ON (this step)")
    if a45:
        L += ["", f"**A_max = {'0.45' if a45['pass'] else '0.30'}** — all four bars "
                  f"{'hold' if a45['pass'] else 'do not hold'} at A = 0.45 with the projection.",
              "", "Reconstruction self-check (the LIVE-zone trilateration): max "
                  f"{max(p['check_px'] for g in groups for p in g['per']):.3f} px, bar 0.5 px."]
    txt = "\n".join(L)
    (args.root / "e_amax.md").write_text(txt + "\n")
    (args.root / "e_amax.json").write_text(json.dumps(out, indent=2, default=float))
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
