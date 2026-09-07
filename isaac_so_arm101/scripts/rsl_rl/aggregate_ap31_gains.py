#!/usr/bin/env python3
"""AP-3.1 item 1: pointing gains at A = 0.45 -- does any kp x wmax cell pass all four (o) co-primaries?

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap31_gains.py

Same columns and the same scorer as STEP52 (e) (`aggregate_ap3_e.py`, `ap1c_livezone.livezone`), so the
rows are directly comparable to STEP53 §5. Bars: LIVE-zone >= 0.95, in_view >= 0.99, the range band on
EVERY env, inter-arm >= 0.20 m.

ONE DISCREPANCY IS SURFACED, NOT SILENTLY INHERITED. `aggregate_ap3_e.py` scores "envs in band" as
0.90 <= r/r0 <= 1.10, but the executor's own guard is [1 - range_barrier, 1 + range_band_hi] =
[0.95, 1.10] (ap1_osc.py:306-309). The two disagree on the low side by 5 points, which is why STEP53
§5 could report 128/128 in band at A = 0.45 while that cell's own `min_range_over_r0` was 0.9333.
Both columns are reported: `band(e)` reproduces STEP53's number, `band(guard)` is the executor's rule.
The PASS verdict uses band(e) so the A_max decision stays comparable with (e); band(guard) is reported
beside it and any disagreement is called out.
"""
from __future__ import annotations
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap1_common as C                      # noqa: E402
from ap1c_livezone import livezone           # noqa: E402

BARS = {"livezone": 0.95, "in_view": 0.99, "inter_arm_m": 0.20}
KPS, WMAXS = ("1.0", "2.0"), ("0.12", "0.15")


def score(d: Path, chain, dev):
    if not (d / "per_env.npz").exists():
        return None
    lz = livezone(d, chain, dev)
    j = json.loads((d / "ap1_osc.json").read_text())
    z = np.load(d / "per_env.npz")
    i0 = int(z["ctrl_start"]); r = z["range_m"][i0:].astype(np.float64)
    rel = r / np.maximum(r[0:1], 1e-9)
    n = r.shape[1]
    w = j.get("wall_exec", {})
    return {"cell": d.name, "live": lz["live"], "live_env_min": lz["live_per_env_min"],
            "envs_below": lz["envs_live_below_0.95"], "in_view": j["in_view_frac"],
            "inter_arm": j["inter_arm_min_m"], "tight": j["tight_lt15_frac"],
            "band_e": int(((rel >= 0.90) & (rel <= 1.10)).all(0).sum()),
            "band_guard": int(((rel >= 0.95) & (rel <= 1.10)).all(0).sum()), "n_env": n,
            "r_min": float(rel.min()), "r_max": float(rel.max()),
            "exec_over_cmd": w.get("exec_over_cmd_mean"), "v_tan_over_cmd": j.get("v_tan_realised_over_cmd"),
            "cbf": j["frac_cbf_steps"], "kp": j["gains"]["kp"], "wmax": j["gains"]["wmax"],
            "check_px": lz["check_max_dtheta_deg"] * np.pi / 180.0 * float(C.CAM1[0])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "p3_results/ap31/gains")
    ap.add_argument("--seeds", type=int, nargs="+", default=[12345])
    args = ap.parse_args()
    dev = torch.device("cpu"); chain = C.LeftChain(dev)
    assert chain.check(n=50, verbose=False)["pass"]

    rows = []
    for kp, wm in itertools.product(KPS, WMAXS):
        per = [s for s in (score(args.root / f"kp{kp}_w{wm}_seed{sd}", chain, dev) for sd in args.seeds) if s]
        if per:
            rows.append({"kp": kp, "wmax": wm, "per": per})
    if not rows:
        print("no cells yet"); return 1

    L = ["### AP-3.1 item 1 — pointing gains at A = 0.45, projection ON (--wall-aware), K = 3, 128 envs",
         "", f"Seeds: {args.seeds}. Bars: LIVE-zone >= 0.95, in_view >= 0.99, band on EVERY env, inter-arm >= 0.20 m.",
         "", "| kp | wmax | LIVE-zone | >= 0.95 | in_view | band(e) 0.90-1.10 | band(guard) 0.95-1.10 | r/r0 min | inter-arm | tight<15 | exec/cmd | CBF | VERDICT |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for row in rows:
        p = row["per"]; g = lambda k: [x[k] for x in p]
        live, iv, ia = g("live"), g("in_view"), g("inter_arm")
        ok = (min(live) >= BARS["livezone"] and min(iv) >= BARS["in_view"] and min(ia) >= BARS["inter_arm_m"]
              and all(x["band_e"] == x["n_env"] for x in p))
        out[f"kp{row['kp']}_w{row['wmax']}"] = {
            "live": [min(live), max(live)], "in_view": [min(iv), max(iv)], "inter_arm_min": min(ia),
            "tight": [min(g("tight")), max(g("tight"))], "n_seeds": len(p),
            "band_e": [f"{x['band_e']}/{x['n_env']}" for x in p],
            "band_guard": [f"{x['band_guard']}/{x['n_env']}" for x in p],
            "exec_over_cmd": g("exec_over_cmd"), "cbf": g("cbf"), "pass": bool(ok)}
        ec = [x for x in g("exec_over_cmd") if x is not None]
        be = ", ".join("{}/{}".format(x["band_e"], x["n_env"]) for x in p)
        bg = ", ".join("{}/{}".format(x["band_guard"], x["n_env"]) for x in p)
        lz_v = "**PASS**" if min(live) >= 0.95 else "FAIL"
        ec_v = "{:.3f}".format(min(ec)) if ec else "–"
        L.append(f"| {row['kp']} | {row['wmax']} | {min(live):.4f}–{max(live):.4f} | {lz_v} | {min(iv):.4f} | "
                 f"{be} | {bg} | {min(g('r_min')):.4f} | {min(ia):.3f} | "
                 f"{min(g('tight')):.3f}–{max(g('tight')):.3f} | {ec_v} | {min(g('cbf')):.3f} | "
                 f"{'**ALL BARS PASS**' if ok else 'fail'} |")
    disagree = [k for k, v in out.items() if v["band_e"] != v["band_guard"]]
    L += ["", f"Comparator, STEP53 §5 (kp 1.0, wmax 0.12, 3 seeds): LIVE-zone 0.9247–0.9335 FAIL, in_view 1.0000, "
              f"band(e) 128/128, inter-arm 0.325, tight 0.567–0.598.",
          "", f"Band definitions disagree on {len(disagree)} cell(s): {disagree or 'none'}. band(e) is "
              f"`aggregate_ap3_e.py`'s 0.90–1.10 (what STEP53 reported); band(guard) is the executor's own "
              f"[0.95, 1.10] (ap1_osc.py:306-309). The PASS column uses band(e) for comparability with (e).",
          "", f"LIVE-zone trilateration self-check: max {max(x['check_px'] for r in rows for x in r['per']):.3f} px, bar 0.5 px."]
    winners = [k for k, v in out.items() if v["pass"]]
    L += ["", (f"**PRE-REGISTERED OUTCOME: {len(winners)} cell(s) pass -> A_max = 0.45** ({', '.join(winners)}); "
               f"re-run at 3 seeds, then ap3_map.py --max-cm 21." if winners else
               "**PRE-REGISTERED OUTCOME: no cell passes -> A_max = 0.30, STEP53 (c) stands.**")]
    txt = "\n".join(L)
    args.root.parent.mkdir(parents=True, exist_ok=True)
    (args.root.parent / "gains.md").write_text(txt + "\n")
    (args.root.parent / "gains.json").write_text(json.dumps(out, indent=2, default=float))
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
