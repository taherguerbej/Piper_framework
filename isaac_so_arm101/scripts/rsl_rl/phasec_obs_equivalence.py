"""Phase C: per-field observation equivalence of the RL environment's FIRST episodes (ap_rl_smoke first_episode.npz, circle
heading) against the harness's true-frame circle cell logged with --log-obs-v1 on the same scene seed. CPU only.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasec_obs_equivalence.py p3_results/phaseC/smoke_circle p3_results/phaseC/circle_obsref_seed12345

Rows compared: decisions k = 0 .. min(first done in the RL env, first stop in the cell) - 1 per env, i.e. the prefix on which both
loops drove the SAME scene with the SAME heading. Renderer churn is expected on the perception fields (c_hat, vf_hat, bearing);
the binary/derived fields (claim, src, latched, stop_hot, claim_run_norm, stop_run_norm, last_action, wall_pass_ratio) must agree
on the vast majority of rows, and o_0 must match exactly up to churn.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_ap_obs_spec_v1 import FIELDS, IDX

smoke, cell = Path(sys.argv[1]), Path(sys.argv[2])
f = np.load(smoke / "first_episode.npz"); X = f["X_first"]; first_done = f["first_done"]
o = np.load(cell / "obs_v1.npz"); Xr = o["X"]; z = np.load(cell / "ap2.npz")
N = X.shape[1]
ex = z["exited"]; first_stop = np.array([int(np.argmax(ex[:, e])) if ex[:, e].any() else 300 for e in range(N)])
rows = {}
tot = 0
for fld in FIELDS:
    sl = IDX[fld.name]; d_all = []; n_rows = 0; n_exact = 0
    for e in range(N):
        kk = int(min(first_done[e] if first_done[e] > 0 else 301, first_stop[e]))
        a = X[:kk, e, sl]; b = Xr[:kk, e, sl]
        m = np.isfinite(a).all(-1)
        if not m.any():
            continue
        dd = np.abs(a[m] - b[m]).max(-1); d_all.append(dd); n_rows += int(m.sum()); n_exact += int((dd == 0).sum())
    d_all = np.concatenate(d_all)
    rows[fld.name] = {"rows": n_rows, "frac_exact": n_exact / n_rows, "p50": float(np.percentile(d_all, 50)), "p95": float(np.percentile(d_all, 95)),
                      "max": float(d_all.max()), "o0_max": float(np.abs(X[0, :, sl] - Xr[0, :, sl]).max())}
    tot = n_rows
print(f"common prefix rows: {tot}")
print(f"{'field':16} {'exact':>7} {'p50':>10} {'p95':>10} {'max':>10} {'o_0 max':>10}")
for k, r in rows.items():
    print(f"{k:16} {r['frac_exact']:7.3f} {r['p50']:10.2e} {r['p95']:10.2e} {r['max']:10.2e} {r['o0_max']:10.2e}")
(smoke / "obs_equivalence.json").write_text(json.dumps(rows, indent=1))
