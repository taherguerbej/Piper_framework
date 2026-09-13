"""CPU test: the ONLINE episode rule (ap_rl_episode) reproduces the harness's (p) stop and the frozen offline scorer's
bucket on real cells that carry obs_v1.npz (decision-aligned vf_hat / claim, o_0 included), plus synthetic edge cases.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_ap_rl_episode.py p3_results/phaseA/a2_aa/memory_seed12345_rep1 ...
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ap_rl_episode as E
from rl_ap_obs_spec_v1 import IDX
from phasea_common import load_cell, load_contract_frozen, outcomes

contract = load_contract_frozen()
ok = True
for c in map(Path, sys.argv[1:]):
    d = load_cell(c); o = np.load(c / "obs_v1.npz"); X = o["X"]; z = d["ap2"]; s = d["start_state"]
    T1, N, _ = X.shape                       # T+1 decisions: o_0 .. o_T
    vfh = X[:, :, IDX["vf_hat"]].squeeze(-1); cl = X[:, :, IDX["claim"]].squeeze(-1) > 0.5
    vf_true = np.concatenate([s["vf"][None], z["vf"]], 0)      # vf_true[k] = vf of s_k, k = 0..T
    outs = outcomes(d, contract)
    n_step = n_bucket = 0; bad = []
    for e in range(N):
        k, b = E.EpisodeSim().run(vfh[:E.BUDGET + 1, e], cl[:E.BUDGET + 1, e], vf_true[:E.BUDGET + 1, e])
        oc = outs[e]
        # the offline scorer: first_stop_step within the budget, else TIMEOUT at 300
        k_ref = oc.first_stop_step if (oc.first_stop_step is not None and oc.first_stop_step <= E.BUDGET) else E.BUDGET
        b_ref = oc.termination_reason
        if k != k_ref: bad.append((e, "step", k, k_ref))
        elif b != b_ref: bad.append((e, "bucket", b, b_ref))
        else: n_step += 1
    print(f"{c.name}: {n_step}/{N} envs identical (first stop decision AND bucket) to the frozen scorer; mismatches {bad[:5]}")
    ok &= not bad

# synthetic edges
hot = np.full(12, 1.0); cl = np.ones(12, bool)
k, b = E.EpisodeSim().run(hot, cl, np.full(13, 0.95)); assert (k, b) == (9, E.A), (k, b)          # 10 hot decisions 0..9 -> fires at 9
k, b = E.EpisodeSim().run(hot, cl, np.full(13, 0.85)); assert (k, b) == (9, E.B), (k, b)
vh = np.zeros(301); vh[291:301] = 0.95; c1 = np.ones(301, bool)
k, b = E.EpisodeSim().run(vh, c1, np.full(302, 0.95)); assert (k, b) == (300, E.A), (k, b)          # stop AT the budget is eligible
vh = np.zeros(301); vh[292:301] = 0.95
k, b = E.EpisodeSim().run(vh, c1, np.full(302, 0.95)); assert (k, b) == (300, E.C), (k, b)          # 9 hot at the end -> timeout
vh = np.full(301, 1.05); k, b = E.EpisodeSim().run(vh, c1, np.full(302, 0.95)); assert (k, b) == (300, E.C)   # above the upper gate never fires
vh = np.full(301, 0.95); k, b = E.EpisodeSim().run(vh, ~c1, np.full(302, 0.95)); assert (k, b) == (300, E.C)  # no claim never fires
r = E.reward(np.array([0.5]), np.array([0.6]), 1.0, 1 / 300, np.array([E.A], dtype=object)); assert abs(r[0] - (0.1 - 1 / 300 + 1.0)) < 1e-12
print("synthetic edges PASS"); print("TEST", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
