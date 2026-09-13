"""PHASE_B §1.2: the benchmark scenes (12345-7), the validation scenes (22345-7) and a sample of training resets are pairwise
DISJOINT by scene fingerprint (vf, range_m, clearance_m, left_q as float32 -- nearest_clear_m is not computed by the training env,
so the fingerprint used here is the common-key one for ALL three sets; within a set it must also be unique).

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_ap_scene_disjoint.py --train logs/rsl_rl/ap_v1/<run>/train_starts.npz \
      [--validation p3_results/phaseC/validation/circle_seed2234{5,6,7}]
"""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
KEYS = ("vf", "range_m", "clearance_m", "left_q")

def fp(d):
    parts = [np.asarray(d[k], np.float32).reshape(np.asarray(d[k]).shape[0], -1) for k in KEYS]
    st = np.concatenate(parts, 1)
    return np.array([r.tobytes().hex() for r in st])

ap = argparse.ArgumentParser()
ap.add_argument("--benchmark", nargs="+", default=[f"p3_results/stage0b/k1_mixed/circle_seed{s}" for s in (12345, 12346, 12347)])
ap.add_argument("--validation", nargs="*", default=[])
ap.add_argument("--train", nargs="*", default=[])
a = ap.parse_args()
sets = {}
sets["benchmark"] = np.concatenate([fp(np.load(ROOT / c / "start_state.npz")) for c in a.benchmark])
if a.validation:
    sets["validation"] = np.concatenate([fp(np.load(ROOT / c / "start_state.npz")) for c in a.validation])
if a.train:
    sets["train"] = np.concatenate([fp(np.load(ROOT / c)) for c in a.train])
ok = True
for n, v in sets.items():
    u = np.unique(v).size; print(f"{n}: {v.size} scenes, {u} unique"); ok &= (u == v.size) or n == "train"
names = list(sets)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        inter = np.intersect1d(sets[names[i]], sets[names[j]]).size
        print(f"{names[i]} ∩ {names[j]}: {inter}"); ok &= inter == 0
print("DISJOINT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
