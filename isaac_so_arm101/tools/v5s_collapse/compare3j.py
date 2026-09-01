"""STAGE 3j three-way comparison: control vs entropy0 vs std-ceiling.

All three resume from model_399.pt, seed 0, 1101 additional iterations -> iter 1500.
Compared against EACH OTHER (the original 400-1499 segment is shown for reference only;
it is NOT a matched control -- resume does not restore RNG or env state).
"""
import sys, glob, os, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = "logs/rsl_rl/dual_piper_search_v5s"
ARMS = [("control", "*_3j_control"), ("entropy0", "*_3j_entropy0"), ("ceiling", "*_3j_ceiling")]

def load(pat):
    d = sorted(glob.glob(os.path.join(ROOT, pat)))
    if not d: return None, None
    ea = EventAccumulator(d[-1], size_guidance={"scalars": 0}); ea.Reload()
    t = ea.Tags()["scalars"]
    def S(tag):
        if tag not in t: return None
        s = ea.Scalars(tag)
        return np.array([x.step for x in s]), np.array([x.value for x in s])
    return S, d[-1]

data = {}
for name, pat in ARMS:
    S, d = load(pat)
    if S is None: print(f"[!] {name}: no run dir matching {pat}"); continue
    data[name] = {"S": S, "dir": d}
    print(f"{name:9s} <- {d}")

MARKS = [399, 450, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1499]
def row(vals, w=8, f="{:>8.4f}"):
    return "".join(f.format(v) if v == v else "     -  " for v in vals)

def at(S, tag, marks):
    r = S(tag)
    if r is None: return [float("nan")] * len(marks)
    st, v = r
    return [float(v[int(np.argmin(np.abs(st - m)))]) if len(st) else float("nan") for m in marks]

print("\n" + "=" * 100)
print("IN-VIEW FRACTION  (the collapse metric)")
print("=" * 100)
print("arm".ljust(11) + "".join(f"{m:>8d}" for m in MARKS))
for name in data:
    print(name.ljust(11) + row(at(data[name]["S"], "Metrics/v5s/in_view_frac", MARKS)))

print("\n" + "=" * 100)
print("PER-DIMENSION NOISE STD   (d1 = left_joint2 = the runaway dim)")
print("=" * 100)
for dim in range(6):
    tag = f"Policy/noise_std_dim{dim}"
    print(f"\n-- dim {dim}" + ("   <-- RUNAWAY DIM" if dim == 1 else ""))
    print("arm".ljust(11) + "".join(f"{m:>8d}" for m in MARKS))
    for name in data:
        print(name.ljust(11) + row(at(data[name]["S"], tag, MARKS)))

print("\n" + "=" * 100)
print("SUMMARY  (@399 -> @1499)")
print("=" * 100)
print(f"{'arm':11s}{'in_view@399':>13}{'in_view@1499':>14}{'delta%':>9}{'sig1@399':>10}{'sig1@1499':>11}{'sig1 x':>8}")
for name in data:
    S = data[name]["S"]
    iv = at(S, "Metrics/v5s/in_view_frac", [399, 1499])
    s1 = at(S, "Policy/noise_std_dim1", [399, 1499])
    dpct = (iv[1] - iv[0]) / iv[0] * 100 if iv[0] else float("nan")
    print(f"{name:11s}{iv[0]:>13.4f}{iv[1]:>14.4f}{dpct:>+9.1f}{s1[0]:>10.4f}{s1[1]:>11.4f}{s1[1]/s1[0]:>8.2f}")

print("\nreference (NOT a matched control -- original 1500-iter run, no resume):")
ea = EventAccumulator(f"{ROOT}/2026-08-28_14-46-16", size_guidance={"scalars": 0}); ea.Reload()
v = np.array([x.value for x in ea.Scalars("Metrics/v5s/in_view_frac")])
print(f"  original    in_view @399 {v[399]:.4f} -> @1499 {v[1499]:.4f}  ({(v[1499]-v[399])/v[399]*100:+.1f}%)")
