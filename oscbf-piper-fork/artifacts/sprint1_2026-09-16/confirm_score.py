"""Item 1 §1.7 confirmation scoring on the fresh pool: v1 (replayed, checked against the actual stops) vs the single winner
d_hiinf (accept = claim & isfinite(vf_hat) & vf_hat >= 0.90, no upper bound, 10 consecutive). Paired per scene, Tango 95 %.
Support = lower bound > 0. Reset-edge residuals (amendment 2) are reported."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results/sprint1_confirm_42345'); SEEDS = [42345, 42346, 42347]; B = 300; LO, HI = 0.90, 1.036
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def fire(ad, hi):
    vh = ad['vf_hat'].astype(float); hold = (count10(ad['claim'].astype(bool) & np.isfinite(vh) & (vh >= LO) & (vh <= hi)) >= 10)[:B]
    return np.where(hold.any(0), hold.argmax(0), -1)
S1, S2, K, mism, A1a = [], [], [], 0, 0
for s in SEEDS:
    d = I/f'circle_seed{s}'; a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); N = a['vf'].shape[1]; e = np.arange(N); VF = a['vf'].astype(np.float64)  # float64: the harness compares vf_prev.double() (ap1_osc.py:905)
    ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
    j1, j2 = fire(ad, HI), fire(ad, np.inf); mism += int((np.where(j1 >= 0, j1+1, -1) != k1).sum())
    A1a += int(((k1 > 0) & (VF[np.maximum(k1-1, 0), e] >= 0.9)).sum())
    S1.extend(((j1 >= 0) & (VF[np.maximum(j1, 0), e] >= 0.9)).astype(int)); S2.extend(((j2 >= 0) & (VF[np.maximum(j2, 0), e] >= 0.9)).astype(int)); K.extend([(s, int(i)) for i in e])
S1, S2 = np.array(S1), np.array(S2); r = paired(S2, S1, K, K)
print(f"fresh pool 42345-7: v1 actual A = {A1a}/384, v1 replay A = {int(S1.sum())}/384 (replay-vs-actual stop mismatches {mism}, expected = reset-edge only)")
print(f"winner d_hiinf A = {int(S2.sum())}/384   Δ {r['delta_hat']:+.4f}  Tango95 [{r['tango95'][0]:+.4f}, {r['tango95'][1]:+.4f}]  discordant {r.get('n_discordant', '?')}")
print("CONFIRMATION:", "PASS (lower bound > 0)" if r['tango95'][0] > 0 else "FAIL (lower bound <= 0) -> winner not adopted; the flicker remainder is a retrain question")
