"""Split the live-vs-replay mismatch into (i) RULE IMPLEMENTATION: live stops vs a replay of the same rule on the LIVE cell's OWN
arrays (must match except hot-from-row-0), and (ii) RUN-TO-RUN NONDETERMINISM: the confirmation run vs the live run of the same
scenes -- are q / true vf / c_hat / vf_hat identical on pre-stop rows, and how do replays of the same rule on the two runs differ."""
import numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); B = 300; LO = 0.90
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def replay(ad, hi):
    vh = ad['vf_hat'].astype(float); h = (count10(ad['claim'].astype(bool) & np.isfinite(vh) & (vh >= LO) & (vh <= hi)) >= 10)[:B]
    j = np.where(h.any(0), h.argmax(0), -1); return np.where(j >= 0, j + 1, -1), j
def labels(a, ss, k):
    VF = a['vf'].astype(np.float64); e = np.arange(k.size); T = np.where(k > 0, VF[np.maximum(k - 1, 0), e], ss['vf'].astype(np.float64))
    return (k >= 0) & (T >= 0.9)
for tag, hi in (('1.2', 1.2), ('1e9', 1e9)):
    print(f"################ variant {tag}")
    for s in (42345, 42346, 42347):
        live = I/f'sprint1_live_v2_42345/circle_hi{tag}_seed{s}'; conf = I/f'sprint1_confirm_42345/circle_seed{s}'
        if not (live/'ap2.npz').exists(): print(f"  seed {s}: live cell missing"); continue
        al = np.load(live/'ap2.npz'); adl = np.load(live/'adapter.npz'); ssl = np.load(live/'start_state.npz'); pel = np.load(live/'per_env.npz')
        ac = np.load(conf/'ap2.npz'); adc = np.load(conf/'adapter.npz'); ssc = np.load(conf/'start_state.npz'); pec = np.load(conf/'per_env.npz')
        exl = al['exited'][:B+1]; k_live = np.where(exl.any(0), exl.argmax(0), -1); N = exl.shape[1]; e = np.arange(N)
        # (i) rule implementation: replay on the live cell's own arrays
        k_self, _ = replay(adl, hi); mis_self = k_self != k_live; h0 = mis_self & (k_live == 9) & (k_self == 10)
        A_live = labels(al, ssl, k_live); A_self = labels(al, ssl, k_self)
        print(f"  seed {s} (i) RULE: live stops vs replay-on-live-arrays: mismatches {int(mis_self.sum())} (hot-from-row-0 9-vs-10: {int(h0.sum())}; other: {int((mis_self & ~h0).sum())}), label flips {int((A_live != A_self).sum())}")
        if (mis_self & ~h0).any():
            for i in e[mis_self & ~h0][:5]: print(f"        env {i}: live k={k_live[i]} replay k={k_self[i]}")
        # (ii) run-to-run: same scenes? pre-stop trajectories identical?
        kmin = np.where(k_live >= 0, k_live, B); kc = replay(adc, hi)[0]; kminc = np.where(kc >= 0, kc, B); n = np.minimum(kmin, kminc)
        dq = np.array([np.abs(pel['q_left'][:n[i], i].astype(float) - pec['q_left'][:n[i], i].astype(float)).max() if n[i] > 0 else 0 for i in e])
        dvf = np.array([np.abs(al['vf'][:n[i], i].astype(float) - ac['vf'][:n[i], i].astype(float)).max() if n[i] > 0 else 0 for i in e])
        dch = np.array([np.nanmax(np.abs(adl['c_hat'][:n[i], i].astype(float) - adc['c_hat'][:n[i], i].astype(float))) if n[i] > 0 else 0 for i in e])
        dvh = np.array([np.nanmax(np.abs(adl['vf_hat'][:n[i], i].astype(float) - adc['vf_hat'][:n[i], i].astype(float))) if n[i] > 0 else 0 for i in e])
        same_start = np.allclose(ssl['vf'], ssc['vf']) and np.allclose(ssl['left_q'], ssc['left_q'])
        mis_run = kc != k_self; A_c = labels(ac, ssc, kc)
        print(f"  seed {s} (ii) RUN-TO-RUN (conf run vs live run, same rule {tag} replayed on each): same start states {same_start}; over the common pre-stop rows: "
              f"max|dq| {dq.max():.2e} rad (envs with any dq>1e-6: {(dq>1e-6).sum()}), max|d true vf| {dvf.max():.2e}, max|d c_hat| {np.nanmax(dch):.3f}, max|d vf_hat| {np.nanmax(dvh):.3f}; "
              f"stop mismatches between the two runs {int(mis_run.sum())}, label flips {int((A_c != A_self).sum())}; A conf-replay {int(A_c.sum())} vs live-replay {int(A_self.sum())} vs live-actual {int(A_live.sum())}")

# ---- VERDICT (adoption criterion = the RULE check (i): live stops == replay on the live cell's own arrays except hot-from-row-0, 0 label flips)
print("\n################ VERDICT")
for tag, hi in (('1.2', 1.2), ('1e9', 1e9)):
    tot_other = flips = 0; missing = False
    for s in (42345, 42346, 42347):
        live = I/f'sprint1_live_v2_42345/circle_hi{tag}_seed{s}'
        if not (live/'ap2.npz').exists(): missing = True; continue
        al = np.load(live/'ap2.npz'); adl = np.load(live/'adapter.npz'); ssl = np.load(live/'start_state.npz')
        exl = al['exited'][:B+1]; k_live = np.where(exl.any(0), exl.argmax(0), -1); k_self, _ = replay(adl, hi)
        mis = k_self != k_live; h0 = mis & (k_live == 9) & (k_self == 10); tot_other += int((mis & ~h0).sum()); flips += int((labels(al, ssl, k_live) != labels(al, ssl, k_self)).sum())
    if missing: print(f"variant {tag}: cells missing"); continue
    print(f"variant {tag}: RULE {'REPRODUCED' if tot_other == 0 and flips == 0 else 'NOT reproduced — investigate'} (non-reset-edge stop mismatches {tot_other}, label flips {flips}); run-to-run perception noise vs the confirmation run is reported above under (ii) and is NOT a rule defect")
