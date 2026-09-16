"""Live-harness reproduction check: for each variant (1.2, 1e9) and seed, compare the harness's actual first-exited decision in the
LIVE cell against the offline replay of that rule on the CONFIRMATION cell (same scene). Report mismatches, hot-from-row-0 count,
and A/B/C under first_stop_v1 truth (float64)."""
import numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); B = 300; LO = 0.90
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
for hi, tag in ((1.2, '1.2'), (1e9, '1e9')):
    tot_mis = hot0 = A = Bn = C = 0; label_flips = 0
    for s in (42345, 42346, 42347):
        conf = I/f'sprint1_confirm_42345/circle_seed{s}'; live = I/f'sprint1_live_v2_42345/circle_hi{tag}_seed{s}'
        if not (live/'ap2.npz').exists(): print(f"hi={tag} seed {s}: live cell missing"); continue
        ac = np.load(conf/'ap2.npz'); adc = np.load(conf/'adapter.npz'); al = np.load(live/'ap2.npz'); ssl = np.load(live/'start_state.npz')
        vh = adc['vf_hat'].astype(float); hot = adc['claim'].astype(bool) & np.isfinite(vh) & (vh >= LO) & (vh <= hi)
        h = (count10(hot) >= 10)[:B]; j = np.where(h.any(0), h.argmax(0), -1); k_rep = np.where(j >= 0, j + 1, -1)
        exl = al['exited'][:B+1]; k_live = np.where(exl.any(0), exl.argmax(0), -1); N = exl.shape[1]; e = np.arange(N)
        same_scene = np.allclose(ssl['vf'], np.load(conf/'start_state.npz')['vf'])
        mis = k_rep != k_live; h0 = mis & (k_live == 9) & (k_rep == 10); tot_mis += int(mis.sum()); hot0 += int(h0.sum())
        VF = al['vf'].astype(np.float64); T = np.where(k_live > 0, VF[np.maximum(k_live - 1, 0), e], ssl['vf'])
        a = (k_live >= 0) & (T >= 0.9); b = (k_live >= 0) & ~a; A += int(a.sum()); Bn += int(b.sum()); C += int((k_live < 0).sum())
        VFc = ac['vf'].astype(np.float64); a_rep = (j >= 0) & (VFc[np.maximum(j, 0), e] >= 0.9); label_flips += int((a != a_rep).sum())
        print(f"hi={tag} seed {s}: same scenes {same_scene}; live-vs-replay stop mismatches {int(mis.sum())} (hot-from-row-0 9-vs-10: {int(h0.sum())}); A/B/C live {int(a.sum())}/{int(b.sum())}/{int((k_live<0).sum())}; label flips vs replay {int((a != a_rep).sum())}")
    print(f"hi={tag} TOTAL: mismatches {tot_mis} (of which hot-from-row-0 {hot0}); A {A}/384 B {Bn} C {C}; label flips {label_flips}  -> {'REPRODUCED' if tot_mis == hot0 and label_flips == 0 else 'NOT reproduced — investigate before adoption'}")
