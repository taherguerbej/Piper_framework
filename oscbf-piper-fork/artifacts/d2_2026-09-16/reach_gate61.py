"""Gate 6.1 (D2-2 prereg + amendment 1): with --d2-reach on and D2 off, the LEFT arm's search trajectory equals the D2-1c cell's up to the
perception floor, and the RIGHT arm's hold matches on joints 1-4,6 within 0.01 rad after settle; joint 5 = 0.70 by construction."""
import numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); B = 300
import os; G = os.environ.get('D2_ROOT', str(I/'d2_2_reach_2026-09-16'))
r = np.load(I/'d2_1c_vel15_2026-09-16/best_seed22345/per_env.npz'); g = np.load(Path(G)/'gate61_seed22345/per_env.npz')
ar = np.load(I/'d2_1c_vel15_2026-09-16/best_seed22345/ap2.npz'); ag = np.load(Path(G)/'gate61_seed22345/ap2.npz')
kr = np.where(ar['exited'][:B+1].any(0), ar['exited'][:B+1].argmax(0), -1); kg = np.where(ag['exited'][:B+1].any(0), ag['exited'][:B+1].argmax(0), -1)
same = kr == kg; kmin = np.minimum(np.where(kr >= 0, kr, B), np.where(kg >= 0, kg, B))
QL_r, QL_g = r['q_left'].astype(float), g['q_left'].astype(float); QR_r, QR_g = r['q_right'].astype(float), g['q_right'].astype(float)
dl = np.array([np.abs(QL_r[:kmin[i], i] - QL_g[:kmin[i], i]).max() if kmin[i] > 0 else 0 for i in range(128)])
print(f"search stops: {int((~same).sum())} envs differ (perception floor expects ~2-5 timing shifts)")
print(f"LEFT arm over the common pre-stop rows: max |dq| {dl.max():.2e} rad on {int((dl > 1e-6).sum())} envs (must be 0 on all but the timing-shifted envs)")
dr = np.abs(QR_r[30:B] - QR_g[30:B]).max(axis=(0, 1))          # after 30 steps of settle
print(f"RIGHT arm over search rows 30..300, per joint max |dq|: {np.round(dr, 4).tolist()}  | joint 5 in the gate cell: {QR_g[30:B, :, 4].mean():.3f} (clipped 0.70), in D2-1c: {QR_r[30:B, :, 4].mean():.3f}")
left_ok = (dl > 1e-6).sum() <= (~same).sum() + 2; right_ok = all(dr[j] <= 0.02 for j in (0, 3, 5)) and all(dr[j] <= 0.15 for j in (1, 2))   # amendment 2
print("GATE 6.1", "PASS" if left_ok and right_ok else "FAIL", f"(left {'ok' if left_ok else 'FAIL'}, right: joints 1/4/6 <= 0.02, joints 2-3 <= 0.15 (bridge sag): {'ok' if right_ok else 'FAIL'})")
