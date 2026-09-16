"""Stop-mask check: the masked cell (D2-1d) vs the unmasked D2-1c cell, same plant (vel15), same seed. Must hold: identical search-phase
stops (rows 0..300), identical joint trajectories (search AND return: the actuator command path is unchanged), NO exited flips after
decision 300 on returning envs (there were some before), same reached set, verify fires equal up to perception noise (report)."""
import numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); B = 300
a1 = np.load(I/'d2_1c_vel15_2026-09-16/best_seed22345/ap2.npz'); p1 = np.load(I/'d2_1c_vel15_2026-09-16/best_seed22345/per_env.npz')
a2 = np.load(I/'d2_1d_stopmask_2026-09-16/best_seed22345/ap2.npz'); p2 = np.load(I/'d2_1d_stopmask_2026-09-16/best_seed22345/per_env.npz')
ex1, ex2 = a1['exited'], a2['exited']; k1 = np.where(ex1[:B+1].any(0), ex1[:B+1].argmax(0), -1); k2 = np.where(ex2[:B+1].any(0), ex2[:B+1].argmax(0), -1)
ret1, ret2 = a1['returning'][-1], a2['returning'][-1]
print(f"search stops identical: {np.array_equal(k1, k2)} (first-exited per env; {int((k1 != k2).sum())} differ) | returning sets identical: {np.array_equal(ret1, ret2)}")
flips1 = int((ex1[B+1:][:, ret1].any(0)).sum()); flips2 = int((ex2[B+1:][:, ret2].any(0)).sum())
print(f"returning envs with a spurious `exited` after decision 300: unmasked {flips1}/{ret1.sum()} -> masked {flips2}/{ret2.sum()}  ({'FIXED' if flips2 == 0 else 'NOT fixed'})")
dq = np.abs(p1['q_left'].astype(float) - p2['q_left'].astype(float)).max()
print(f"joint trajectories (all 790 rows, all envs) max |Δq|: {dq:.2e} rad ({'bit-identical' if dq == 0 else 'differ'})")
print(f"reached identical: {np.array_equal(a1['d2_return_reached'], a2['d2_return_reached'])} ({int(a1['d2_return_reached'][ret1].sum())} vs {int(a2['d2_return_reached'][ret2].sum())})")
v1, v2 = a1['d2_verify_fire_k'], a2['d2_verify_fire_k']
print(f"verify fires (acceptance_v2 counter): {int((v1[ret1] >= 0).sum())} vs {int((v2[ret2] >= 0).sum())}; envs where the fire decision differs: {int(((v1 >= 0) != (v2 >= 0))[ret1].sum())} (perception noise floor ≈ ±1/128)")
print(f"best_k identical: {np.array_equal(a1['d2_best_k'], a2['d2_best_k'])} | q_best max |Δ|: {np.abs(a1['d2_q_best'] - a2['d2_q_best']).max():.2e}")
