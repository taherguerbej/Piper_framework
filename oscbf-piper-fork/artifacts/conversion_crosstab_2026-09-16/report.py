import numpy as np
R = np.load('/mnt/data/oscbf-piper-fork/artifacts/conversion_crosstab_2026-09-16/recs.npy', allow_pickle=True).item()
HOLD, BUDGET, CLEAR = 10, 300, 0.9
ORDER = [k for k in ('circle','random','rl_seed0','rl_seed1','rl_seed2','hat_W3','hat_W30','true_W30') if k in R]

def cls(r):
    if r['bucket'] == 'A':            return 'converted'
    if not r['ever_clear']:           return 'never_clear'
    if r['bucket'] == 'B':            return 'false_stop_first'
    if r['first_clear_k'] > BUDGET-HOLD: return 'too_late'
    if r['clear_run'] < HOLD:         return 'fixation'
    if r['accept_while_clear'] < HOLD: return 'acceptance'
    return 'other'

CATS = ['converted','never_clear','false_stop_first','too_late','fixation','acceptance','other']
print("=== 1. WHERE EVERY EPISODE GOES (n=384 per row) ===")
print(f"{'row':10s} " + " ".join(f"{c[:9]:>9s}" for c in CATS))
tab = {}
for k in ORDER:
    cs = [cls(r) for r in R[k]]; tab[k] = cs
    print(f"{k:10s} " + " ".join(f"{cs.count(c):9d}" for c in CATS))

print("\n=== 2. OF THOSE THAT REACHED A CLEAR VIEW: did they convert, and if not WHICH LAYER lost it ===")
print(f"{'row':10s} {'clear':>6s} {'conv':>6s} {'rate':>6s} | {'fixation':>9s} {'accept':>7s} {'late':>5s} {'falseB':>7s}")
for k in ORDER:
    cs = tab[k]; ever = sum(r['ever_clear'] for r in R[k]); conv = cs.count('converted')
    fx, ac, lt, fb = cs.count('fixation'), cs.count('acceptance'), cs.count('too_late'), cs.count('false_stop_first')
    print(f"{k:10s} {ever:6d} {conv:6d} {conv/ever:6.3f} | {fx:9d} {ac:7d} {lt:5d} {fb:7d}")

print("\n=== 3. INSIDE THE ACCEPTANCE FAILURES: which gate refused, over true-clear decisions ===")
print(f"{'row':10s} {'n':>4s} | {'no claim':>8s} {'vfhat<0.9':>10s} {'vfhat>1.036':>12s} {'border<20px':>12s} {'no FK':>7s}  (median frac of clear steps)")
for k in ORDER:
    sub = [r for r, c in zip(R[k], tab[k]) if c == 'acceptance']
    if not sub: print(f"{k:10s} {0:4d}"); continue
    m = lambda f: np.nanmedian([r[f] for r in sub])
    print(f"{k:10s} {len(sub):4d} | {m('f_noclaim'):8.3f} {m('f_lo'):10.3f} {m('f_hi'):12.3f} {m('f_border'):12.3f} {m('f_nofk'):7.3f}")

print("\n=== 4. INSIDE THE FIXATION FAILURES: how close did the dwell get ===")
print(f"{'row':10s} {'n':>4s} | {'clear_run p50':>13s} {'p90':>5s} {'accept_run p50':>14s} {'clear steps p50':>15s} {'stall rows p50':>14s}")
for k in ORDER:
    sub = [r for r, c in zip(R[k], tab[k]) if c == 'fixation']
    if not sub: print(f"{k:10s} {0:4d}"); continue
    q = lambda f, p: np.percentile([r[f] for r in sub], p)
    print(f"{k:10s} {len(sub):4d} | {q('clear_run',50):13.1f} {q('clear_run',90):5.1f} {q('accept_run',50):14.1f} {q('n_clear_steps',50):15.1f} {q('stall_rows',50):14.1f}")

print("\n=== 5. BEST-VIEW RETENTION — what first_stop_v1 is blind to ===")
print(f"{'row':10s} {'maxvf p50':>9s} {'maxvf>=0.9':>10s} {'>=0.95':>7s} | among TIMEOUTS: {'n':>4s} {'maxvf p50':>9s} {'maxvf>=.9':>9s} {'termvf p50':>10s} {'lost best':>9s}")
for k in ORDER:
    rs = R[k]; to = [r for r, c in zip(rs, tab[k]) if c not in ('converted','false_stop_first')]
    mv = [r['max_vf'] for r in rs]
    tv = [r['max_vf'] for r in to]; tt = [r['terminal_vf'] for r in to]
    lost = sum(r['max_vf'] >= CLEAR and r['terminal_vf'] < CLEAR for r in to)
    print(f"{k:10s} {np.median(mv):9.3f} {sum(v>=0.9 for v in mv):10d} {sum(v>=0.95 for v in mv):7d} | "
          f"{'':15s} {len(to):4d} {np.median(tv):9.3f} {sum(v>=0.9 for v in tv):9d} {np.median(tt):10.3f} {lost:9d}")

print("\n=== 6. WHEN the best view was seen (timeouts only; step of max true vf, budget 300) ===")
for k in ORDER:
    to = [r for r, c in zip(R[k], tab[k]) if c not in ('converted','false_stop_first')]
    am = [r['argmax_k'] for r in to]; nb = [r['near_best'] for r in to]
    print(f"{k:10s} argmax p25/p50/p75 = {np.percentile(am,25):5.0f} {np.percentile(am,50):5.0f} {np.percentile(am,75):5.0f}"
          f"   steps within 0.05 of best p50 = {np.median(nb):5.0f}")
