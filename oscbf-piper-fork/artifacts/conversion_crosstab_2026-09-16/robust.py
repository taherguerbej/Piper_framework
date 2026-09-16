import numpy as np
R = np.load('/mnt/data/oscbf-piper-fork/artifacts/conversion_crosstab_2026-09-16/recs.npy', allow_pickle=True).item()
HOLD, BUDGET = 10, 300
ORDER = [k for k in ('circle','random','rl_seed0','rl_seed1','rl_seed2','hat_W3','hat_W30') if k in R]
def cls(r, hold=HOLD):
    if r['bucket']=='A': return 'converted'
    if not r['ever_clear']: return 'never_clear'
    if r['bucket']=='B': return 'false_stop_first'
    if r['first_clear_k']>BUDGET-hold: return 'too_late'
    if r['clear_run']<hold: return 'fixation'
    if r['accept_while_clear']<hold: return 'acceptance'
    return 'other'

print("=== A. How long did the ACCEPTANCE-failure episodes actually hold a clear view? ===")
print(f"{'row':10s} {'n':>4s} | clear_run p10/p50/p90 | how close the gate got: accept_while_clear p50/max | clear steps p50")
for k in ORDER:
    sub=[r for r in R[k] if cls(r)=='acceptance']
    cr=[r['clear_run'] for r in sub]; aw=[r['accept_while_clear'] for r in sub]
    print(f"{k:10s} {len(sub):4d} | {np.percentile(cr,10):6.0f}{np.percentile(cr,50):6.0f}{np.percentile(cr,90):6.0f}"
          f"      |            {np.median(aw):6.1f} {max(aw):5d}           | {np.percentile([r['n_clear_steps'] for r in sub],50):6.0f}")

print("\n=== B. Is the fixation/acceptance split sensitive to the HOLD threshold? (fixation count at each hold) ===")
print(f"{'row':10s} " + " ".join(f"h={h:<3d}" for h in (5,10,20,40,80)))
for k in ORDER:
    print(f"{k:10s} " + " ".join(f"{sum(cls(r,h)=='fixation' for r in R[k]):<5d}" for h in (5,10,20,40,80)))
print("(if fixation stays near zero even at hold=80, the camera is NOT losing views by moving away)")

print("\n=== C. Acceptance failures: the two refusing gates, co-occurrence ===")
print(f"{'row':10s} {'n':>4s} | {'claim never true':>16s} {'claim sometimes':>15s} | {'upper gate >0.5 of clear':>24s}")
for k in ORDER:
    sub=[r for r in R[k] if cls(r)=='acceptance']
    never=sum(r['f_noclaim']>=0.999 for r in sub); some=sum(r['f_noclaim']<0.999 for r in sub)
    hi=sum(r['f_hi']>0.5 for r in sub)
    print(f"{k:10s} {len(sub):4d} | {never:16d} {some:15d} | {hi:24d}")
