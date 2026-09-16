"""VEL15_RL_PREREG §3 readout for ONE policy: paired per-scene Tango vs the four pinned comparators (v1: circle 145 / random 121;
v2: circle 168 / random 140), the three-way reading, the v1/v2 disagreement test, the mechanism readout (heading change per decision,
ever-clear) and the plateau record (K=3, delta=0.015, floor 600, ceiling 2000; recorded, with the 7.5 pp blindness caveat)."""
import sys, os, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
POL = Path(os.environ.get('POLICY_DIR', str(I/'vel15_rl_2026-09-17/wd1_wt0_seed0')))
CMP = {'v1': {'circle': I/'first_stop_v1_vel15_2026-09-17/circle_seed{s}', 'random': I/'first_stop_v1_vel15_2026-09-17/random_seed{s}', 'hi': 1.036, 'pin': (145, 121)},
       'v2': {'circle': I/'vel15_comparators_2026-09-16/circle_seed{s}', 'random': I/'vel15_comparators_2026-09-16/random_seed{s}', 'hi': 1.2, 'pin': (168, 140)}}
MIN_D = 6   # minimum effect, scenes on 384 (prereg §1); the A/A band ±0.99 pp clears at |Δ| >= 4
def score(d, hi_expected):
    a = np.load(d/'ap2.npz'); ss = np.load(d/'start_state.npz'); VF = a['vf'].astype(np.float64); N = VF.shape[1]; e = np.arange(N)
    hi = json.load(open(d/'ap1_osc.json'))['ap2']['stop_vf_hat_max']; assert abs(hi - hi_expected) < 1e-9, f"{d}: rule {hi} != {hi_expected}"
    ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
    T = np.where(k1 > 0, VF[np.maximum(k1-1, 0), e], ss['vf'].astype(np.float64)); A = (k1 >= 0) & (T >= 0.9)
    clear = (np.concatenate([ss['vf'][None].astype(np.float64), VF[:B]], 0) >= 0.9).any(0)
    dd = a['dirs'][:B].astype(float); n = np.linalg.norm(dd, axis=-1); cos = (dd[1:] * dd[:-1]).sum(-1) / np.clip(n[1:] * n[:-1], 1e-9, None)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    # heading change on driving rows only (before the stop)
    m = np.ones_like(ang, bool)
    for i in range(N):
        if k1[i] >= 0: m[max(k1[i]-1, 0):, i] = False
    return dict(A=A, B=(k1 >= 0) & ~A, C=k1 < 0, clear=clear, start=ss['vf'].astype(np.float64), ang=ang[m])
keys = [(s, i) for s in SEEDS for i in range(128)]; verdict = {}
print(f"policy: {POL.name}")
for rule, c in CMP.items():
    pol = [score(POL/f'validation_{rule}_seed{s}', c['hi']) for s in SEEDS]; P = np.concatenate([r['A'] for r in pol])
    print(f"\n=== {rule} read (rule {c['hi']}): policy A {P.sum()}/384  B {sum(r['B'].sum() for r in pol)}  C {sum(r['C'].sum() for r in pol)}  ever-clear {sum(r['clear'].sum() for r in pol)}"
          f" | heading change/decision p50/p95 {np.median(np.concatenate([r['ang'] for r in pol])):.1f}/{np.percentile(np.concatenate([r['ang'] for r in pol]), 95):.1f} deg")
    res = {}
    for drv, pin in zip(('circle', 'random'), c['pin']):
        cmp_ = [score(Path(str(c[drv]).format(s=s)), c['hi']) for s in SEEDS]; Cc = np.concatenate([r['A'] for r in cmp_])
        assert int(Cc.sum()) == pin, f"{rule} {drv}: comparator re-scored {int(Cc.sum())} != pinned {pin}"
        for r, q in zip(pol, cmp_): assert np.allclose(r['start'], q['start']), 'scenes differ'
        p = paired(P.astype(int), Cc.astype(int), keys, keys); dA = int(P.sum() - Cc.sum()); lb = p['tango95'][0]
        beats = lb > 0 and dA >= MIN_D; res[drv] = dict(dA=dA, lb=lb, ub=p['tango95'][1], beats=beats)
        ang_c = np.concatenate([r['ang'] for r in cmp_])
        print(f"  vs {drv:6s} {pin:3d}: Δ {p['delta_hat']:+.4f} ({dA:+d})  Tango95 [{lb:+.4f},{p['tango95'][1]:+.4f}]  -> {'beats' if beats else 'does not beat'} "
              f"(needs lb > 0 and Δ >= +{MIN_D}; band ±0.99 pp) | comparator heading change p50 {np.median(ang_c):.1f} deg, ever-clear {sum(r['clear'].sum() for r in cmp_)}")
    three = 'beats both' if res['circle']['beats'] and res['random']['beats'] else ('beats random only (NOT a pass)' if res['random']['beats'] else 'beats neither')
    verdict[rule] = dict(three=three, clears_circle=res['circle']['lb'] > 0, res=res); print(f"  three-way reading ({rule}): {three}")
dis = verdict['v1']['clears_circle'] != verdict['v2']['clears_circle']
print(f"\nDISAGREEMENT (v1 clears circle lb: {verdict['v1']['clears_circle']} | v2 clears circle lb: {verdict['v2']['clears_circle']}): {'YES -> opens the rule-change item' if dis else 'no'}")
halt = verdict['v1']['res']['circle']['lb'] <= 0
print(f"SEED-0 HALT RULE (v1 lb vs circle 145 <= 0): {'HALT -- the negative result replicates on the faithful plant; seeds 1-2 not trained' if halt else 'no halt -> seeds 1 and 2'}")
# plateau record (Sprint-1 Item 3, recorded not enforced on seed 0)
tr = POL/'train'
if (tr/'episodes.csv').exists() and (tr/'summary.json').exists():
    summ = json.loads((tr/'summary.json').read_text()); iters = summ['iters']; NB = iters // 100
    ep = np.genfromtxt(tr/'episodes.csv', delimiter=',', dtype=None, encoding='utf-8', names=['step','env','bucket','k','start_vf','end_vf'])
    spi = ep['step'].max() / iters; blk = np.minimum((ep['step'] / (spi * 100)).astype(int), NB-1)
    A = np.array([(ep['bucket'][blk == b] == 'CORRECT_STOP').mean() if (blk == b).any() else np.nan for b in range(NB)])
    K, d = 3, 0.015; fired = None
    for b in range(2*K-1, NB):
        if A[b-K+1:b+1].mean() - A[b-2*K+1:b-K+1].mean() <= d: fired = b; break
    lq = A[int(NB*0.75):].mean()
    print(f"\nPLATEAU RECORD (K=3, δ=0.015, floor 600, ceiling {iters}; recorded, not enforced): " + (f"would have fired at iteration {100*(fired+1)}; A at fire {A[fired]:.3f}, last-quarter A {lq:.3f}, forgone gain {lq - A[fired]:+.3f} (rule adopted for seeds 1-2 iff <= 0.03)" if fired is not None else "no fire before the ceiling"))
    print("   caveat carried: the rule is blind to a rise slower than δ/K per block = up to +7.5 pp over 1500 iterations; a seed stopped at 600 that reads at circle is 'stopped at 600, blind to a later gain of up to 7.5 pp', never 'did not learn'. Training-time A_b are never read against comparator rows.")
    print("   A per 100-it block: " + " ".join(f"{a:.3f}"[1:] for a in A))
