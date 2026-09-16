"""SPRINT1_PREREG Item 1: acceptance-v2 offline sweep, 38 superset candidates, dev pool 22345-7 (DEMOTED). CPU, read-only.
Replay convention (ap1_osc.py 928-946): decision k reads adapter row k-1; hot = isfinite(vf_hat) & LO<=vf_hat<=HI & claim;
counter resets on a miss; fire at >=10. A rule that first holds at adapter row j fires at decision k=j+1; the contract's truth
at that decision is s_k = vf[k-1] = vf[j]. Budget k<=300 -> j<=299. v1 itself is replayed first and MUST reproduce the actual stops."""
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools')
from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
OUT = Path('/mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16')
ROWS = {'circle': lambda s: I/f'phaseC/validation/circle_seed{s}',
        'random': lambda s: I/f'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}',
        'rl_seed1': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}',
        'hat_W3': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W3_seed{s}',
        'hat_W30': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
FROZEN = {'circle': 161, 'random': 148, 'rl_seed0': 156, 'rl_seed1': 161, 'rl_seed2': 153, 'hat_W3': 148, 'hat_W30': 162}
LO, HI, HOLD, CLEAR, VETO = 0.90, 1.036, 10, 0.90, 30.0

def count10(x):           # trailing count over rows j-9..j, defined j>=9 (else -1)
    c = np.cumsum(x.astype(np.int32), axis=0); out = np.full(x.shape, -1, np.int32)
    out[9:] = c[9:] - np.concatenate([np.zeros((1,) + x.shape[1:], np.int32), c[:-10]], 0); return out
def mean10(x):
    c = np.cumsum(np.nan_to_num(x), axis=0); out = np.full(x.shape, np.nan); out[9:] = (c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:]), c[:-10]], 0)) / 10.0; return out

# ---------- candidate family (frozen, §1.4)
CANDS = [('v1', dict(kind='a', m=10, hi=HI))]
for m in (5, 6, 7, 8, 9): CANDS.append((f'a_m{m}', dict(kind='a', m=m, hi=HI)))
for T in (0.70, 0.80, 0.90): CANDS.append((f'b_Tc{T:.2f}', dict(kind='b', Tc=T)))
for T in (0.70, 0.80, 0.85): CANDS.append((f'c_T{T:.2f}', dict(kind='c', T=T, hi=HI)))
for h in (1.10, 1.20, np.inf): CANDS.append((f'd_hi{h}', dict(kind='a', m=10, hi=h)))
for m in (5, 6, 7, 8, 9):
    for h in (1.10, 1.20, np.inf): CANDS.append((f'e_m{m}_hi{h}', dict(kind='a', m=m, hi=h)))
for T in (0.70, 0.80, 0.85):
    for h in (1.10, 1.20, np.inf): CANDS.append((f'e_T{T:.2f}_hi{h}', dict(kind='c', T=T, hi=h)))
assert len(CANDS) == 39, len(CANDS)   # v1 + 38

def fire_rows(cell, spec):
    """first adapter row j (<=299) at which the candidate's predicate holds; -1 if never."""
    ch, vh, bd, fk, cl = cell['c_hat'], cell['vf_hat'], cell['bd'], cell['fk'], cell['claim']
    band = np.isfinite(vh) & (vh >= LO) & (vh <= spec.get('hi', HI))
    if spec['kind'] == 'a':   hold = count10(cl & band) >= spec['m']
    elif spec['kind'] == 'c': hold = count10((ch >= spec['T']) & bd & fk & band) >= 10
    elif spec['kind'] == 'b': hold = (mean10(ch) >= spec['Tc']) & bd & fk & (count10(band) >= 10)
    hold = hold[:B]                                             # rows 0..299 -> decisions 1..300
    j = np.where(hold.any(0), hold.argmax(0), -1); return j

# ---------- load cells
cells = {}
for name, f in ROWS.items():
    for s in SEEDS:
        d = f(s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz')
        ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)      # actual v1 stop decision (first True), -1 = timeout
        P = ad['p_est_root'].astype(float); cs = np.cumsum(P, 0); m10 = np.full_like(P, np.nan)
        m10[9:] = (cs[9:] - np.concatenate([np.zeros((1,)+P.shape[1:]), cs[:-10]], 0)) / 10.0
        cells[(name, s)] = dict(c_hat=ad['c_hat'].astype(float), vf_hat=ad['vf_hat'].astype(float), bd=ad['border_px'] >= 20.0,
                                fk=ad['fk_clear'].astype(bool), claim=ad['claim'].astype(bool), vf=a['vf'].astype(float),
                                k1=k1, e_lat=np.linalg.norm(m10 - a['target_root'][None], axis=-1) * 1000, N=ex.shape[1])

# ---------- v1 replay check (mandatory)
tot = match = 0; A1 = {n: 0 for n in ROWS}
for (name, s), c in cells.items():
    j = fire_rows(c, CANDS[0][1]); k_pred = np.where(j >= 0, j + 1, -1)
    tot += c['N']; match += int((k_pred == c['k1']).sum())
    A1[name] += int(((k_pred > 0) & (c['vf'][np.maximum(j, 0), np.arange(c['N'])] >= CLEAR) & (j >= 0)).sum())
print(f"v1 REPLAY CHECK: predicted stop decision == actual first exited on {match}/{tot} episodes ({100*match/tot:.2f} %)")
print("v1 replay A per row vs frozen:", {n: (A1[n], FROZEN[n]) for n in ROWS})
if match / tot < 0.995 or any(A1[n] != FROZEN[n] for n in ROWS): sys.exit("REPLAY DOES NOT REPRODUCE v1 -- stop")

# ---------- score every candidate
res = {}
for cname, spec in CANDS:
    r = dict(A={n: 0 for n in ROWS}, B=0, C=0, viol=0, fs_elat=[], succ={n: [] for n in ROWS}, keys={n: [] for n in ROWS}, succ1={n: [] for n in ROWS}, shift=[])
    for (name, s), c in cells.items():
        j = fire_rows(c, spec); N = c['N']; e = np.arange(N)
        fired = j >= 0; truth = np.where(fired, c['vf'][np.maximum(j, 0), e], np.nan)
        A = fired & (truth >= CLEAR); Bm = fired & ~(truth >= CLEAR)
        r['A'][name] += int(A.sum()); r['B'] += int(Bm.sum()); r['C'] += int((~fired).sum())
        v1f = c['k1'] > 0
        r['viol'] += int((v1f & (~fired | (j + 1 > c['k1']))).sum())          # superset: must fire at or before v1
        r['shift'].extend((c['k1'][v1f & fired] - (j[v1f & fired] + 1)).tolist())
        r['fs_elat'].extend(c['e_lat'][j[Bm], e[Bm]].tolist())
        r['succ'][name].extend(A.astype(int).tolist()); r['succ1'][name].extend(((c['k1'] > 0) & (c['vf'][np.maximum(c['k1']-1, 0), e] >= CLEAR)).astype(int).tolist())
        r['keys'][name].extend([(s, int(i)) for i in e])
    fs = np.array(r['fs_elat']); r['fs_p50'] = float(np.median(fs)) if fs.size else float('nan'); r['fs_p95'] = float(np.percentile(fs, 95)) if fs.size else float('nan')
    r['dA'] = {n: r['A'][n] - FROZEN[n] for n in ROWS}
    pc = paired(np.array(r['succ']['circle']), np.array(r['succ1']['circle']), r['keys']['circle'], r['keys']['circle'])
    r['circle_tango'] = pc['tango95']; r['circle_delta'] = pc['delta_hat']
    r['veto_ok'] = bool(np.isfinite(r['fs_p95']) and r['fs_p95'] <= VETO) if fs.size else True
    # amendment 2: the replay cannot see the reset-frame observation, so v1's own replay carries 12 'violations' (stops at
    # decision 9 on 3 scenes hot from row 0). The superset assertion is therefore read RELATIVE to v1's replay: real
    # violations = viol - viol_v1. Every candidate's absolute count is still reported.
    r['viol_real'] = r['viol'] - (res['v1']['viol'] if 'v1' in res else 0)
    r['win'] = bool(all(v >= 0 for v in r['dA'].values()) and r['circle_tango'][0] > 0 and r['veto_ok'] and r['viol_real'] == 0)
    res[cname] = {k: v for k, v in r.items() if k not in ('succ', 'succ1', 'keys', 'fs_elat', 'shift')}
    if cname == 'v1': res['v1']['viol_real'] = 0; res['v1']['win'] = False
    res[cname]['shift_p50'] = float(np.median(r['shift'])) if r['shift'] else 0.0

# ---------- report
hdr = f"{'candidate':18s} " + " ".join(f"{n[:7]:>7s}" for n in ROWS) + f" {'B':>4s} {'C':>4s} {'vR':>4s} {'fsE p50':>7s} {'fsE p95':>7s} {'circleΔ':>8s} {'tango95':>18s} {'shift':>5s}  win"
print("\n" + hdr)
order = sorted(res, key=lambda k: -res[k]['circle_tango'][0])
for cname in ['v1'] + [k for k in order if k != 'v1']:
    r = res[cname]
    print(f"{cname:18s} " + " ".join(f"{r['dA'][n]:+7d}" for n in ROWS) + f" {r['B']:4d} {r['C']:4d} {r['viol_real']:4d} {r['fs_p50']:7.1f} {r['fs_p95']:7.1f} {r['circle_delta']:+8.4f} [{r['circle_tango'][0]:+.4f},{r['circle_tango'][1]:+.4f}] {r['shift_p50']:5.0f}  {'WIN' if r['win'] else ('veto' if not r['veto_ok'] else '')}")
wins = [k for k in order if res[k]['win']]
print(f"\nWINNERS (ΔA>=0 all rows ∧ circle Tango lb>0 ∧ veto fsE p95<={VETO:.0f} ∧ 0 superset violations beyond v1's own 12 reset-edge residuals): {wins if wins else 'NONE'}")
if wins:
    w = max(wins, key=lambda k: (res[k]['circle_tango'][0], -res[k]['B'])); print(f"CANDIDATE (largest circle lb, ties -> fewer B): {w}  ΔA {res[w]['dA']}  B {res[w]['B']} (v1 pooled B {res['v1']['B']})")
print(f"v1 pooled: B {res['v1']['B']}  C {res['v1']['C']}  false-stop e_lat p50/p95 {res['v1']['fs_p50']:.1f}/{res['v1']['fs_p95']:.1f}")
json.dump(res, open(OUT/'item1_sweep.json', 'w'), indent=1, default=float)
