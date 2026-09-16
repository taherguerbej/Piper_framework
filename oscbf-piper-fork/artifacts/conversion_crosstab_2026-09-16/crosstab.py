"""Acquisition -> conversion -> best-view-retention cross-tab on the validation pool (CPU, read-only).

Answers: of the episodes that reach a TRUE-CLEAR view, which convert to a correct stop, and for those that do not,
WHICH LAYER lost it -- fixation (never held a clear view 10 consecutive decisions) or acceptance (held it, but the
claim/vf_hat gate never accepted 10 in a row). Also reports best-view retention, which the first_stop_v1 endpoint
is blind to: an episode that reaches vf 0.85 and wanders off scores identically to one that never saw anything.

Self-check: the A/B/C classification here is recomputed from the raw arrays and MUST reproduce the frozen
registered counts for all seven rows, or the script aborts.
"""
import json, sys
from pathlib import Path
import numpy as np

I = Path('/mnt/data/isaac_so_arm101/p3_results')
SEEDS = [22345, 22346, 22347]
BUDGET, HOLD, CLEAR = 300, 10, 0.9
VF_LO, VF_HI = 0.9, 1.036

ROWS = {
    'circle':   lambda s: I/f'phaseC/validation/circle_seed{s}',
    'random':   lambda s: I/f'phaseD/validation_random_support_20260915/random_seed{s}',
    'rl_seed0': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}',
    'rl_seed1': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
    'rl_seed2': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}',
    'hat_W3':   lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W3_seed{s}',
    'hat_W30':  lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W30_seed{s}',
    'true_W30': lambda s: I/f'tier1_memory_hat_2026-09-16/true_W30_seed{s}',   # optional, present only if run
}
FROZEN = {'circle': 161, 'random': 148, 'rl_seed0': 156, 'rl_seed1': 161, 'rl_seed2': 153,
          'hat_W3': 148, 'hat_W30': 162}


def longest_run(mask):
    """Longest run of consecutive True in a 1-D bool array."""
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        if cur > best:
            best = cur
    return best


def load_cell(d):
    a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); ss = np.load(d/'start_state.npz')
    N = a['vf'].shape[1]
    # Contract truth mapping: s_0 = start_state.vf ; s_k = ap2.vf[k-1] for k>=1.  Decision at s_k is exited[k].
    T = np.empty((BUDGET+1, N)); T[0] = ss['vf']; T[1:] = a['vf'][:BUDGET]
    ex = a['exited'][:BUDGET+1]
    return dict(T=T, exited=ex, claim_run=a['claim_run'][:BUDGET+1], vf_hat=ad['vf_hat'][:BUDGET+1],
                claim=ad['claim'][:BUDGET+1], border=ad['border_px'][:BUDGET+1], fk=ad['fk_clear'][:BUDGET+1],
                vcmd=a['v_cmd'][:BUDGET+1], vexec=a['v_exec'][:BUDGET+1], N=N)


def analyse(d):
    c = load_cell(d); N = c['N']; T = c['T']
    out = []
    for e in range(N):
        t = T[:, e]; ex = c['exited'][:, e]
        idx = np.flatnonzero(ex)
        k = int(idx[0]) if idx.size else None                      # first True, chronological
        clear = t >= CLEAR
        ever = bool(clear.any())
        if k is not None:
            bucket = 'A' if t[k] >= CLEAR else 'B'
        else:
            bucket = 'C'
        # --- layer attribution, only meaningful for episodes that reached a clear view but did not convert
        clear_run = longest_run(clear[1:])                          # decisions 1..300
        accept = c['claim'][:, e] & (c['vf_hat'][:, e] >= VF_LO) & (c['vf_hat'][:, e] <= VF_HI)
        accept_run = longest_run(accept[1:])
        accept_while_clear = longest_run((accept & clear)[1:])
        first_clear = int(np.argmax(clear)) if ever else -1
        cs = clear[1:]                                              # per-decision clear mask
        n_clear = int(cs.sum())
        def frac(m):
            return float((m[1:] & cs).sum()/n_clear) if n_clear else float('nan')
        stalled = (c['vcmd'][:, e] > 0.010) & (c['vexec'][:, e] < 0.002)
        out.append(dict(
            bucket=bucket, stop_k=k, ever_clear=ever, first_clear_k=first_clear,
            clear_run=int(clear_run), accept_run=int(accept_run), accept_while_clear=int(accept_while_clear),
            n_clear_steps=n_clear,
            f_noclaim=frac(~c['claim'][:, e]), f_lo=frac(c['vf_hat'][:, e] < VF_LO),
            f_hi=frac(c['vf_hat'][:, e] > VF_HI), f_border=frac(c['border'][:, e] < 20.0),
            f_nofk=frac(~c['fk'][:, e]),
            max_vf=float(t.max()), argmax_k=int(t.argmax()), terminal_vf=float(t[-1]),
            vf_at_stop=float(t[k]) if k is not None else float('nan'),
            near_best=int((t >= t.max()-0.05).sum()), stall_rows=int(stalled.sum()),
        ))
    return out


def main():
    report = {}
    for name, f in ROWS.items():
        cells = [f(s) for s in SEEDS]
        if not all((d/'ap2.npz').exists() for d in cells):
            continue
        recs = [r for d in cells for r in analyse(d)]
        A = sum(r['bucket'] == 'A' for r in recs)
        if name in FROZEN and A != FROZEN[name]:
            sys.exit(f"SELF-CHECK FAILED {name}: recomputed A={A}, frozen={FROZEN[name]}")
        report[name] = dict(recs=recs, A=A, n=len(recs))
    json.dump({k: {'A': v['A'], 'n': v['n']} for k, v in report.items()}, sys.stdout, indent=2)
    print()
    np.save('/mnt/data/oscbf-piper-fork/artifacts/conversion_crosstab_2026-09-16/recs.npy',
            {k: v['recs'] for k, v in report.items()}, allow_pickle=True)
    print("self-check PASSED for all present rows; records saved")


if __name__ == '__main__':
    main()
