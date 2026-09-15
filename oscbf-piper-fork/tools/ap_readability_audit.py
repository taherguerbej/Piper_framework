"""CPU-only first-episode tangent-gradient audit. Never changes stored evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ISAAC = Path('/mnt/data/isaac_so_arm101')
sys.path.insert(0, str(ISAAC / 'scripts/rsl_rl'))
from phasea_common import load_contract_frozen, load_cell, outcomes


def first_prefix(amp, terminal):
    """Driving commands strictly before terminal; exclude every subsequent re-entry."""
    drive = np.asarray(amp) > 0
    return np.logical_and.accumulate(drive, axis=0) & (np.arange(len(drive))[:, None] < terminal[None])


def basis(rays):
    r = rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
    a = np.zeros_like(r)
    a[:, 2] = 1
    a[np.abs(r[:, 2]) >= .9] = [1, 0, 0]
    x = np.cross(r, a)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    return np.stack((x, np.cross(r, x)), axis=-1)


def fit_angles(X, truth, estimate, floor=1.):
    raw = np.einsum('nwi,nwj->nij', X, X)
    eigen = np.linalg.eigvalsh(raw)
    G = raw + 1e-8 * np.eye(2)
    gt = np.linalg.solve(G, np.einsum('nwi,nw->ni', X, truth)[..., None])[..., 0]
    gh = np.linalg.solve(G, np.einsum('nwi,nw->ni', X, estimate)[..., None])[..., 0]
    nt, nh = np.linalg.norm(gt, axis=-1), np.linalg.norm(gh, axis=-1)
    angles = np.degrees(np.arccos(np.clip(np.sum(gt * gh, axis=-1) / np.maximum(nt * nh, 1e-12), -1, 1)))
    return angles, nt >= floor, nh >= floor, eigen


def audit_arrays(vf, hat, live, dop, op, target, amp, terminal, W, stride=5, seed=0):
    T, N = vf.shape
    prefix = first_prefix(amp, terminal)
    finite_live = live & np.isfinite(hat)
    shuffled = hat.copy()
    rng = np.random.default_rng(seed)
    # Preserve each environment's eligible value distribution and invalid-data mask.
    for n in range(N):
        ids = np.flatnonzero(prefix[:, n] & finite_live[:, n])
        shuffled[ids, n] = hat[rng.permutation(ids), n]
    dt, dh, ds = (np.diff(x, axis=0) for x in (vf, hat, shuffled))
    rows, null, eig, passed = [], [], [], []
    by_scene = [[] for _ in range(N)]
    candidate, eligible, truth_floor = 0, 0, 0
    for k in range(W + 1, min(T, 301), stride):
        # Decision k reads observations through post row k-1 = state s_k.
        # W deltas: dop[k-W:k] paired with diff(vf)[k-W-1:k-1].
        valid = prefix[k-W-1:k].all(axis=0) & finite_live[k-W-1:k].all(axis=0)
        valid &= k < terminal
        candidate += int((k < terminal).sum())
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        eligible += len(ids)
        D = np.transpose(dop[k-W:k, ids], (1, 0, 2))
        B = basis(target[ids] - op[k-1, ids])
        X = D @ B
        truth = dt[k-W-1:k-1, ids].T
        est = dh[k-W-1:k-1, ids].T
        angle, keep, ok, eigen = fit_angles(X, truth, est)
        shuffled_angle = fit_angles(X, truth, ds[k-W-1:k-1, ids].T)[0]
        truth_floor += int(keep.sum())
        rows.extend(angle[keep].tolist())
        null.extend(shuffled_angle[keep].tolist())
        eig.extend(eigen.tolist())
        passed.extend(ok[keep].tolist())
        for n, a in zip(ids[keep], angle[keep]):
            by_scene[n].append(float(a < 45))
    def summary(a):
        return {'n': len(a), 'within_45': float(np.mean(np.array(a) < 45)) if a else None,
                'within_22p5': float(np.mean(np.array(a) < 22.5)) if a else None,
                'median_angle_deg': float(np.median(a)) if a else None}
    ev = np.asarray(eig)
    return {'window_transitions': W, 'span_ms': W / 30 * 1000, 'candidate_windows': candidate,
            'fully_valid_first_episode_windows': eligible, 'truth_gradient_ge_1_windows': truth_floor,
            'estimate': summary(rows), 'time_shuffle': summary(null),
            'estimated_gradient_floor_pass_fraction': float(np.mean(passed)) if passed else None,
            'raw_eigen_ratio_median': float(np.median(ev[:, 0] / np.maximum(ev[:, 1], 1e-30))) if len(ev) else None,
            'scene_fractions_within_45': [float(np.mean(a)) if a else None for a in by_scene]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cells', nargs='+', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    contract = load_contract_frozen()
    results = []
    for i, cell in enumerate(args.cells):
        d = load_cell(cell)
        z, a = d['ap2'], d['adapter']
        terminal = np.array([o.termination_step for o in outcomes(d, contract)])
        arrays = dict(vf=z['vf'].astype(float), hat=a['vf_hat'].astype(float), live=a['src'] == 0,
                      dop=z['dop'].astype(float), op=a['opt_pos_root'].astype(float),
                      target=z['target_root'].astype(float), amp=z['amp'], terminal=terminal)
        item = {'cell': str(cell), 'windows': [audit_arrays(**arrays, W=W, seed=1000+i) for W in (3, 30)]}
        results.append(item)
        print(cell.name, [(w['window_transitions'], w['estimate']['within_45'], w['time_shuffle']['within_45'],
                         w['truth_gradient_ge_1_windows']) for w in item['windows']], flush=True)
        for value in d.values():
            if hasattr(value, 'close'):
                value.close()
    result = {'scope': 'Offline comparator trajectories, first uninterrupted driving episode; true-target frame and measured motion. '
                       'Truth-gradient-floor selected windows. Overlapping windows are dependent; no row-level confidence intervals. '
                       'A local trajectory fit is not an optimal heading. No actor-memory causal conclusion.',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'cells': results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
