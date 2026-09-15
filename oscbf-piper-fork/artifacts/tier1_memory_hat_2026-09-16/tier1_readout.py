"""Tier 1 readout (CPU, read-only): W=3 vs W=30 estimated-visibility memory driver vs the validation circle.
Pre-registered support = BOTH paired Tango 95% lower bounds > 0: long - short AND long - circle (AP_DIAGNOSTICS_PREREG §Tier 1).
Also reports the controller's own diagnostics from estimated_memory.npz (availability, floor pass, conditioning, heading changes)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools')
import ap_phase_d_readout as R
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]
OUT = I/'tier1_memory_hat_2026-09-16'

def controller_diag(cells):
    rows = {'eligible_frac_of_driving': [], 'floor_pass_frac_of_eligible': [], 'raw_eig_ratio_med': [], 'abs_heading_change_deg_p50': [], 'stuck_turns_per_env': []}
    for c in cells:
        z = np.load(Path(c)/'estimated_memory.npz'); a = np.load(Path(c)/'ap2.npz')
        drive = a['amp'][:z['eligible'].shape[0]] > 0
        el = z['eligible'] & drive
        rows['eligible_frac_of_driving'].append(float(el.sum()/max(drive.sum(), 1)))
        rows['floor_pass_frac_of_eligible'].append(float((z['floor_pass'] & drive).sum()/max(el.sum(), 1)))
        ev = z['raw_eigenvalues'][el]; rows['raw_eig_ratio_med'].append(float(np.median(ev[:, 0]/np.maximum(ev[:, 1], 1e-30))) if len(ev) else None)
        rows['abs_heading_change_deg_p50'].append(float(np.degrees(np.median(np.abs(z['heading_change'][el])))) if el.any() else None)
        rows['stuck_turns_per_env'].append(float(z['stuck'].sum(0).mean()))
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    circle = R.summarize_cells([str(I/f'phaseC/validation/circle_seed{s}') for s in SEEDS], SEEDS, 'circle')
    arms = {}
    for W in (3, 30):
        cells = [str(OUT/f'hat_W{W}_seed{s}') for s in SEEDS]
        arms[W] = R.summarize_cells(cells, SEEDS, 'memory'); arms[W]['controller'] = controller_diag(cells)
    rep = {'circle_correct_stop_at_300': circle['correct_stop_at_300'], 'arms': {}, 'scope': 'validation pool reused prospectively for diagnostics; no tuning; not confirmatory'}
    for W, r in arms.items():
        rep['arms'][str(W)] = {'correct_stop_at_300': r['correct_stop_at_300'], 'buckets': r['buckets'], 'per_scene_seed': [c['correct_stop_at_300'] for c in r['by_scene_seed']],
                               'true_clear_at_300': r['true_clear_at_300'], 'stall_envs': r['stall_diagnostic']['envs'], 'controller': r['controller'],
                               'vs_circle': R.compare_reports(r, circle)}
    rep['long_vs_short'] = R.compare_reports(arms[30], arms[3])
    L, S = rep['long_vs_short']['correct_stop_at_300'], rep['arms']['30']['vs_circle']['correct_stop_at_300']
    rep['prereg_support'] = bool(L['tango95'][0] > 0 and S['tango95'][0] > 0)
    a.out.write_text(json.dumps(rep, indent=2, allow_nan=False)+'\n')
    print(f"circle {circle['correct_stop_at_300']}/384")
    for W in ('3', '30'):
        r = rep['arms'][W]; c = r['vs_circle']['correct_stop_at_300']
        print(f"W={W:2s} correct {r['correct_stop_at_300']:3d}/384 {r['per_scene_seed']} A/B/C {r['buckets']}  vs circle Δ {c['delta_hat']:+.4f} [{c['tango95'][0]:+.4f},{c['tango95'][1]:+.4f}]  "
              f"clear@300 {r['true_clear_at_300']}  stall envs {r['stall_envs']}  eligible {np.mean(r['controller']['eligible_frac_of_driving']):.2f}  floor-pass {np.mean(r['controller']['floor_pass_frac_of_eligible']):.2f}")
    print(f"long − short Δ {L['delta_hat']:+.4f} [{L['tango95'][0]:+.4f},{L['tango95'][1]:+.4f}]   PREREG SUPPORT: {rep['prereg_support']}")

if __name__ == '__main__':
    main()
