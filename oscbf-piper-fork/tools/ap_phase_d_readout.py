"""Frozen-analysis preparation: first_stop_v1 readout and validation-only V-HALT.

Reads existing cells only. Never launches a simulation or selects a benchmark winner.
Missing evidence raises, rather than becoming a scientific failure.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ISAAC = Path('/mnt/data/isaac_so_arm101')
sys.path.insert(0, str(ISAAC / 'scripts/rsl_rl'))
from phasea_common import load_cell, load_contract_frozen, outcomes, cell_seed
from report_ap_paired_stats import scene_fingerprint
from ap_paired_stats import paired_table, tango_score_ci, mcnemar_exact_p, tango_score_statistic
from scipy.stats import norm
from phasea_f5_localisation import band_of, BAND_NAMES
import rl_ap_obs_spec_v0 as V0
import rl_ap_obs_spec_v1 as V1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distribution(values):
    a = np.asarray(values, dtype=float).reshape(-1)
    x = a[np.isfinite(a)]
    return {'n': int(len(a)), 'finite_n': int(len(x)),
            'p10': float(np.percentile(x, 10)) if len(x) else None,
            'p50': float(np.median(x)) if len(x) else None,
            'p90': float(np.percentile(x, 90)) if len(x) else None,
            'p95': float(np.percentile(x, 95)) if len(x) else None}


def localisation(values):
    out = distribution(values)
    x = np.asarray(values, dtype=float)
    # Missing estimates remain in denominators and are not successes.
    out.update(P_le_20mm=float(np.mean(np.isfinite(x) & (x <= 20))) if x.size else None,
               P_le_30mm=float(np.mean(np.isfinite(x) & (x <= 30))) if x.size else None)
    return out


def paired(a, b, keys_a, keys_b):
    for keys in (keys_a, keys_b):
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate scenes: repeats cannot be pooled')
    t = paired_table(a, b, keys_a, keys_b)
    lo, hi = tango_score_ci(t.b, t.c, t.n)
    # The legacy NI helper deliberately excludes margin=0. Use its underlying score
    # at the superiority null directly; no-discordance score is undefined, CI is not.
    statistic = tango_score_statistic(0., t.b, t.c, t.n)
    p_value = float(norm.sf(statistic)) if np.isfinite(statistic) else None
    if p_value is not None and ((p_value < .025) != (lo > 0)):
        raise ValueError('Tango/Nam inconsistency')
    return {**t.as_dict(), 'tango95': [float(lo), float(hi)],
            'exact_mcnemar_p': float(mcnemar_exact_p(t.b, t.c)),
            'nam_superiority_p': p_value, 'lower_gt_zero': bool(lo > 0)}


def decide(comparisons):
    if set(comparisons) != {'0', '1', '2'}:
        raise ValueError('All three distinct training seeds required')
    for row in comparisons.values():
        if set(row) != {'circle', 'random'}:
            raise ValueError('Both comparators required for every policy')
        for result in row.values():
            if result['n'] != 384 or not np.isfinite(result['tango95']).all():
                raise ValueError('Incomplete or invalid comparison')
    return 'PASS' if all(r['tango95'][0] > 0 for row in comparisons.values() for r in row.values()) else 'FAIL'


def obs_summary(X, vf, fields):
    regimes = np.where(vf >= .9, 0, np.where(vf <= .1, 2, 1))
    out, offset = {}, 0
    for field in fields:
        # Historical stage0_obs_table uses mean component for multi-dimensional fields.
        x = X[..., offset:offset + field.dim].mean(axis=-1)
        offset += field.dim
        binary = field.name in {'claim', 'latched', 'src_live', 'src_bridge', 'src_prior', 'stop_hot'}
        for rid, name in enumerate(('CLEAR', 'PARTIAL', 'HIDDEN')):
            v = x[regimes == rid]
            out[f'{field.name}/{name}'] = {**distribution(v),
                'prevalence': float(np.mean(v)) if binary and len(v) else None}
    return out


def summarize_cells(cells, expected_seeds, expected_driver=None):
    if len(cells) != len(expected_seeds):
        raise ValueError('Missing scene-seed cells')
    contract = load_contract_frozen()
    records, keys, fired, stop_errors, walls, cbfs, actual_speed = [], [], [], [], [], [], []
    bins = {b: [] for b in BAND_NAMES}
    obs = {v: [] for v in ('v0', 'v1')}
    truths, drift, wall_seconds, cell_counts = [], [], [], []
    n_stall_rows, n_stall_envs, n_missing_s0, input_hashes = 0, 0, 0, {}
    for cell, seed in zip(map(Path, cells), expected_seeds):
        d = load_cell(cell)
        if cell_seed(d) != seed:
            raise ValueError(f'Wrong scene seed/order: {cell}')
        if expected_driver is not None and d['json']['ap2']['driver'] != expected_driver:
            raise ValueError(f'Wrong driver identity: {cell}')
        z, a, pe = d['ap2'], d['adapter'], d['per_env']
        os_ = outcomes(d, contract)
        if len(os_) != 128 or int(z['ctrl_start']) != 0:
            raise ValueError('Expected direct-start N=128')
        fingerprint = scene_fingerprint(cell).tolist()
        keys.extend(fingerprint)
        records.extend({'seed': seed, 'env_id': e, 'fingerprint': fingerprint[e], **o.to_dict()}
                       for e, o in enumerate(os_))
        cell_counts.append({'seed': seed, 'correct_stop_at_300': sum(o.correct_stop_at_300 for o in os_), 'n': len(os_)})
        terminal = np.array([o.termination_step for o in os_])
        T, N = z['vf'].shape
        pre = np.arange(T)[:, None] < terminal[None]
        drive = pre & (z['amp'] > 0)
        bad = drive & (z['v_cmd'] > .010) & (z['v_exec'] < .002)
        n_stall_rows += int(bad.sum()); n_stall_envs += int(bad.any(axis=0).sum())
        ratio = np.ones_like(z['v_cmd'], dtype=float)
        np.divide(z['v_exec'], z['v_cmd'], out=ratio, where=z['v_cmd'] > 0)
        walls.extend(np.clip(ratio[drive], 0, 1).tolist())
        cbfs.extend(pe['cbf_env'][drive].tolist())
        actual_speed.extend((np.linalg.norm(z['dop'], axis=-1) / float(z['dt']))[drive].tolist())
        q = pe['q_right']
        # Preserve historical F2b drift reference row 20; also expose first-episode scope separately.
        drift.append({'seed': seed, 'historical_row20_max_rad': float(np.abs(q-q[20:21]).max()),
                      'historical_row20_envs_gt_0p015': int((np.abs(q-q[20:21]).max(axis=(0, 2)) > .015).sum())})
        ep = a['point_err_mm']
        check = np.abs(np.linalg.norm(a['p_est_root'] - z['target_root'][None], axis=-1) * 1000 - ep)
        if np.any(check[(a['src'] == 0) & pre] > .05):
            raise ValueError('Localization label/frame mismatch')
        for e, o in enumerate(os_):
            k = o.first_stop_step
            if k is None:
                continue
            if k == 0:
                n_missing_s0 += 1
                stop_errors.append(float('nan'))
                continue
            stop_errors.append(float(ep[k-1, e]))
            window = ep[max(0, k-10):k, e]
            fired.extend(window.tolist())
            for value, bid in zip(window, band_of(a['vf_hat'][max(0, k-10):k, e])):
                bins[BAND_NAMES[bid]].append(float(value))
        # Same-row reconstructed post observations; first-episode through terminal state only.
        # s0 is unavailable for historical comparators and omitted consistently on both sides.
        for name, spec in (('v0', V0), ('v1', V1)):
            X, _ = spec.assemble_from_cell(cell)
            if not np.isfinite(X).all() or X.shape[:2] != pre.shape:
                raise ValueError('Observation assembly shape/finite error')
            obs[name].append(X[pre])
        truths.append(z['vf'][pre])
        wall_seconds.append(float(d['json']['wall_clock_s']))
        for f in cell.glob('*.npz'):
            input_hashes[str(f)] = digest(f)
        input_hashes[str(cell/'ap1_osc.json')] = digest(cell/'ap1_osc.json')
        for value in d.values():
            if hasattr(value, 'close'):
                value.close()
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate scenes within replicate')
    vf = np.concatenate(truths)
    flags = ('correct_stop_at_150', 'correct_stop_at_300', 'true_clear_at_150', 'true_clear_at_300')
    report = {'n': len(records), 'by_scene_seed': cell_counts,
              **{f: sum(bool(r[f]) for r in records) for f in flags},
              'buckets': {label: sum(r['termination_reason'] == reason for r in records)
                          for label, reason in [('A', 'CORRECT_STOP'), ('B', 'FALSE_STOP'), ('C', 'TIMEOUT')]},
              'stall_diagnostic': {'rows': n_stall_rows, 'envs': n_stall_envs,
                                   'predicate': 'preterminal command>10mm/s and wall-projected command<2mm/s; not actual measured speed'},
              'localisation_at_first_stop_mm': localisation(stop_errors),
              'localisation_fired_window_mm': localisation(fired),
              'localisation_fired_window_by_vfhat_band_mm': {b: localisation(v) for b, v in bins.items()},
              'missing_s0_stop_estimates': n_missing_s0,
              'wall_pass_ratio': distribution(walls), 'cbf_activity_fraction': float(np.mean(cbfs)) if cbfs else None,
              'measured_camera_speed_mps': distribution(actual_speed), 'right_drift': drift,
              'evaluation_wall_clock_s': sum(wall_seconds),
              'observations': {name: obs_summary(np.concatenate(obs[name]), vf, spec.FIELDS)
                               for name, spec in [('v0', V0), ('v1', V1)]},
              'input_sha256': input_hashes, 'per_scene': records}
    return report


def compare_reports(a, b):
    return {endpoint: paired([r[endpoint] for r in a['per_scene']], [r[endpoint] for r in b['per_scene']],
                            [r['fingerprint'] for r in a['per_scene']], [r['fingerprint'] for r in b['per_scene']])
            for endpoint in ('correct_stop_at_300', 'true_clear_at_300', 'correct_stop_at_150')}


def shifts(a, b):
    rows = {}
    for spec in ('v0', 'v1'):
        rows[spec] = {}
        for key, x in a['observations'][spec].items():
            y = b['observations'][spec][key]
            med = None if x['p50'] is None or y['p50'] is None else x['p50'] - y['p50']
            prev = None if x['prevalence'] is None or y['prevalence'] is None else x['prevalence'] - y['prevalence']
            rows[spec][key] = {'median_shift': med, 'prevalence_shift': prev,
                               'flag': bool((med is not None and abs(med) > .10) or (prev is not None and abs(prev) > .10))}
    return rows


def build(manifest):
    freeze = json.loads(Path(manifest['analysis_freeze']).read_text())
    if not freeze.get('source_sha256'):
        raise ValueError('Analysis freeze missing')
    for path, sha in freeze['source_sha256'].items():
        if digest(path) != sha:
            raise ValueError(f'Frozen analysis source changed: {path}')
    pool = manifest['pool']
    seeds = [22345, 22346, 22347] if pool == 'validation' else [12345, 12346, 12347]
    if pool not in ('validation', 'benchmark'):
        raise ValueError('Unknown pool')
    import ap_phase_d_grid as grid
    root = Path(manifest['training_root'])
    plan = grid.load_plan(root)
    grid.verify_pins(plan)
    if digest(root/'plan.json') != freeze['training_plan_sha256']:
        raise ValueError('Training plan differs from analysis freeze')
    config = manifest['configuration']
    state = grid.status(root, plan, quiet=True)
    if state['configs'][config] != grid.VALIDATED:
        raise ValueError('Stored one-time validation is not complete/integrity-checked')
    for seed, p in manifest['policies'].items():
        name = f'{config}_seed{seed}'
        if state['policies'].get(name) != grid.COMPLETE:
            raise ValueError('Training is not complete/integrity-checked')
        expected = plan['policies'][name]
        if p['checkpoint'] != expected['checkpoint'] or p['complete'] != str(Path(expected['dir'])/'COMPLETE.json'):
            raise ValueError('Manifest policy identity differs from frozen plan')
        if pool == 'validation':
            cells = [str(Path(expected['dir'])/f'validation_seed{s}') for s in seeds]
            if p['cells'] != cells:
                raise ValueError('Validation cells differ from frozen plan')
    confirmation = json.loads(Path(manifest['confirmation']).read_text())
    if confirmation.get('status') != 'PASS':
        raise ValueError('Evaluator/comparator confirmation unresolved')
    for section in ('source_sha256', 'evidence'):
        if not confirmation.get(section):
            raise ValueError('Confirmation must identify source pins and evidence')
        for path, sha in confirmation[section].items():
            if digest(path) != sha:
                raise ValueError(f'Confirmation {section} changed: {path}')
    refs = {name: summarize_cells(cells, seeds, name) for name, cells in manifest['comparators'].items()}
    if not {'circle', 'random'}.issubset(refs):
        raise ValueError('Both comparison references required')
    report = {'pool': pool, 'policies': {}, 'comparators': refs,
              'scope': 'Analysis of stored cells; no simulation or selection. V-HALT is validation-only, G1 is benchmark-only.'}
    historical_obs = summarize_cells(manifest['observation_reference'], [12345, 12346, 12347], 'circle')
    circle_geometry = json.loads(Path(manifest['circle_geometry']).read_text())
    report['circle_geometry'] = circle_geometry
    comparisons = {}
    if set(manifest['policies']) != {'0', '1', '2'}:
        raise ValueError('Exactly three training seeds required')
    for seed, p in manifest['policies'].items():
        r = summarize_cells(p['cells'], seeds, 'policy')
        r['paired'] = {name: compare_reports(r, ref) for name, ref in refs.items()}
        r['observation_shift_vs_circle'] = shifts(r, refs['circle'])
        r['observation_shift_vs_k1_mixed_circle'] = shifts(r, historical_obs)
        r['geometry'] = json.loads(Path(p['geometry']).read_text())
        r['geometry_sha256'] = digest(p['geometry'])
        r['checkpoint_sha256'] = digest(p['checkpoint'])
        r['health'] = json.loads(Path(p['health']).read_text())
        if r['health'].get('implementation_flags'):
            raise ValueError('Training health flags require resolution before decision')
        r['training_complete'] = json.loads(Path(p['complete']).read_text())
        for path, sha in r['training_complete'].get('sha256', {}).items():
            if digest(path) != sha:
                raise ValueError('Completed training artifact changed')
        if not r['training_complete'].get('sha256') or r['training_complete']['sha256'].get(p['checkpoint']) != r['checkpoint_sha256']:
            raise ValueError('Unverified checkpoint')
        r['penetration_flag_gt_2x_circle'] = r['geometry']['penetration_rows'] > 2 * circle_geometry['penetration_rows']
        comparisons[seed] = {name: r['paired'][name]['correct_stop_at_300'] for name in ('circle', 'random')}
        report['policies'][seed] = r
    report['confirmation'] = confirmation
    report['confirmation_sha256'] = digest(manifest['confirmation'])
    report['V_HALT' if pool == 'validation' else 'G1'] = decide(comparisons)
    if pool == 'benchmark':
        # Policy A/A is seed 0 on scene seed 12345, not pooled with the primary 384 scenes.
        aa = summarize_cells([manifest['policy_aa_repeat']], [12345], 'policy')
        original = summarize_cells([manifest['policies']['0']['cells'][0]], [12345], 'policy')
        report['policy_aa'] = compare_reports(original, aa)
        if not {'memory', 'oracle'}.issubset(refs):
            raise ValueError('Benchmark §6.1 requires memory/oracle reference rows')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = build(json.loads(args.manifest.read_text()))
    result['manifest_sha256'] = digest(args.manifest)
    result['readout_sha256'] = digest(__file__)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ('pool', 'V_HALT', 'G1') if k in result}))


if __name__ == '__main__':
    main()
