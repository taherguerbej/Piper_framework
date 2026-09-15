"""Finalize reviewed preparation, preserving STEP92's prior freeze and pending record."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORK = HERE.parents[1]
ISAAC = Path('/mnt/data/isaac_so_arm101')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def main():
    previous = HERE/'analysis_freeze.json'
    backup = HERE/'analysis_freeze.STEP92.json'
    if backup.exists():
        raise FileExistsError('Already finalized; do not overwrite the history')
    base = json.loads(previous.read_text())
    support = json.loads((HERE/'prepared/random_support_plan.json').read_text())
    if any(Path(j['cell']).exists() for j in support['jobs']):
        raise ValueError('Random support already started')
    root = Path(base['training_plan']).parent
    if any(root.glob('wd1_wt0_seed*/validation_seed*')):
        raise ValueError('Policy validation already started')
    backup.write_bytes(previous.read_bytes())
    pending = HERE/'prepared/evaluator_comparator_confirmation.json'
    (HERE/'prepared/evaluator_comparator_confirmation.PENDING.json').write_bytes(pending.read_bytes())
    proposed = json.loads((HERE/'prepared/evaluator_comparator_confirmation.PROPOSED.json').read_text())
    for section in ('source_sha256', 'evidence'):
        for p, digest in proposed[section].items():
            if sha(p) != digest:
                raise ValueError(f'Changed proposed proof: {p}')
    starts = HERE/'evaluator_compat/accepted_starts.json'
    data = json.loads(starts.read_text())
    if len(data['rows']) != 12 or any(r['over_cap'] for r in data['rows']):
        raise ValueError('Accepted-start proof incomplete')
    proposed['source_sha256'][str(HERE/'evaluator_compat/check_accepted_starts.py')] = sha(HERE/'evaluator_compat/check_accepted_starts.py')
    proposed['evidence'][str(starts)] = sha(starts)
    for row in data['rows']:
        for name in ('ap2.npz', 'start_state.npz'):
            p = Path(row['cell'])/name
            proposed['evidence'][str(p)] = sha(p)
    proposed['reviewed_at'] = datetime.now(timezone.utc).isoformat()
    proposed['review'] = ('Accepted for the existing comparator cells after source/hash review and accepted-start supplement. '
                          'No live rerun; no general waiver for modified diagnostic harness. '
                          'Initial FK sanity tolerance 2um rejected a 2.89um float32 discrepancy; 10um sanity check passed; '
                          'all accepted windows <=411px vs 4992px cap.')
    save(pending, proposed)
    paths = set(base['source_sha256'])
    paths.update(str(FORK/n) for n in ('AP_DIAGNOSTICS_PREREG_2026-09-15.md', 'AP_BEST_RETURN_DRAFT_2026-09-15.md',
                                      'tools/ap_prepare_diagnostics.py', 'tools/ap_estimated_memory.py', 'tools/ap_readability_audit.py',
                                      'tools/test_ap_phase_d_readout.py', 'tools/test_ap_estimated_memory.py', 'tools/test_ap_readability_audit.py'))
    paths.update(str(p) for p in (HERE/'prepared').glob('*.json') if not p.name.endswith(('.PENDING.json','.PROPOSED.json')))
    paths.add(str(HERE/'prepared/estimated_memory_harness.patch'))
    base.update(version=2, frozen_at=datetime.now(timezone.utc).isoformat(),
                frozen_by='Codex, operator-authorized preparation; supplement to STEP92 before random/policy validation',
                previous_freeze=str(backup), previous_freeze_sha256=sha(backup),
                reason='Accept exhaustive offline comparator compatibility plus s0 check; extend source pins to diagnostic preparation',
                source_sha256={p:sha(p) for p in sorted(paths)})
    save(previous, base)
    print('Compatibility confirmation promoted; revised analysis freeze written before validation.')


if __name__ == '__main__':
    main()
