"""Prepare commands/manifests and an UNAPPLIED harness patch; no GPU or evidence mutation."""
import ast
import difflib
import json
from pathlib import Path
import argparse
import ap_phase_d_grid as grid

FORK = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def memory_patch():
    source = grid.SCRIPTS/'ap1_osc.py'
    original = source.read_text()
    new = original
    edits = [
        ('args_cli = parser.parse_args()',
         'parser.add_argument("--vf-source", choices=("true", "hat"), default="true", help="memory only: estimated visibility experiment")\n'
         'args_cli = parser.parse_args()\n'
         'if args_cli.vf_source == "hat" and (args_cli.mode != "ap2" or args_cli.driver != "memory"):\n'
         '    parser.error("--vf-source hat requires --mode ap2 --driver memory")'),
        ('        self.phi_tab = None',
         '        self.hat_memory = None\n'
         '        if kind == "memory" and args_cli.vf_source == "hat":\n'
         '            from ap_estimated_memory import EstimatedMemory\n'
         '            self.hat_memory = EstimatedMemory(N, dev, args_cli.mem_window, args_cli.mem_floor, dt, v_nom)\n'
         '        self.phi_tab = None'),
        ('                    dirs = drv.command(k, vf_prev, last_dop, dvf_prev, rt_w, up_w, probe, exec_w)',
         '                    if drv.hat_memory is not None:\n'
         '                        dirs = drv.hat_memory.command(k, ada.last_vf_hat, ada.last_src == 0, last_dop,\n'
         '                                                       rt_w, up_w, (~exited) & (k < args_cli.ap2_steps))\n'
         '                        drv.phi = drv.hat_memory.phi\n'
         '                        drv.n_turn = drv.hat_memory.n_turn\n'
         '                    else:\n'
         '                        dirs = drv.command(k, vf_prev, last_dop, dvf_prev, rt_w, up_w, probe, exec_w)'),
        ('    (out / "ap1_osc.json").write_text(json.dumps(res, indent=2, default=float))',
         '    if AP2 and drv.hat_memory is not None:\n'
         '        np.savez_compressed(out / "estimated_memory.npz", **drv.hat_memory.arrays())\n'
         '        res["estimated_memory"] = {"vf_source": "hat", "window_transitions": args_cli.mem_window,\n'
         '                                   "floor": args_cli.mem_floor, "frame": "executor tangent, privileged pointing"}\n'
         '    (out / "ap1_osc.json").write_text(json.dumps(res, indent=2, default=float))')]
    for old, replacement in edits:
        if new.count(old) != 1:
            raise ValueError('Harness anchor changed: '+old)
        new = new.replace(old, replacement)
    ast.parse(new)
    rel = 'isaac_so_arm101/scripts/rsl_rl/ap1_osc.py'
    patch = ''.join(difflib.unified_diff(original.splitlines(True), new.splitlines(True), fromfile='a/'+rel, tofile='b/'+rel))
    module = (FORK/'tools/ap_estimated_memory.py').read_text()
    patch += ''.join(difflib.unified_diff([], module.splitlines(True), fromfile='/dev/null',
                         tofile='b/isaac_so_arm101/scripts/rsl_rl/ap_estimated_memory.py'))
    return patch


def prepare(root, out):
    plan = grid.load_plan(root)
    grid.verify_pins(plan)
    if grid.config_state(root, plan, 'wd1_wt0') != grid.NOT_VALIDATED:
        raise ValueError('Preparation requires policy validation not started')
    out.mkdir(parents=True, exist_ok=False)
    support = root.parent/'validation_random_support_20260915'
    random_cells, jobs = [], []
    for seed in grid.SEEDS:
        cell = support/f'random_seed{seed}'
        if cell.exists():
            raise ValueError('Random support already exists; cannot claim pre-result preparation')
        argv = grid.eval_args(cell, 'UNUSED', seed)
        idx = argv.index('--policy-ckpt'); del argv[idx:idx+2]
        argv[argv.index('--driver')+1] = 'random'
        random_cells.append(str(cell))
        jobs.append({'scene_seed': seed, 'command': argv, 'cell': str(cell)})
    write(out/'random_support_plan.json', {
        'scope': 'Prepared only. Run serially AFTER seed1 and amendment freeze; original harness, no diagnostic patch.',
        'training_plan': str(root/'plan.json'), 'training_plan_sha256': grid.digest(root/'plan.json'),
        'driver_rng': 'SeedSequence([scene_seed,5151,env_id])', 'jobs': jobs})
    policies = {}
    for seed in (0, 1, 2):
        p = plan['policies'][f'wd1_wt0_seed{seed}']
        policies[str(seed)] = {'cells': [str(Path(p['dir'])/f'validation_seed{s}') for s in grid.SEEDS],
                              'geometry': p['geometry'], 'checkpoint': p['checkpoint'],
                              'complete': str(Path(p['dir'])/'COMPLETE.json'),
                              'health': str(root/f'health_seed{seed}.json')}
    write(out/'validation_readout_manifest.json', {
        'pool': 'validation', 'training_root': str(root), 'configuration': 'wd1_wt0',
        'analysis_freeze': str(out.parent/'analysis_freeze.json'),
        'comparators': {'circle': [str(grid.ISAAC/f'p3_results/phaseC/validation/circle_seed{s}') for s in grid.SEEDS],
                        'random': random_cells}, 'policies': policies,
        'observation_reference': [str(grid.ISAAC/f'p3_results/stage0b/k1_mixed/circle_seed{s}') for s in (12345,12346,12347)],
        'circle_geometry': str(root/'circle_geometry.json'),
        'confirmation': str(out/'evaluator_comparator_confirmation.json')})
    # This placeholder is deliberately NOT PASS. A future reviewer must supply real hashed evidence.
    write(out/'evaluator_comparator_confirmation.json', {
        'status': 'PENDING', 'source_sha256': {}, 'evidence': {},
        'required': 'Resolve corrected evaluator/comparator compatibility with confirmation evidence before policy validation.'})
    patch = memory_patch()
    (out/'estimated_memory_harness.patch').write_text(patch)
    write(out/'patch_status.json', {'status': 'UNAPPLIED_CPU_PREPARATION', 'base_harness_sha256': grid.digest(grid.SCRIPTS/'ap1_osc.py'),
          'patch_sha256': grid.digest(out/'estimated_memory_harness.patch'),
          'required_before_use': ['isolated source checkout/root', 'legacy no-op and hat-mode live smoke',
                                  'final source freeze', 'no concurrent Isaac process']})
    print(f'Prepared {len(jobs)} random support cells, validation manifest and UNAPPLIED memory patch in {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    prepare(a.root.resolve(), a.out.resolve())
