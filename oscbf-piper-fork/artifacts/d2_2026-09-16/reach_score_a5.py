"""D2-2 AMENDMENT 5 scorer (approved 2026-09-16 22:10, clauses a-d): same primary, same premise, veto re-specified.
D2-2 §3/§4: reach_success over all 384 scenes, paired D2 - OFF; latched counts; reach-given-latch; errors; vetoes; decision."""
import sys, os, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path(os.environ.get('D2_ROOT', '/mnt/data/isaac_so_arm101/p3_results/d2_2_reach_2026-09-16')); SEEDS = [int(x) for x in os.environ.get('D2_SEEDS', '22345 22346 22347').split()]; B = 300   # D2-2b: pool from the env, default unchanged
def load(arm):
    R = dict(succ=[], lat=[], err=[], end=[], inter=[], keys=[], to=[], lat_est_err=[], t_reach=[])
    for s in SEEDS:
        d = I/f'{arm}_seed{s}'; a = np.load(d/'ap2.npz'); pe = np.load(d/'per_env.npz'); N = a['vf'].shape[1]
        ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1); lat = a['reach_latched'].astype(bool); ra = a['reach_reached_at']; rs = int(a['reach_start_k'])
        succ = ra >= 0; err = a['reach_err_at_reached']; re_ = np.stack(list(a['reach_err'])) if a['reach_err'].ndim == 2 else a['reach_err']
        end = re_[-1]; inter = pe['inter_arm_min'][rs:].min(0)
        le = np.linalg.norm(a['reach_latch_est_root'] - a['target_root'], axis=-1) * 1000
        R['succ'] += succ.astype(int).tolist(); R['lat'] += lat.tolist(); R['err'] += (err * 1000).tolist(); R['end'] += (end * 1000).tolist(); R['inter'] += inter.tolist()
        R['keys'] += [(s, i) for i in range(N)]; R['to'] += (k1 < 0).tolist(); R['lat_est_err'] += le.tolist(); R['t_reach'] += (ra - rs).tolist()
    return {k: (np.array(v) if k != 'keys' else v) for k, v in R.items()}
D, O = load('d2'), load('off')
assert D['keys'] == O['keys']
for name, R in (('D2', D), ('OFF', O)):
    lat = R['lat']; s = R['succ'].astype(bool); e = R['err'][s]; end = R['end']
    print(f"{name:4s} latched {lat.sum():3d}/384 (timeouts {R['to'].sum()}, of which latched {int((lat & R['to']).sum())}) | reach_success {s.sum():3d}/384 | given latch {s[lat].sum()}/{lat.sum()} = {s[lat].mean() if lat.any() else float('nan'):.3f} | "
          f"err_at_reached p50/p95/max {np.median(e) if e.size else float('nan'):.1f}/{np.percentile(e,95) if e.size else float('nan'):.1f}/{e.max() if e.size else float('nan'):.1f} mm | end err (latched) p50 {np.median(end[lat]) if lat.any() else float('nan'):.1f} max {end[lat].max() if lat.any() else float('nan'):.0f} mm | "
          f"latched but end > 100 mm: {int((lat & (end > 100)).sum())} | inter_arm_min < 0.05 during reach: {int((R['inter'][lat] < 0.05).sum())}, < 0.02: {int((R['inter'][lat] < 0.02).sum())} | latch est err p50/max {np.median(R['lat_est_err'][lat]) if lat.any() else float('nan'):.1f}/{R['lat_est_err'][lat].max() if lat.any() else float('nan'):.1f} mm | t_reach p50 {np.median(R['t_reach'][s]) if s.any() else float('nan'):.0f}")
p = paired(D['succ'], O['succ'], D['keys'], O['keys']); dA = int(D['succ'].sum() - O['succ'].sum())
gl = D['succ'][D['lat']].mean() if D['lat'].any() else 0.0; gl_off = O['succ'][O['lat']].mean() if O['lat'].any() else 0.0
# amendment 5 (DRAFT): (a) wrong-estimate veto = a LATCHED env ending > 100 mm whose latch estimate is itself > 20 mm off (the registered
# intent: 'a confidently wrong estimate reached with confidence'); (b) reacher-failure budget = latched envs with an ACCURATE estimate
# (<= 20 mm) ending > 100 mm must not exceed v5-R's own in-env failure rate, 1 - 0.9621 = 3.79 % of the latched envs; (c) contact unchanged.
far = D['lat'] & (D['end'] > 100); wrong = far & (D['lat_est_err'] > 20); rfail = far & (D['lat_est_err'] <= 20)
budget = 0.0379 * D['lat'].sum()
rfail_clear = rfail & (D['inter'] < 0.05)   # (d) operator's edit: a reacher failure with a clearance violation or contact is a veto regardless of the budget
veto = int(wrong.sum()) == 0 and int(rfail.sum()) <= budget and int(rfail_clear.sum()) == 0 and int((D['inter'][D['lat']] < 0.02).sum()) == 0
print(f"amendment 5 vetoes: wrong-estimate reaches {int(wrong.sum())} (must be 0) | reacher failures with an accurate estimate {int(rfail.sum())} (budget {budget:.1f} = 3.79 % of {D['lat'].sum()} latched) | reacher failures with clearance < 0.05 m {int(rfail_clear.sum())} (must be 0) | contacts {int((D['inter'][D['lat']] < 0.02).sum())}")
print(f"\nPRIMARY reach_success paired D2 - OFF on 384 scenes: {D['succ'].sum()} vs {O['succ'].sum()}  Δ {p['delta_hat']:+.4f} ({dA:+d})  Tango95 [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}]  discordant {p.get('n_discordant','?')}")
print(f"reach-given-latch: D2 {gl:.3f}  OFF {gl_off:.3f}  (premise falsifier: OFF < 0.90) | vetoes: {'OK' if veto else 'VETOED'}")
closed = p['tango95'][0] > 0 and dA >= 6 and gl >= 0.90 and veto and gl_off >= 0.90
print("DECISION (§4):", "PIPELINE CLOSED on this plant" if closed else ("NOT closed — " + ("premise: OFF reach-given-latch < 0.90" if gl_off < 0.90 else "veto" if not veto else "D2 reach-given-latch < 0.90 (estimate not reacher-grade)" if gl < 0.90 else "Δ below the floor / interval includes 0")))
