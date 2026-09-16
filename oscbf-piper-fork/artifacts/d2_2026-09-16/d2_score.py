"""D2-1 offline scoring (D2_PREREG_2026-09-16 §4-§6). Per arm and seed: the search-phase rule check (gate §6.2), the counter reset
(gate §6.3), then on TIMEOUT envs: verify fires, delivered estimate = mean p_est_root over the 10 firing rows, e_ver vs truth,
verified_and_accurate (<= 30 mm), false verifies (> 30 mm), return feasibility. Paired B - I on common-timeout scenes, Tango 95 %."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
import os
I = Path(os.environ.get('D2_ROOT', '/mnt/data/isaac_so_arm101/p3_results/d2_2026-09-16')); SEEDS = [int(x) for x in os.environ.get('D2_SEEDS', '22345,22346,22347').split(',')]; B = 300; LO, HI, HOLD = 0.90, 1.2, 10
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def load(d):
    a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); ss = np.load(d/'start_state.npz'); pe = np.load(d/'per_env.npz')
    return a, ad, ss, pe
rep = {}; per_scene = {}
for arm in ('best', 'inplace'):
    rep[arm] = dict(n=0, timeouts=0, fallback=0, reached=0, fires=0, acc=0, false=0, e_ver=[], e_false=[], vf_ver=[], regret=[], inter_min=[], rule_mis=0, rule_h0=0, reset_ok=True, has_claim_to=0, has_claim_acc=0, fb_acc=0, dq_end=[], dcam_mm=[])
    for s in SEEDS:
        d = I/f'{arm}_seed{s}'
        if not (d/'ap2.npz').exists(): print(f"{arm} seed {s}: missing"); continue
        a, ad, ss, pe = load(d); N = a['vf'].shape[1]; e = np.arange(N); sched = a['d2_schedule']; RET, SET, VER = int(sched[1]), int(sched[2]), int(sched[3])
        vs = B + RET + SET; ve = vs + VER
        VF = a['vf'].astype(np.float64); vh = ad['vf_hat'].astype(float); cl = ad['claim'].astype(bool)
        ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
        # gate 6.2: search-phase stops == replay on own arrays
        hot = cl & np.isfinite(vh) & (vh >= LO) & (vh <= HI); h = (count10(hot) >= HOLD)[:B]; j = np.where(h.any(0), h.argmax(0), -1); kr = np.where(j >= 0, j + 1, -1)
        mis = kr != k1
        # reset-edge residual, general form: the harness counter also saw the unstored reset frame, so an env hot on rows 0..8 fires
        # at decision 9 regardless of row 9 (the replay fires at 10 if row 9 is hot, else at its next full run)
        h0 = mis & (k1 == 9) & hot[:9].all(0); rep[arm]['rule_mis'] += int((mis & ~h0).sum()); rep[arm]['rule_h0'] += int(h0.sum())
        # gate 6.3: counter reset
        ret = a['returning'][vs]; rep[arm]['reset_ok'] &= bool((a['hold_run'][vs][ret] == 0).all())
        vk = a['d2_verify_fire_k']
        to = k1 < 0; rep[arm]['n'] += N; rep[arm]['timeouts'] += int(to.sum()); fb = a['d2_best_fallback']; rep[arm]['fallback'] += int((to & fb).sum())
        rep[arm]['reached'] += int((to & a['d2_return_reached']).sum()); rep[arm]['has_claim_to'] += int((to & ~fb).sum())
        if 'd2_store_excluded' in a: rep[arm].setdefault('store_excluded_envs', 0); rep[arm]['store_excluded_envs'] += int((to & (a['d2_store_excluded'] > 0)).sum())
        rr = a['d2_return_reached']; rep[arm].setdefault('reached_fire', 0); rep[arm]['reached_fire'] += int((to & rr & (vk >= 0)).sum())
        fired = to & (vk >= 0); rep[arm]['fires'] += int(fired.sum())

        # delivered estimate: mean p_est_root over the 10 rows ending at adapter row vk-1 (decision k reads row k-1)
        P = ad['p_est_root'].astype(float); T = a['target_root']
        for i in e[to]:
            key = (s, int(i)); tvf = VF[:B, i]
            if vk[i] >= 0:
                r1 = vk[i] - 1; est = P[r1-9:r1+1, i].mean(0); ev = np.linalg.norm(est - T[i]) * 1000
                acc = ev <= 30.0; rep[arm]['acc'] += int(acc); rep[arm]['false'] += int(not acc); rep[arm]['e_ver'].append(ev); rep[arm]['vf_ver'].append(VF[r1, i])
                if not acc: rep[arm]['e_false'].append(ev)
                if fb[i]: rep[arm]['fb_acc'] += int(acc)
                else: rep[arm]['has_claim_acc'] += int(acc)
                per_scene.setdefault(key, {})[arm] = int(acc)
            else:
                per_scene.setdefault(key, {})[arm] = 0
            bk = a['d2_best_k'][i]; rep[arm]['regret'].append(tvf.max() - (VF[bk, i] if bk >= 0 else np.nan))
            # descriptive: residual joint error at the end of the return, and the CAMERA displacement vs the BEST frame's optical position
            qend = pe['q_left'][B + RET - 1, i].astype(float); rep[arm]['dq_end'].append(np.abs(qend - a['d2_q_best'][i]).max())
            if bk >= 0: rep[arm]['dcam_mm'].append(np.linalg.norm(ad['opt_pos_root'][B + RET - 1, i].astype(float) - ad['opt_pos_root'][bk, i].astype(float)) * 1000)
            rep[arm]['inter_min'].append(pe['inter_arm_min'][B:B+RET, i].min())
print("=== GATES ===")
for arm in rep: r = rep[arm]; print(f"{arm:8s} §6.2 search-phase rule check: non-reset-edge mismatches {r['rule_mis']} (reset-edge {r['rule_h0']}) -> {'PASS' if r['rule_mis']==0 else 'FAIL'};  §6.3 counter reset at verify start: {'PASS' if r['reset_ok'] else 'FAIL'}")
print("\n=== D2-1 ENDPOINTS (TIMEOUT envs) ===")
print(f"{'arm':8s} {'n':>4s} {'timeouts':>8s} {'fallback':>8s} {'reached':>7s} {'fires':>5s} {'VER&ACC':>7s} {'false':>5s} | {'e_ver p50':>9s} {'p95':>6s} {'max':>7s} | {'e_false med':>11s} | {'has-claim acc/n':>15s} {'fb acc/n':>9s} | {'vf@ver p50':>10s} {'regret p50':>10s} {'inter_min p05':>13s}")
for arm in rep:
    r = rep[arm]; ev = np.array(r['e_ver']); ef = np.array(r['e_false']); im = np.array(r['inter_min']); rg = np.array(r['regret'])
    print(f"{arm:8s} {r['n']:4d} {r['timeouts']:8d} {r['fallback']:8d} {r['reached']:7d} {r['fires']:5d} {r['acc']:7d} {r['false']:5d} | "
          f"{np.median(ev) if ev.size else float('nan'):9.1f} {np.percentile(ev,95) if ev.size else float('nan'):6.1f} {ev.max() if ev.size else float('nan'):7.0f} | {np.median(ef) if ef.size else float('nan'):11.0f} | "
          f"{r['has_claim_acc']:6d}/{r['has_claim_to']:<8d} {r['fb_acc']:3d}/{r['fallback']:<5d} | {np.median(r['vf_ver']) if r['vf_ver'] else float('nan'):10.3f} {np.nanmedian(rg) if rg.size else float('nan'):10.3f} {np.percentile(im,5) if im.size else float('nan'):13.3f}")
print("\n=== RETURN MECHANICS (descriptive): residual max|q - q_best| at return end, and camera displacement vs the BEST frame ===")
for arm in rep:
    dq = np.array(rep[arm]['dq_end']); dc = np.array(rep[arm]['dcam_mm'])
    if dq.size: print(f"{arm:8s} |dq| p50 {np.median(dq):.4f} p95 {np.percentile(dq,95):.4f} rad (frozen criterion 0.02: {(dq<=0.02).mean():.3f} pass) | camera displacement p50 {np.median(dc) if dc.size else float('nan'):.1f} p95 {np.percentile(dc,95) if dc.size else float('nan'):.1f} mm")
common = [k for k, v in per_scene.items() if 'best' in v and 'inplace' in v]
if common:
    Sb = np.array([per_scene[k]['best'] for k in common]); Si = np.array([per_scene[k]['inplace'] for k in common]); pr = paired(Sb, Si, common, common)
    dA = int(Sb.sum() - Si.sum()); veto_ok = rep['best']['false'] <= rep['inplace']['false'] + 3
    print(f"\n=== PRIMARY, paired on {len(common)} common-timeout scenes: verified_and_accurate BEST {int(Sb.sum())} vs INPLACE {int(Si.sum())}; Δ {pr['delta_hat']:+.4f} ({dA:+d} scenes) Tango95 [{pr['tango95'][0]:+.4f},{pr['tango95'][1]:+.4f}] discordant {pr.get('n_discordant','?')}")
    print(f"VETO (best false verifies {rep['best']['false']} <= inplace {rep['inplace']['false']} + 3): {'OK' if veto_ok else 'VETOED'}")
    sup = pr['tango95'][0] > 0 and dA >= 6 and veto_ok
    print(f"SUPPORT (Tango lb > 0 AND Δ >= +6 scenes AND veto): {'SUPPORTED' if sup else 'NOT SUPPORTED'}")
    hc = rep['best']; frac_fire_hc = (hc['fires'] - 0) / max(hc['timeouts'], 1)
    print(f"premise falsifier (§5): BEST arm verify fires on {hc['fires']}/{hc['timeouts']} timeouts = {100*frac_fire_hc:.1f} %; on has-claim timeouts {hc['has_claim_acc']}/{hc['has_claim_to']} accurate; CONDITIONAL on reaching BEST: fires {hc.get('reached_fire',0)}/{hc['reached']} = {100*hc.get('reached_fire',0)/max(hc['reached'],1):.1f} % (< 25 % would falsify the store rule); store frames excluded as out-of-envelope on {hc.get('store_excluded_envs','n/a')} timeout envs")
    json.dump(dict(rep={k: {kk: (vv if not isinstance(vv, list) else len(vv)) for kk, vv in v.items()} for k, v in rep.items()}, primary=dict(best=int(Sb.sum()), inplace=int(Si.sum()), delta=pr['delta_hat'], tango95=pr['tango95'], n_common=len(common), supported=bool(sup), veto_ok=veto_ok)), open(I/'d2_score.json', 'w'), indent=1, default=float)
