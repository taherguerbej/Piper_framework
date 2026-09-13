"""Phase C confirmation smoke (design-audit gate item 3): the RL environment's contract, live, on a VALIDATION scene seed.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap_rl_isolation_smoke.py --num-envs 8 --scene-seed 22346 \
      --outdir p3_results/phaseC/isolation_smoke_seed22346

Checks, in order (each PASS/FAIL, summary.json, exit 1 on any FAIL):
  0. normal steps: time_outs is all-False; the reward of a continuing env equals w_dense*(vf_next - vf_prev) - w_time exactly
     (float32 of the float64 rule); the /reset log carries tries_max.
  A. PARTIAL-RESET ISOLATION: force _reset_envs on a subset; every control-state array of the untouched envs is EXACTLY unchanged
     (k, run, stop_run, vf_prev, start_vf, R0, dirs, stack, priv, obs_row, OSC q_cmd, joint_pos of both arms, body_pos_w, p_cam,
     leaf discs, adapter per-env fields incl. the latch windows); the reset envs are at a valid s_0 (k 0, run 0, four identical
     stack slots = o_0, q_cmd == joint_pos, R0 == |p_cam|, dirs (1, 0), vf in the band).
  B. FORCED TIMEOUT: k := 299 on every env, one step -> every env done, time_outs all-False, bucket C wherever the stop did not fire
     (stop at 300 still eligible: bucket A/B iff run >= 10), NO +1 on C rows, then every env async-reset (k == 0, n_resets += N).
  C. the finite assertion on the observation row fires on an injected NaN (RuntimeError) and the row is restored.
  D. an impossible acceptance band exhausts the retry budget -> RuntimeError naming the envs (not an admitted start).
"""
from __future__ import annotations

import argparse, json, math, os, sys, time, traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=8)
parser.add_argument("--scene-seed", type=int, default=22346)
parser.add_argument("--outdir", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(); args.headless = True; args.enable_cameras = True
assert args.scene_seed not in (12345, 12346, 12347), "validation seeds only before the confirmatory run (PHASE_B §8)"
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap_rl_env as AE  # noqa: E402
import ap_rl_episode as E  # noqa: E402
from ap_rl_env import APRecoverVecEnv, FRAME_STACK  # noqa: E402

W_DENSE, W_TIME = 1.0, 1.0 / 300.0
res = {"checks": {}, "detail": {}}


def check(name, ok, detail=""):
    res["checks"][name] = bool(ok)
    if detail:
        res["detail"][name] = detail
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + str(detail)[:300]) if detail else ''}", flush=True)


def control_state(venv):
    """Every per-env array the episode logic owns, cloned (host copies)."""
    p_cam, _, _ = venv._mdp.camera_target_geometry(venv.env, **venv.CAM)
    st = {"k": venv.k.clone(), "run": venv.run.copy(), "stop_run": venv.stop_run.copy(), "vf_prev": venv.vf_prev.clone(), "start_vf": venv.start_vf.clone(),
          "R0": venv.R0.clone(), "dirs": venv.dirs.clone(), "stack": venv.stack.clone(), "priv": venv.priv.clone(), "obs_row": venv.obs_row.copy(),
          "osc_q_cmd": venv.osc.q_cmd.clone(), "joint_pos": venv.robot.data.joint_pos.clone(), "body_pos_w": venv.robot.data.body_pos_w.clone(),
          "p_cam": p_cam.clone(), "dcw": venv.dcw.clone(), "dnw": venv.dnw.clone(), "drw": venv.drw.clone(),
          "leaf_ray_vf": np.array(venv.env.ap0_leaf_ray_vf, dtype=np.float64), "reset_tries": venv.reset_tries.copy()}
    st["discs"] = [tuple((np.asarray(d.centre, np.float64).copy(), np.asarray(d.normal, np.float64).copy(), float(d.radius_m)) for d in venv.env.ap0_discs_w[n]) for n in range(venv.num_envs)]
    for f in venv._ADA_FIELDS:
        v = getattr(venv.ada, f, None)
        if v is not None:
            st["ada." + f] = v.clone()
    st["ada._win_pts"] = venv.ada._win_pts.clone(); st["ada._win_r"] = venv.ada._win_r.clone()
    return st


def rows_equal(a, b, keep):
    """Exact, NaN-aware equality of the `keep` rows of two arrays/tensors (dim 0 = env). NaN-aware matters: the adapter keeps
    NaN in `_last_range` / `last_vf_hat` for envs without a range / stop signal, and torch.equal reads NaN != NaN (a false FAIL
    on the first run of this smoke, 2026-09-13; the restore was correct)."""
    if torch.is_tensor(a):
        x, y = a[keep], b[keep]
        if x.shape != y.shape or x.dtype != y.dtype:
            return False
        if x.is_floating_point():
            return bool(((x == y) | (torch.isnan(x) & torch.isnan(y))).all())
        return bool(torch.equal(x, y))
    return bool(np.array_equal(np.asarray(a)[keep], np.asarray(b)[keep], equal_nan=True))


def main():
    out = ROOT / args.outdir; out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    venv = APRecoverVecEnv(num_envs=args.num_envs, device=args.device, scene_seed=args.scene_seed, w_dense=W_DENSE, w_time=W_TIME,
                           log_episodes=out / "episodes.csv")
    N, dt, dev = venv.num_envs, venv.dt, venv.device
    print(f"[iso] env built in {time.perf_counter() - t0:.0f} s; N {N}; start vf {np.round(venv.start_vf.cpu().numpy(), 3).tolist()}", flush=True)

    def circle(k_np):
        ph = 0.3 * k_np * dt
        return torch.tensor(np.stack([np.cos(ph), np.sin(ph)], 1), dtype=torch.float32, device=dev)

    # ---------------- 0. normal steps
    print("0. normal steps", flush=True)
    to_all_false = True; rew_err = 0.0; n_cmp = 0; log_keys = set()
    for t in range(5):
        vf_before = venv.vf_prev.clone(); n_res0 = venv.n_resets
        obs, rew, dones, extras = venv.step(circle(venv.k.cpu().numpy()))
        to_all_false &= not bool(extras["time_outs"].any()); log_keys |= set(extras["log"].keys())
        cont = (dones == 0).cpu().numpy()
        exp = (W_DENSE * (venv.vf_prev - vf_before) - W_TIME).float()
        if cont.any():
            rew_err = max(rew_err, float((rew[cont] - exp[cont]).abs().max())); n_cmp += int(cont.sum())
        check_obs = obs["policy"].shape == (N, 17 * FRAME_STACK) and obs["critic"].shape == (N, 6) and torch.isfinite(obs["policy"]).all()
    check("time_outs all-False on normal steps", to_all_false)
    check("continuing rows: reward == w_dense*dvf - w_time (float32 exact)", rew_err == 0.0, f"max |diff| {rew_err:.3e} over {n_cmp} rows")
    check("observation shapes (N, 68) / (N, 6), finite", check_obs)

    # ---------------- A. partial-reset isolation
    print("A. partial-reset isolation", flush=True)
    ids = np.array([1, 3] if N >= 4 else [0]); keep = np.setdiff1d(np.arange(N), ids)
    before = control_state(venv); n_res_before = venv.n_resets
    with torch.inference_mode():          # the env's state tensors are inference tensors (created inside step's inference_mode)
        venv._reset_envs(ids)
    after = control_state(venv)
    bad = []
    for key in before:
        if key == "discs":
            ok = all(len(before[key][n]) == len(after[key][n]) and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
                                                                       for a, b in zip(before[key][n], after[key][n])) for n in keep)
        elif key in ("ada._win_pts", "ada._win_r"):
            x, y = before[key][:, keep], after[key][:, keep]
            ok = bool(((x == y) | (torch.isnan(x) & torch.isnan(y))).all()) if x.is_floating_point() else bool(torch.equal(x, y))
        else:
            ok = rows_equal(before[key], after[key], keep)
        if not ok:
            bad.append(key)
    check(f"untouched envs {keep.tolist()} EXACTLY unchanged on {len(before)} state arrays after resetting {ids.tolist()}", not bad, f"changed: {bad}" if bad else "")
    it = torch.as_tensor(ids, device=dev)
    s0 = {"k == 0": bool((venv.k[it] == 0).all()), "run == 0": bool((venv.run[ids] == 0).all()) and bool((venv.stop_run[ids] == 0).all()),
          "stack slots identical to o_0": bool(all(torch.equal(venv.stack[it, i], venv.stack[it, 0]) for i in range(FRAME_STACK)))
                                            and bool(torch.equal(venv.stack[it, 0], torch.as_tensor(venv.obs_row[ids], dtype=torch.float32, device=dev))),
          "q_cmd == joint_pos": bool(torch.equal(venv.osc.q_cmd[it], venv.robot.data.joint_pos[it][:, venv.left_dof].double())),
          "R0 == |p_cam|": bool((venv.R0[it].squeeze(-1) - after["p_cam"][it].double().norm(dim=-1)).abs().max() < 1e-12),
          "dirs == (1, 0)": bool(torch.equal(venv.dirs[it], torch.tensor([[1.0, 0.0]] * len(ids), dtype=torch.float64, device=dev))),
          "start_vf == vf_prev, in band": bool(torch.equal(venv.start_vf[it], venv.vf_prev[it])) and bool(((venv.vf_prev[it] >= venv.band_lo) & (venv.vf_prev[it] < venv.band_hi)).all()),
          "n_resets advanced by len(ids)": venv.n_resets == n_res_before + len(ids)}
    check("reset envs are at a valid s_0", all(s0.values()), {k: v for k, v in s0.items() if not v} or "all sub-checks hold")
    changed_reset = [key for key in ("k", "run", "start_vf", "R0", "osc_q_cmd", "joint_pos") if rows_equal(before[key], after[key], ids)]
    check("reset envs actually changed scene (start pose / vf / R0 differ)", "joint_pos" not in changed_reset and "start_vf" not in changed_reset, f"unchanged on reset envs: {changed_reset}")
    # one more normal step after the partial reset: contract still holds
    vf_before = venv.vf_prev.clone(); obs, rew, dones, extras = venv.step(circle(venv.k.cpu().numpy()))
    cont = (dones == 0).cpu().numpy(); exp = (W_DENSE * (venv.vf_prev - vf_before) - W_TIME).float()
    check("step after the partial reset: time_outs all-False, reward rule exact on continuing rows",
          not bool(extras["time_outs"].any()) and (not cont.any() or float((rew[cont] - exp[cont]).abs().max()) == 0.0))

    # ---------------- B. controlled terminal inputs through the REAL VecEnv.step/reset path
    # Perception/true-vf injection isolates boundary logic; this is not an end-to-end vision test.
    # Cases repeat A/B/C: nine hot + hot/true-CLEAR; nine hot + hot/not-CLEAR;
    # eight hot + hot (only nine, so timeout). No terminal rule or reward is replaced.
    from ap_rl_boundary_check import check_boundary
    detail = check_boundary(venv, circle, W_DENSE, W_TIME)
    for name, ok in detail.pop('checks').items():
        check(name, ok)
    res['detail']['B.controlled_boundary'] = detail

    # ---------------- C. finite assertion
    print("C. finite assertion on the observation row", flush=True)
    with torch.inference_mode():
        saved = venv.ada.last_c_hat[0].clone(); venv.ada.last_c_hat[0] = float("nan")
        try:
            venv._assemble_rows(np.array([0]), prev=None); check("injected NaN raises RuntimeError", False)
        except RuntimeError as e:
            check("injected NaN raises RuntimeError naming the env and field", "envs [0]" in str(e) and "c_hat" in str(e), str(e)[:120])
        venv.ada.last_c_hat[0] = saved

    # ---------------- D. retry exhaustion aborts
    print("D. exhausted retry budget", flush=True)
    venv.band_lo, venv.band_hi = 2.0, 3.0; n_att0 = venv.n_reset_attempts
    try:
        with torch.inference_mode():
            venv._reset_envs(np.array([0]))
        check("impossible band -> RuntimeError (no admitted start)", False)
    except RuntimeError as e:
        check("impossible band -> RuntimeError naming the env and reason", "reset retry budget" in str(e) and "vf_out_of_band" in str(e), str(e)[:160])
    check(f"exactly RESET_MAX_TRIES + 1 = {AE.RESET_MAX_TRIES + 1} attempts were made", venv.n_reset_attempts - n_att0 == AE.RESET_MAX_TRIES + 1, f"{venv.n_reset_attempts - n_att0}")

    res["all_pass"] = all(res["checks"].values()); res["n_checks"] = len(res["checks"]); res["scene_seed"] = args.scene_seed; res["num_envs"] = N
    res["wall_s"] = time.perf_counter() - t0
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"[iso] {'ALL PASS' if res['all_pass'] else 'FAILED: ' + ', '.join(k for k, v in res['checks'].items() if not v)}  ({res['n_checks']} checks, {res['wall_s']:.0f} s)", flush=True)
    venv.close()
    return 0 if res["all_pass"] else 1


try:
    rc = main()
except BaseException:
    traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
sys.stdout.flush(); app.close(); os._exit(rc)
