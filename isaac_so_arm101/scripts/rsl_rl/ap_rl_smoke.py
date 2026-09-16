"""Phase C smoke + live-loop equivalence of the RL environment against the scripted-driver harness.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap_rl_smoke.py --num-envs 128 --scene-seed 12345 --steps 301 \
      --policy circle --ref-cell p3_results/phaseA/a4_student/circle_seed12345 --outdir p3_results/phaseC/smoke_circle

Drives APRecoverVecEnv with the CIRCLE heading (phi = 0.3 * k * dt, the harness's D1) and compares, for every env, the FIRST
episode (before any async reset) with the harness's circle cell of the same scene seed: first-stop decision and bucket
(exact match expected up to renderer churn), and the per-field observation differences on the common rows. A4's circle
cell ran under --target-source student; pass a TRUE-frame circle cell with obs_v1.npz when one exists (none of the
stage0b cells logged obs_v1; the a2 memory repeats did but are a different driver) -- so the default comparator is the
STOP/vf trace of the true-frame stage0b circle cell (no obs), and the obs check runs against whichever obs_v1 cell is given.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--scene-seed", type=int, default=12345)
parser.add_argument("--steps", type=int, default=301)
parser.add_argument("--policy", choices=["circle", "random", "zero"], default="circle")
parser.add_argument("--ref-cell", default="p3_results/stage0b/k1_mixed/circle_seed12345")
parser.add_argument("--obs-ref-cell", default="")
parser.add_argument("--outdir", required=True)
parser.add_argument("--w-dense", type=float, default=1.0)
parser.add_argument("--w-time", type=float, default=0.0)
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S", help="Isaac task id = the plant (default = Phase C/D)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(); args.headless = True; args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from ap_rl_env import APRecoverVecEnv  # noqa: E402
import ap_rl_episode as E  # noqa: E402
from rl_ap_obs_spec_v1 import FIELDS, IDX, OBS_DIM  # noqa: E402

out = ROOT / args.outdir; out.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
env = APRecoverVecEnv(num_envs=args.num_envs, device=args.device, scene_seed=args.scene_seed, w_dense=args.w_dense, w_time=args.w_time,
                      task=args.task, log_episodes=out / "episodes.csv")
N = env.num_envs
print(f"[smoke] env built in {time.perf_counter() - t0:.0f} s; start vf med {float(env.start_vf.median()):.3f}; reset attempts {env.n_reset_attempts} "
      f"for {env.n_resets} resets; rejects {env.reject_hist}", flush=True)
obs = env.get_observations()
assert obs["policy"].shape == (N, OBS_DIM * 4) and obs["critic"].shape == (N, 6)
# first-episode records: the 17-D row at each decision, vf_true, until the first done
first_done = np.full(N, -1); first_bucket = np.array([""] * N, dtype=object)
X_first = np.full((args.steps + 1, N, OBS_DIM), np.nan); VF_first = np.full((args.steps + 1, N), np.nan)
X_first[0] = env.obs_row; VF_first[0] = env.vf_prev.cpu().numpy()
rng = np.random.default_rng(0)
t1 = time.perf_counter(); n_done = 0; rew_sum = torch.zeros(N, device=env.device)
for t in range(args.steps):
    k = env.k.cpu().numpy()
    if args.policy == "circle":
        ph = 0.3 * k * env.dt
        a = torch.tensor(np.stack([np.cos(ph), np.sin(ph)], -1), dtype=torch.float32, device=env.device)
    elif args.policy == "random":
        ph = rng.uniform(0, 2 * math.pi, N); a = torch.tensor(np.stack([np.cos(ph), np.sin(ph)], -1), dtype=torch.float32, device=env.device)
    else:
        a = torch.zeros(N, 2, device=env.device)
    obs, rew, dones, extras = env.step(a)
    rew_sum += rew
    d = dones.cpu().numpy().astype(bool); kk = env.k.cpu().numpy()
    alive = first_done < 0
    for e in np.where(alive & ~d)[0]:
        X_first[kk[e], e] = env.obs_row[e]; VF_first[kk[e], e] = env.vf_prev[e].item()
    for e in np.where(alive & d)[0]:
        first_done[e] = t + 1; n_done += 1
    if extras["log"]:
        print(f"  step {t + 1}: {json.dumps({k_: round(v, 3) for k_, v in extras['log'].items()})}", flush=True)
    if t % 50 == 0:
        print(f"  step {t + 1}/{args.steps}  done so far {n_done}  {time.perf_counter() - t1:.0f} s", flush=True)
wall = time.perf_counter() - t1
print(f"[smoke] {args.steps} steps in {wall:.0f} s = {args.steps / wall:.2f} steps/s at N {N}; VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; "
      f"episodes finished {n_done}; resets {env.n_resets} attempts {env.n_reset_attempts}", flush=True)
# ---- compare the first episodes with the reference cell
ep = np.genfromtxt(out / "episodes.csv", delimiter=",", dtype=None, encoding=None, names=["step", "env", "bucket", "k", "start_vf", "vf_end"]) if (out / "episodes.csv").stat().st_size else None
res = {"task": args.task, "scene_seed": args.scene_seed, "steps_per_s": args.steps / wall, "vram_gb": torch.cuda.max_memory_allocated() / 2**30, "n_done": int(n_done), "resets": env.n_resets,
       "reset_attempts": env.n_reset_attempts, "reject_hist": env.reject_hist}
ref = ROOT / args.ref_cell
if (ref / "ap2.npz").exists() and args.policy == "circle":
    sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
    from phasea_common import load_cell, load_contract_frozen, outcomes
    d = load_cell(ref); outs = outcomes(d, load_contract_frozen())
    zs = d["start_state"]["vf"]; zv = d["ap2"]["vf"]
    dv0 = np.abs(zs - VF_first[0]); same_start = dv0 < 1e-6
    lq = d["start_state"]["left_q"]; lq_mine = np.concatenate(env.starts["left_q"][:1], 0) if env.starts["left_q"] else None
    res["start_left_q_identical_envs"] = int((np.abs(lq - lq_mine).max(1) < 1e-6).sum()) if lq_mine is not None and lq_mine.shape == lq.shape else None
    # per env: my first episode's (k, bucket) vs the cell's
    mine = {}
    if ep is not None:
        for r in np.atleast_1d(ep):
            if int(r["env"]) not in mine:
                mine[int(r["env"])] = (int(r["k"]), str(r["bucket"]))
    agree = 0; n_cmp = 0; diffs = []
    for e in range(N):
        oc = outs[e]; k_ref = oc.first_stop_step if (oc.first_stop_step is not None and oc.first_stop_step <= E.BUDGET) else E.BUDGET
        if e in mine:
            n_cmp += 1; agree += int(mine[e] == (k_ref, oc.termination_reason))
            if mine[e] != (k_ref, oc.termination_reason):
                diffs.append((e, mine[e], (k_ref, oc.termination_reason)))
    # vf trace on common rows of the first episode
    vf_diff = []
    for e in range(N):
        kk = min(first_done[e] if first_done[e] > 0 else args.steps, zv.shape[0]) - 1
        if kk > 1:
            vf_diff.append(float(np.nanmax(np.abs(VF_first[1:kk + 1, e] - zv[:kk, e]))))
    res.update({"ref_cell": str(ref), "start_vf_identical_envs": int(same_start.sum()), "start_vf_max_abs_diff": float(dv0.max()),
                "first_episode_stop_and_bucket_agree": f"{agree}/{n_cmp}", "disagreements": diffs[:10],
                "vf_trace_max_abs_diff_median_over_envs": float(np.median(vf_diff)) if vf_diff else None,
                "vf_trace_max_abs_diff_p90": float(np.percentile(vf_diff, 90)) if vf_diff else None,
                "vf_trace_max_abs_diff_max": float(np.max(vf_diff)) if vf_diff else None})
oref = ROOT / args.obs_ref_cell if args.obs_ref_cell else None
if oref is not None and (oref / "obs_v1.npz").exists():
    o = np.load(oref / "obs_v1.npz"); Xr = o["X"]
    per_field = {}
    for f in FIELDS:
        sl = IDX[f.name]; dd = []
        for e in range(N):
            kk = first_done[e] if first_done[e] > 0 else args.steps
            a_ = X_first[:kk, e, sl]; b_ = Xr[:kk, e, sl]
            m = np.isfinite(a_).all(-1)
            if m.any():
                dd.append(float(np.abs(a_[m] - b_[m]).max()))
        per_field[f.name] = {"median_over_envs": float(np.median(dd)), "p90": float(np.percentile(dd, 90)), "max": float(np.max(dd))} if dd else None
    res["obs_ref_cell"] = str(oref); res["obs_first_episode_diff_per_field"] = per_field
np.savez_compressed(out / "first_episode.npz", X_first=X_first, VF_first=VF_first, first_done=first_done)
(out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str))
print("[starts]", env.save_starts(out / "train_starts.npz")); env.close(); app.close()
