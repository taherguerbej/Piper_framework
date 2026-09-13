"""F2b — inter-arm SURFACE clearance from the actual OSCBF sphere model (operator, 2026-09-13). CPU only, oscbf conda env.

  source /mnt/data/miniconda3/etc/profile.d/conda.sh && conda activate oscbf && cd /mnt/data/isaac_so_arm101 && \
  python -u scripts/rsl_rl/phasea_f2b_sphere_clearance.py [cells ...]

F2 (STEP73 §3.2) could only read ORIGIN-to-origin distances and could not name the closest link pair. This script
re-runs the geometry from the stored joint states (per_env.npz q_left / q_right, both arms, every step) through the
SAME sphere model the coupled OSCBF executor would enforce (oscbf.core.manipulator.load_piper, dense collision
spheres; right arm zed_mirrored=True as in dual_policy_deploy.py:472-475), with the Isaac dual_piper.urdf base
offsets (left y=+0.15, right y=-0.15; the arm kinematics of piper.urdf and dual_piper.urdf are identical, joint
origins checked line by line).

Per drive row (amp > 0) and per env:
  surf  = min over every (left sphere, right sphere) of  |pL - pR| - rL - rR      the OSCBF surface clearance
  h     = surf - INTER_ARM_SAFETY_MARGIN (0.03 m)                                the barrier function h_inter
  pair  = the argmin (left link, right link)
and the same with the fictive camera-bar spheres excluded (`surf_nozed`): the Isaac right arm carries NO camera bar,
so a penetration that needs the right ZED spheres is a property of the deployed model, not of the simulated benchmark.

Pre-declared reading (operator's rule): the coupled inter-arm OSCBF enters the core RL executor ONLY if the benchmark
contains genuine geometric violations, i.e. surf < 0 (sphere-surface penetration) on a drive row. h < 0 without
surf < 0 means the barrier WOULD have been active (it would have modified the command) but no sphere touched; that is
reported and does not by itself trigger the escalation. Sphere penetration is the executor's own definition of a
violation; it is conservative for the meshes (spheres over-cover), so surf > 0 proves no mesh contact while surf < 0
does not prove one.

Validation (every cell): the link3-6 ORIGIN minimum recomputed from this FK must equal the stored `inter_arm_min`
(Isaac body_pos_w) to < 1 mm, or the frame mapping is wrong and nothing below is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/mnt/data/oscbf-piper-fork")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from oscbf.core.manipulator import load_piper  # noqa: E402
from oscbf.core.piper_collision_model import radii_list  # noqa: E402

OFF_L = np.array([0.0, +0.15, 0.0]); OFF_R = np.array([0.0, -0.15, 0.0])   # dual_piper.urdf:13, :393
MARGIN = 0.03                                                                # dual_config.INTER_ARM_SAFETY_MARGIN
N_ZED = 5                                                                    # trailing link6 spheres = the camera bar
OUT = ROOT / "p3_results" / "phaseA" / "F2b"

L = load_piper(True, zed_mirrored=False); R = load_piper(True, zed_mirrored=True)
counts = [len(r) for r in radii_list]                      # spheres per link 1..6
link_of = np.concatenate([[i + 1] * c for i, c in enumerate(counts)])
K = int(link_of.size)
is_zed = np.zeros(K, bool); is_zed[-N_ZED:] = True          # link6's last 5 spheres on each arm
zed_pair = is_zed[:, None] | is_zed[None, :]


@jax.jit
def _row(qL, qR):
    cL = L.link_collision_data(qL); cR = R.link_collision_data(qR)
    pL = cL[:, :3] + OFF_L; pR = cR[:, :3] + OFF_R
    d = jnp.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
    surf = d - cL[:, 3][:, None] - cR[:, 3][None, :]
    TL = L.joint_to_world_transforms(qL); TR = R.joint_to_world_transforms(qR)
    oL = TL[2:6, :3, 3] + OFF_L; oR = TR[2:6, :3, 3] + OFF_R                   # link3-6 frame origins
    origin_min = jnp.linalg.norm(oL[:, None, :] - oR[None, :, :], axis=-1).min()
    return surf, origin_min


_batch = jax.jit(jax.vmap(_row))


def analyse(cell: Path) -> dict:
    pe = np.load(cell / "per_env.npz"); z = np.load(cell / "ap2.npz")
    qL = np.asarray(pe["q_left"], np.float64); qR = np.asarray(pe["q_right"], np.float64)
    T, N, _ = qL.shape
    amp = np.asarray(z["amp"])[:T]; drive = amp > 0
    surf = np.empty((T, N)); surf_nz = np.empty((T, N)); pair = np.empty((T, N, 2), np.int8); omin = np.empty((T, N))
    flatL = qL.reshape(-1, 6); flatR = qR.reshape(-1, 6); M = flatL.shape[0]
    s_all = np.empty(M); s_nz = np.empty(M); p_all = np.empty((M, 2), np.int8); o_all = np.empty(M)
    for a in range(0, M, 4096):
        S, O = _batch(jnp.asarray(flatL[a:a + 4096]), jnp.asarray(flatR[a:a + 4096]))
        S = np.asarray(S); O = np.asarray(O)
        flat = S.reshape(S.shape[0], -1); idx = flat.argmin(1)
        s_all[a:a + 4096] = flat[np.arange(S.shape[0]), idx]
        p_all[a:a + 4096, 0] = link_of[idx // K]; p_all[a:a + 4096, 1] = link_of[idx % K]
        Snz = np.where(zed_pair[None], np.inf, S)
        s_nz[a:a + 4096] = Snz.reshape(S.shape[0], -1).min(1)
        o_all[a:a + 4096] = O
    surf[:] = s_all.reshape(T, N); surf_nz[:] = s_nz.reshape(T, N); pair[:] = p_all.reshape(T, N, 2); omin[:] = o_all.reshape(T, N)
    val = float(np.abs(omin - np.asarray(pe["inter_arm_min"])[:T]).max())
    d = surf[drive]; dn = surf_nz[drive]; h = d - MARGIN
    pairs, cnt = np.unique(pair[drive & (surf < MARGIN)].reshape(-1, 2), axis=0, return_counts=True)
    pen_pairs, pen_cnt = np.unique(pair[drive & (surf < 0)].reshape(-1, 2), axis=0, return_counts=True)
    env_pen = np.where((drive & (surf < 0)).any(0))[0]; env_act = np.where((drive & (surf < MARGIN)).any(0))[0]
    r = dict(cell=str(cell.relative_to(ROOT)), T=T, N=N, drive_rows=int(drive.sum()),
             validation_max_abs_origin_diff_m=val,
             surf_min=float(d.min()), surf_p1=float(np.percentile(d, 1)), surf_p10=float(np.percentile(d, 10)), surf_p50=float(np.percentile(d, 50)),
             frac_penetration=float(np.mean(d < 0)), n_penetration_rows=int((d < 0).sum()), n_envs_penetration=int(env_pen.size),
             frac_barrier_active=float(np.mean(h < 0)), n_envs_barrier_active=int(env_act.size),
             frac_below_0p20_origin_proxy_note="origin-to-origin numbers are F2's; this file is surfaces",
             surf_nozed_min=float(dn.min()), frac_penetration_nozed=float(np.mean(dn < 0)), frac_barrier_active_nozed=float(np.mean(dn < MARGIN)),
             closest_pairs_when_active={f"L{a}-R{b}": int(c) for (a, b), c in zip(pairs, cnt)},
             closest_pairs_when_penetrating={f"L{a}-R{b}": int(c) for (a, b), c in zip(pen_pairs, pen_cnt)},
             envs_penetrating=env_pen.tolist()[:40])
    np.savez_compressed(OUT / f"{cell.parent.name}__{cell.name}.npz", surf=surf.astype(np.float32), surf_nozed=surf_nz.astype(np.float32),
                        pair=pair, drive=drive)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [Path(c) for c in sys.argv[1:]] or sorted((ROOT / "p3_results/stage0b/k1_mixed").glob("*_seed*"))
    cells = [c if c.is_absolute() else ROOT / c for c in cells]
    print(f"sphere model: {K} spheres per arm, per link {counts}; margin {MARGIN} m; right arm zed_mirrored=True; offsets L {OFF_L.tolist()} R {OFF_R.tolist()}")
    rows = [analyse(c) for c in cells]
    for r in rows:
        print(json.dumps(r))
    md = ["# F2b — inter-arm surface clearance from the OSCBF sphere model (drive rows)", "",
          f"sphere model: {K} spheres per arm ({counts} per link 1..6), margin {MARGIN} m, right arm `zed_mirrored=True`; "
          f"offsets left {OFF_L.tolist()} right {OFF_R.tolist()} (dual_piper.urdf). Validation = max |FK link3-6 origin min − stored inter_arm_min|.", "",
          "| cell | drive rows | validation (m) | surf min | p1 | p10 | p50 | penetration rows | frac | envs | barrier-active frac | envs | no-ZED: surf min | pen frac | active frac | closest pairs when active |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        top = sorted(r["closest_pairs_when_active"].items(), key=lambda kv: -kv[1])[:4]
        md.append(f"| {r['cell'].replace('p3_results/', '')} | {r['drive_rows']} | {r['validation_max_abs_origin_diff_m']:.2e} | {r['surf_min']:.4f} | {r['surf_p1']:.4f} | "
                  f"{r['surf_p10']:.4f} | {r['surf_p50']:.4f} | {r['n_penetration_rows']} | {r['frac_penetration']:.4f} | {r['n_envs_penetration']} | "
                  f"{r['frac_barrier_active']:.4f} | {r['n_envs_barrier_active']} | {r['surf_nozed_min']:.4f} | {r['frac_penetration_nozed']:.4f} | "
                  f"{r['frac_barrier_active_nozed']:.4f} | {', '.join(f'{k}:{v}' for k, v in top)} |")
    n_pen = sum(r["n_penetration_rows"] for r in rows); n_rows = sum(r["drive_rows"] for r in rows)
    n_pen_nz = sum(int(round(r["frac_penetration_nozed"] * r["drive_rows"])) for r in rows)
    verdict = ("ESCALATE: genuine sphere-surface penetration on drive rows" if n_pen else
               "DEFER: no sphere-surface penetration on any drive row of any cell")
    md += ["", f"## Verdict (pre-declared rule): {verdict}", "",
           f"- penetration rows (surf < 0): {n_pen} of {n_rows} drive rows; without the camera-bar spheres: {n_pen_nz}",
           f"- barrier-active rows (h = surf − 0.03 < 0): {sum(int(round(r['frac_barrier_active'] * r['drive_rows'])) for r in rows)} of {n_rows}",
           f"- max validation error over cells: {max(r['validation_max_abs_origin_diff_m'] for r in rows):.2e} m"]
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n"); (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(md[-5:])); print(f"wrote {OUT.relative_to(ROOT)}/REPORT.md")


if __name__ == "__main__":
    main()
