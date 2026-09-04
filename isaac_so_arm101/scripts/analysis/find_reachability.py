"""FIND / STEP33 -- acquisition replication at 3 seeds, then reachable-vs-unfound by PURE
KINEMATICS. No rollout, no Isaac, read-only on the policy.

Inputs: the per-env dumps `eval_v5s.py --dump-per-env` writes into one launch dir per
(variant x seed): `per_env_{static,moving}.npz` + `v5s_gate.json`.

WHAT IS COMPUTED
----------------
1. ACQUISITION, per env and per (env, target segment): first step the target entered the
   camera FRUSTUM (52.640 deg, the student's field, `v5s_student_noise.FRUSTUM_HALF_FOV_DEG`),
   never-acquired fraction, first-acquisition median / p90, in-view fraction (the gate's
   55 deg cone, after the settle). Two first-acquisition definitions are carried:
     * INJECTOR: first available step counted the way `StudentPerception` counts it (its
       own step index, search from its step 30 = after V7c's 30-step prior window). For V7c
       this is asserted equal to the dumped `inj_first_avail`; for `none` the same rule is
       applied to the geometry so the two variants are comparable.
     * GEOMETRIC: first dump step from reset (index 0) with theta <= 52.640.
2. FK CROSS-CHECK: this script's FK of the optical frame (URDF chain via
   `perception.fk.load_left_arm_joints`, then `ZED_OPTICAL_OFFSET_POS/QUAT` read by AST from
   `dual_piper_teacher_env_cfg.py` -- the SAME offsets `_optical_frame_world_pose` composes)
   against the sim's reported optical pose on rollout states. Residuals in position,
   orientation and theta; the float32 world-coordinate floor is reported beside them.
3. REACHABILITY: N uniform draws inside the 0.9 envelope (the sim's own soft limits, asserted
   equal to the URDF-derived `training_envelope('left')`), FK to the optical frame, min theta
   to each target over the draws, then a batched local refinement from the best draws.
   REACHABLE iff min theta < 52.640 deg; margin = 52.640 - min theta.
   Secondary columns: the same with every left link origin >= 0.02 m / >= 0.08 m above the
   floor (`ANCHOR_MIN_LINK_Z` is 0.08), and with the left links 3-6 >= 0.12 m from the right
   arm's anchor links 3-6 (the collision penalty's threshold), the last one per env.
4. SATURATION on never-acquired-but-reachable envs vs acquired envs: per joint, fraction of
   post-settle steps with |a| >= 0.99 (post-clip) and with q within 0.01 rad of a soft wall.
5. BOX POSITION of unreachable targets in the `right_ee_pose` command box, plus a dense grid
   of the box classified the same way.
6. LOOK-POINT COVERAGE: k fixed camera poses (greedy set cover over envelope samples) and how
   many reachable-but-unfound targets sit inside their 52.640 deg frustum, k = 3, 5, 8.
   Coverage only; nothing is built.

Run (no Isaac needed)::

    env -u PYTHONPATH .venv/bin/python scripts/analysis/find_reachability.py \
        --runs p3_results/v5s_noise/find_{V7c,none}_seed{12345,12346,12347} \
        --out p3_results/v5s_noise/find_step33
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from isaac_so_arm101.bridge import training_envelope  # noqa: E402
from isaac_so_arm101.perception import geometry  # noqa: E402
from isaac_so_arm101.perception.fk import load_left_arm_joints  # noqa: E402

T0 = time.time()


# ------------------------------------------------------------------ constants, read not typed
def _ast_assign(path: Path, name: str):
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == name and node.value is not None:
            return ast.literal_eval(node.value)
    raise RuntimeError(f"{name} not found in {path}")


def _ast_ranges(path: Path) -> dict:
    """pos_x/pos_y/pos_z keyword tuples of the `Ranges(...)` call in CommandsCfg."""
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "Ranges":
            kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg.startswith("pos_")}
            if len(kw) == 3:
                return kw
    raise RuntimeError(f"Ranges(...) with pos_x/y/z not found in {path}")


SRC = ROOT / "src" / "isaac_so_arm101"
OFF_POS = np.array(_ast_assign(SRC / "training" / "dual_piper_teacher_env_cfg.py", "ZED_OPTICAL_OFFSET_POS"))
OFF_QUAT = np.array(_ast_assign(SRC / "training" / "dual_piper_teacher_env_cfg.py", "ZED_OPTICAL_OFFSET_QUAT"))
CONE_DEG = float(_ast_assign(SRC / "training" / "mdp" / "dual_piper_teacher_obs.py", "POINTING_CONE_HALF_FOV_DEG"))
FRUSTUM_DEG = float(_ast_assign(ROOT / "scripts" / "rsl_rl" / "v5s_student_noise.py", "FRUSTUM_HALF_FOV_DEG"))
ANCHOR_MIN_LINK_Z = float(_ast_assign(SRC / "training" / "mdp" / "dual_piper_left_exogenous_action.py", "ANCHOR_MIN_LINK_Z"))
_R = _ast_ranges(SRC / "training" / "dual_piper_v5r_env_cfg.py")   # the box v5-S inherits
BOX_LO = np.array([_R["pos_x"][0], _R["pos_y"][0], _R["pos_z"][0]])
BOX_HI = np.array([_R["pos_x"][1], _R["pos_y"][1], _R["pos_z"][1]])
CLEAR_M = 0.12          # inter_arm_collision_penalty threshold (dual_piper_v5s_env_cfg)
PIN_RAD = 0.01          # v5s_diagnostics' "pinned" bar
SAT_A = 0.99


def _urdf_path_from_cfg(cfg_py: Path) -> Path:
    """The URDF the articulation cfg spawns: `asset_path=f"{TEMPLATE_ASSETS_DATA_DIR}/..."`,
    read by AST (the f-string's constant part joined to the cfg file's own directory, which
    is what `TEMPLATE_ASSETS_DATA_DIR` is defined as). Raises if the shape changes."""
    for node in ast.walk(ast.parse(cfg_py.read_text(), filename=str(cfg_py))):
        if isinstance(node, ast.keyword) and node.arg == "asset_path" and isinstance(node.value, ast.JoinedStr):
            parts = node.value.values
            assert len(parts) == 2 and isinstance(parts[0], ast.FormattedValue) \
                and parts[0].value.id == "TEMPLATE_ASSETS_DATA_DIR" and isinstance(parts[1], ast.Constant)
            return cfg_py.parent / parts[1].value.lstrip("/")
    raise RuntimeError(f"asset_path f-string not found in {cfg_py}")


def base_placement(arm: str, urdf: Path | None = None) -> np.ndarray:
    """`<arm>_base_joint` origin xyz (base_link -> <arm>_base_link) from the URDF, STEP35."""
    import xml.etree.ElementTree as ET
    urdf = urdf or _urdf_path_from_cfg(SRC / "robots" / "dual_piper" / "dual_piper.py")
    for j in ET.parse(urdf).getroot().findall("joint"):
        if j.get("name") == f"{arm}_base_joint":
            o = j.find("origin")
            assert o is not None and o.get("rpy", "0 0 0").split() == ["0", "0", "0"], "base joint must be unrotated"
            return np.array([float(x) for x in o.get("xyz").split()])
    raise RuntimeError(f"{arm}_base_joint not in {urdf}")


LEFT_BASE = base_placement("left")       # (0, +0.15, 0) in dual_piper.urdf
RIGHT_BASE = base_placement("right")     # (0, -0.15, 0) -- the mirror, asserted:
assert np.allclose(RIGHT_BASE, LEFT_BASE * np.array([1, -1, 1])), (LEFT_BASE, RIGHT_BASE)
JOINTS = load_left_arm_joints()             # right chain is byte-identical (see exogenous action)
ENV = training_envelope("left")
LO, HI = np.asarray(ENV.soft_lo, float), np.asarray(ENV.soft_hi, float)


# ------------------------------------------------------------------ kinematics
def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    """(S,3,3) -> (S,4) wxyz, Shepperd, vectorised."""
    S = R.shape[0]
    q = np.zeros((S, 4))
    t = np.trace(R, axis1=1, axis2=2)
    m0 = t > 0
    s = np.sqrt(np.maximum(t[m0] + 1.0, 1e-30)) * 2
    q[m0, 0] = 0.25 * s
    q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
    q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
    q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s
    for i in np.where(~m0)[0]:
        r = R[i]
        k = int(np.argmax(np.diag(r)))
        if k == 0:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif k == 1:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    return q


def fk_chain(q: np.ndarray, base_xyz: np.ndarray):
    """q (S,6) -> (T6 (S,4,4) in the ROOT frame, link origins (S,7,3): base, link1..6)."""
    q = np.asarray(q, np.float64)
    S = q.shape[0]
    T = np.tile(np.eye(4), (S, 1, 1))
    T[:, :3, 3] = base_xyz
    origins = [T[:, :3, 3].copy()]
    for i, j in enumerate(JOINTS):
        fixed = np.eye(4)
        fixed[:3, :3] = geometry.rpy_to_matrix(j.rpy)
        fixed[:3, 3] = j.xyz
        T = T @ fixed
        axis = np.asarray(j.axis, float)
        axis = axis / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        th = q[:, i][:, None, None]
        rot = np.tile(np.eye(4), (S, 1, 1))
        rot[:, :3, :3] = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
        T = T @ rot
        origins.append(T[:, :3, 3].copy())
    return T, np.stack(origins, 1)


R_OFF = quat_to_R(OFF_QUAT)


def optical_from_link6(T6):
    """EXACTLY `combine_frame_transforms(link_pos, link_quat, OFF_POS, OFF_QUAT)`."""
    pos = T6[:, :3, 3] + np.einsum("sij,j->si", T6[:, :3, :3], OFF_POS)
    R = T6[:, :3, :3] @ R_OFF
    return pos, R


def fk_arm(q, arm: str):
    """(T6, link origins (S,7,3)) of `<arm>` in the ROOT frame. The two chains are
    byte-identical in the URDF (exogenous-action docstring); only the base placement differs."""
    return fk_chain(q, {"left": LEFT_BASE, "right": RIGHT_BASE}[arm])


def fk_optical(q, base_xyz=LEFT_BASE):
    T6, org = fk_chain(q, base_xyz)
    pos, R = optical_from_link6(T6)
    org = np.concatenate([org, pos[:, None, :]], 1)   # + optical origin as an 8th point
    return pos, R, org


def theta_deg(pos, R, tgt):
    """theta between optical +Z and the ray to tgt; pos/R (S,..), tgt broadcastable (S,3)."""
    d = tgt - pos
    n = np.linalg.norm(d, axis=-1)
    c = np.einsum("...i,...i->...", R[..., :, 2], d) / np.maximum(n, 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def theta_from_z(pos, z, tgt):
    d = tgt - pos
    n = np.linalg.norm(d, axis=-1)
    c = np.einsum("...i,...i->...", z, d) / np.maximum(n, 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def theta_min_over_samples(pos, z, targets, masks: dict, chunk=24):
    """For each target: (min theta, argmin sample) under each boolean sample mask.
    Chunked over targets; the (M,S) matrix is never materialised (4608 x 200k = 3.7 GB)."""
    M = targets.shape[0]
    out = {k: (np.full(M, np.inf), np.zeros(M, int)) for k in masks}
    for a in range(0, M, chunk):
        t = targets[a:a + chunk]
        d = t[:, None, :] - pos[None, :, :]
        n = np.linalg.norm(d, axis=-1)
        c = np.einsum("msi,si->ms", d, z) / np.maximum(n, 1e-9)
        th = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))            # (m,S) float64
        for k, m in masks.items():
            thm = np.where(m[None, :], th, np.inf)
            b = thm.argmin(1)
            out[k][0][a:a + chunk] = thm[np.arange(len(t)), b]
            out[k][1][a:a + chunk] = b
    return out


def theta_matrix(pos, z, targets, chunk=64):
    """(S,) samples x (M,) targets -> (M,S) theta in degrees, chunked over targets."""
    out = np.empty((targets.shape[0], pos.shape[0]), np.float32)
    for a in range(0, targets.shape[0], chunk):
        t = targets[a:a + chunk]                            # (m,3)
        d = t[:, None, :] - pos[None, :, :]                 # (m,S,3)
        n = np.linalg.norm(d, axis=-1)
        c = np.einsum("msi,si->ms", d, z) / np.maximum(n, 1e-9)
        out[a:a + chunk] = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    return out


def refine(targets, q0, valid_fn, rng, iters=120, K=8, s0=0.25, s1=0.002):
    """Batched stochastic local search inside the box from q0 (M,6). valid_fn(org)->(n,) bool."""
    M = targets.shape[0]
    qb = q0.copy()
    pos, R, org = fk_optical(qb)
    tb = theta_deg(pos, R, targets)
    tb[~valid_fn(org)] = np.inf
    half = (HI - LO) / 2
    for it in range(iters):
        s = s0 * (s1 / s0) ** (it / max(iters - 1, 1))
        cand = qb[:, None, :] + s * rng.standard_normal((M, K, 6)) * half
        cand = np.clip(cand, LO, HI).reshape(M * K, 6)
        pos, R, org = fk_optical(cand)
        th = theta_deg(pos, R, np.repeat(targets, K, 0))
        th[~valid_fn(org)] = np.inf
        th = th.reshape(M, K)
        k = th.argmin(1)
        best = th[np.arange(M), k]
        imp = best < tb
        qb[imp] = cand.reshape(M, K, 6)[imp, k[imp]]
        tb[imp] = best[imp]
    return qb, tb


# ------------------------------------------------------------------ loading
def load_run(d: Path):
    g = json.load(open(d / "v5s_gate.json"))
    out = {"dir": str(d), "gate": g}
    for c in ("static", "moving"):
        z = np.load(d / f"per_env_{c}.npz")
        out[c] = {k: z[k] for k in z.files}
    return out


def segments(cmd_b):
    """(T,N,3) -> list of (start, end) dump-step windows, asserted identical across envs."""
    ch = np.abs(np.diff(cmd_b, axis=0)).sum(-1) > 0
    per_env = [tuple(np.where(ch[:, n])[0] + 1) for n in range(ch.shape[1])]
    assert len(set(per_env)) == 1, "target resample steps differ across envs"
    b = [0] + list(per_env[0]) + [cmd_b.shape[0]]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


def first_true(mask, start=0):
    """(T,N) bool -> first index >= start where True, -1 if never."""
    m = mask[start:]
    any_ = m.any(0)
    return np.where(any_, m.argmax(0) + start, -1)


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def span(vals):
    v = [float(x) for x in vals]
    return {"min": min(v), "max": max(v), "mean": float(np.mean(v)), "per_seed": v}


# ------------------------------------------------------------------ main
def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("--runs", nargs="+", required=True)
    P.add_argument("--out", required=True)
    P.add_argument("--n-samples", type=int, default=200_000)
    P.add_argument("--n-lookpoint-cands", type=int, default=20_000)
    P.add_argument("--grid", type=int, default=16)
    P.add_argument("--seed", type=int, default=0)
    P.add_argument("--n-xcheck", type=int, default=200)
    args = P.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    log = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    say(f"[cfg] optical offset pos={OFF_POS.tolist()} quat(wxyz)={OFF_QUAT.tolist()}  "
        f"cone={CONE_DEG} frustum={FRUSTUM_DEG}  box lo={BOX_LO.tolist()} hi={BOX_HI.tolist()}")
    say(f"[cfg] 0.9 envelope (URDF x {ENV.factor if hasattr(ENV, 'factor') else 0.9}): lo={LO.round(5).tolist()} hi={HI.round(5).tolist()}")

    runs = [load_run(Path(r)) for r in args.runs]
    settle = int(runs[0]["static"]["settle_steps"])
    segs = segments(runs[0]["static"]["cmd_b"])
    say(f"[data] {len(runs)} runs, settle={settle}, segments (dump steps)={segs}")
    for r in runs:
        for c in ("static", "moving"):
            z = r[c]
            assert np.allclose(z["soft_lo"], LO, atol=1e-5) and np.allclose(z["soft_hi"], HI, atol=1e-5), \
                "sim soft limits != URDF-derived 0.9 envelope"
            assert segments(z["cmd_b"]) == segs
            assert np.all(z["root_quat_w"] == np.array([1, 0, 0, 0], np.float32))

    # ============================================================ 1. ACQUISITION
    say("\n[1] ACQUISITION")
    acq_rows, acq_summary = [], {}
    seg_records = []     # one per (run, condition, env, segment) -> for reachability joins
    for r in runs:
        for c in ("static", "moving"):
            z = r[c]
            variant, seed = str(z["variant"]), int(z["seed"])
            th = z["theta_deg"]                                   # (T,N)
            T, N = th.shape
            in_fr = th <= FRUSTUM_DEG
            in_cone = th < CONE_DEG
            # INJECTOR definition: StudentPerception's step index is dump index + 1 (it is
            # called once at reset); availability opens at its step 30 = dump index 29.
            first_inj = first_true(in_fr, start=29)
            first_inj_idx = np.where(first_inj >= 0, first_inj + 1, -1)
            if "inj_first_avail" in z:
                assert np.array_equal(first_inj_idx, z["inj_first_avail"]), "dump geometry != injector"
            first_geo = first_true(in_fr, start=0)
            iv_env = in_cone[settle:].mean(0)
            ifr_env = in_fr[settle:].mean(0)
            never = first_inj_idx < 0
            got = first_inj_idx[~never]
            key = f"{variant}/{c}/{seed}"
            acq_summary[key] = {
                "variant": variant, "condition": c, "seed": seed, "n_envs": int(N),
                "never_acquired_frac_injector_def": float(never.mean()),
                "never_in_frustum_from_reset": float((first_geo < 0).mean()),
                "first_acq_step_median": float(np.median(got)), "first_acq_step_p90": q(got, 90),
                "first_acq_step_p50_s": float(np.median(got)) / 30.0, "first_acq_step_p90_s": q(got, 90) / 30.0,
                "in_view_frac_gate": float(in_cone[settle:].mean()),
                "in_view_frac_gate_json": r["gate"][c]["in_view_frac"],
                "frac_env_in_view_lt_0p1": float((iv_env < 0.1).mean()),
                "frac_env_in_view_gt_0p9": float((iv_env > 0.9).mean()),
                "in_view_per_env_q05_25_50_75_95": [q(iv_env, p) for p in (5, 25, 50, 75, 95)],
                "held_after_acq_frac": float(np.mean([(~in_fr[f:, n]).mean() for n, f in enumerate(first_geo) if f >= 0])),
            }
            assert abs(acq_summary[key]["in_view_frac_gate"] - r["gate"][c]["in_view_frac"]) < 1e-5
            for n in range(N):
                row = {"variant": variant, "seed": seed, "condition": c, "env": n,
                       "first_acq_step_injector_idx": int(first_inj_idx[n]),
                       "first_acq_step_from_reset": int(first_geo[n]),
                       "never_acquired": bool(never[n]),
                       "in_view_frac_cone_post_settle": float(iv_env[n]),
                       "in_frustum_frac_post_settle": float(ifr_env[n])}
                for j in range(6):
                    row[f"q_start_{j+1}"] = float(z["q_start"][n, j])
                for j in range(6):
                    row[f"right_anchor_q_{j+1}"] = float(z["right_anchor_q"][n, j])
                for s, (a, b) in enumerate(segs):
                    tgt = z["cmd_b"][a, n]
                    assert np.all(z["cmd_b"][a:b, n] == tgt)
                    fs = first_true(in_fr[a:b, n][:, None], 0)[0]
                    seg_never = fs < 0
                    row.update({f"seg{s}_target_x": float(tgt[0]), f"seg{s}_target_y": float(tgt[1]),
                                f"seg{s}_target_z": float(tgt[2]),
                                f"seg{s}_first_frustum_step": int(-1 if seg_never else a + fs),
                                f"seg{s}_in_view_frac": float(in_cone[max(a, settle):b, n].mean()),
                                f"seg{s}_theta_min_reached_deg": float(th[a:b, n].min())})
                    seg_records.append({"variant": variant, "seed": seed, "condition": c, "env": n, "seg": s,
                                        "target": tgt.astype(float), "seg_never": bool(seg_never),
                                        "env_never": bool(never[n]),
                                        "theta_min_reached": float(th[a:b, n].min()),
                                        "theta_at_seg_start": float(th[a, n]),
                                        "in_view_frac": float(in_cone[max(a, settle):b, n].mean())})
                acq_rows.append(row)
            s_ = acq_summary[key]
            say(f"  {key:22s} never(inj def) {s_['never_acquired_frac_injector_def']:.4f}  "
                f"never(from reset) {s_['never_in_frustum_from_reset']:.4f}  first med/p90 "
                f"{s_['first_acq_step_median']:.0f}/{s_['first_acq_step_p90']:.0f}  in_view {s_['in_view_frac_gate']:.4f}  "
                f"envs<0.1 {s_['frac_env_in_view_lt_0p1']:.4f}")

    spans = {}
    for variant in sorted({v["variant"] for v in acq_summary.values()}):
        for c in ("static", "moving"):
            rows = [v for v in acq_summary.values() if v["variant"] == variant and v["condition"] == c]
            rows.sort(key=lambda v: v["seed"])
            spans[f"{variant}/{c}"] = {
                "seeds": [v["seed"] for v in rows],
                "never_acquired_frac": span([v["never_acquired_frac_injector_def"] for v in rows]),
                "never_in_frustum_from_reset": span([v["never_in_frustum_from_reset"] for v in rows]),
                "first_acq_median_steps": span([v["first_acq_step_median"] for v in rows]),
                "first_acq_p90_steps": span([v["first_acq_step_p90"] for v in rows]),
                "in_view_frac": span([v["in_view_frac_gate"] for v in rows]),
                "frac_env_in_view_lt_0p1": span([v["frac_env_in_view_lt_0p1"] for v in rows]),
                "held_after_acq_frac": span([v["held_after_acq_frac"] for v in rows]),
            }
    # per-env CSV
    keys = list(acq_rows[0].keys())
    with open(out / "acquisition_per_env.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for row in acq_rows:
            f.write(",".join(str(row[k]) for k in keys) + "\n")
    say(f"  wrote acquisition_per_env.csv ({len(acq_rows)} rows)  t={time.time()-T0:.0f}s")

    # ============================================================ 2. FK CROSS-CHECK
    say("\n[2] FK CROSS-CHECK against the sim's reported optical pose")
    xs = []
    for r in runs:
        for c in ("static", "moving"):
            z = r[c]
            S_, N = z["q_left_sub"].shape[:2]
            qs = z["q_left_sub"].reshape(-1, 6).astype(np.float64)
            ro = np.repeat(z["root_pos_w"][None], S_, 0).reshape(-1, 3).astype(np.float64)
            op = z["opt_pos_w_sub"].reshape(-1, 3).astype(np.float64)
            oq = z["opt_quat_w_sub"].reshape(-1, 4).astype(np.float64)
            lp = z["link6_pos_w_sub"].reshape(-1, 3).astype(np.float64)
            lq = z["link6_quat_w_sub"].reshape(-1, 4).astype(np.float64)
            steps = np.repeat(z["sub_step"], N)
            envs = np.tile(np.arange(N), S_)
            tgt = z["cmd_b"][z["sub_step"]].reshape(-1, 3).astype(np.float64)
            thd = z["theta_deg"][z["sub_step"]].reshape(-1).astype(np.float64)
            xs.append((qs, ro, op, oq, lp, lq, tgt, thd, steps, envs))
    qs, ro, op, oq, lp, lq, tgt, thd, steps, envs = (np.concatenate(x) for x in zip(*xs))
    T6, _ = fk_chain(qs, LEFT_BASE)
    pos, R = optical_from_link6(T6)
    d_l6 = np.linalg.norm(T6[:, :3, 3] - (lp - ro), axis=1)
    d_op = np.linalg.norm(pos - (op - ro), axis=1)
    q_fk = R_to_quat(R)
    q_l6 = R_to_quat(T6[:, :3, :3])

    def quat_angle_deg(qa, qb):
        """Angle of qa^-1 * qb via atan2(|vec|, |w|) -- stable for small angles, unlike
        2*acos(|dot|), which turns a 1e-6 norm rounding of a float32 quaternion into 0.2 deg."""
        qa = qa / np.linalg.norm(qa, axis=1, keepdims=True)
        qb = qb / np.linalg.norm(qb, axis=1, keepdims=True)
        w1, x1, y1, z1 = qa[:, 0], -qa[:, 1], -qa[:, 2], -qa[:, 3]      # conjugate
        w2, x2, y2, z2 = qb.T
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        return np.degrees(2 * np.arctan2(np.sqrt(x * x + y * y + z * z), np.abs(w)))

    ang_op = quat_angle_deg(q_fk, oq)
    ang_l6 = quat_angle_deg(q_l6, lq)
    # the sim's theta is float32 acos(cos): ill-conditioned as theta -> 0 (d acos/dc = -1/sin),
    # so the theta residual is also reported on theta > 5 deg where the conditioning is benign
    th_fk = theta_deg(pos, R, tgt)
    d_th = np.abs(th_fk - thd)
    d_th_gt5 = d_th[thd > 5.0]
    near_pre = np.linalg.norm(ro, axis=1) < 3.0
    d_th_near = d_th[near_pre & (thd > 5.0)]
    # float32 floor: the sim reports WORLD coordinates; the spacing at |origin| is the floor.
    ulp = np.spacing(np.abs(op).max(1).astype(np.float32)).astype(np.float64)
    pick = rng.choice(len(qs), size=args.n_xcheck, replace=False)
    near = np.linalg.norm(ro, axis=1) < 3.0
    xc = {
        "n_states_total": int(len(qs)), "n_states_drawn": int(args.n_xcheck),
        "drawn": {"optical_pos_max_m": float(d_op[pick].max()), "optical_rot_max_deg": float(ang_op[pick].max()),
                  "link6_pos_max_m": float(d_l6[pick].max()), "link6_rot_max_deg": float(ang_l6[pick].max()),
                  "theta_max_deg": float(d_th[pick].max()),
                  "optical_pos_max_in_float32_ulps": float((d_op[pick] / ulp[pick]).max())},
        "all": {"optical_pos_max_m": float(d_op.max()), "optical_pos_p99_m": q(d_op, 99),
                "optical_rot_max_deg": float(ang_op.max()), "link6_pos_max_m": float(d_l6.max()),
                "link6_rot_max_deg": float(ang_l6.max()), "theta_max_deg": float(d_th.max()),
                "theta_p99_deg": q(d_th, 99),
                "theta_max_deg_where_theta_gt_5deg": float(d_th_gt5.max()),
                "theta_max_rad_where_theta_gt_5deg": float(np.radians(d_th_gt5.max())),
                "theta_max_rad_near_origin_and_theta_gt_5deg": float(np.radians(d_th_near.max())),
                "n_near_origin_and_theta_gt_5deg": int(len(d_th_near)),
                "optical_pos_max_in_float32_ulps": float((d_op / ulp).max())},
        "near_origin_envs_lt_3m": {"n": int(near.sum()), "optical_pos_max_m": float(d_op[near].max()),
                                   "float32_ulp_at_3m": float(np.spacing(np.float32(3.0)))},
        "float32_ulp_at_max_origin_m": float(ulp.max()),
        "pass_1e-6_position_all": bool(d_op.max() < 1e-6),
        "pass_1e-6_position_near_origin": bool(d_op[near].max() < 1e-6),
        "pass_1e-6_rad_rotation_all": bool(np.radians(ang_op.max()) < 1e-6),
        "pass_1e-6_deg_theta_all": bool(d_th.max() < 1e-6),
        "pass_1e-6_rad_theta_where_theta_gt_5deg": bool(np.radians(d_th_gt5.max()) < 1e-6),
    }
    say(f"  states: {len(qs)} (all sub-sampled rollout states), drawn {args.n_xcheck}")
    say(f"  DRAWN {args.n_xcheck}: optical pos max {xc['drawn']['optical_pos_max_m']:.3e} m "
        f"({xc['drawn']['optical_pos_max_in_float32_ulps']:.2f} float32 ulps of the world coordinate), "
        f"rot max {xc['drawn']['optical_rot_max_deg']:.3e} deg, theta max {xc['drawn']['theta_max_deg']:.3e} deg")
    say(f"  ALL {len(qs)}: optical pos max {xc['all']['optical_pos_max_m']:.3e} m (p99 {xc['all']['optical_pos_p99_m']:.3e}), "
        f"rot max {xc['all']['optical_rot_max_deg']:.3e} deg, theta max {xc['all']['theta_max_deg']:.3e} deg "
        f"(p99 {xc['all']['theta_p99_deg']:.3e})")
    say(f"  near-origin envs (|origin|<3 m, n={near.sum()}): optical pos max {xc['near_origin_envs_lt_3m']['optical_pos_max_m']:.3e} m; "
        f"float32 ulp at |origin| max = {xc['float32_ulp_at_max_origin_m']:.2e} m")
    say(f"  theta residual where theta > 5 deg (acos well-conditioned): max {xc['all']['theta_max_deg_where_theta_gt_5deg']:.3e} deg "
        f"= {xc['all']['theta_max_rad_where_theta_gt_5deg']:.3e} rad; near-origin envs only (n={len(d_th_near)}): "
        f"{xc['all']['theta_max_rad_near_origin_and_theta_gt_5deg']:.3e} rad")
    say(f"  float32 floor of the SIM's own state: joint_pos ulp at 2 rad = {np.spacing(np.float32(2.0)):.1e} rad per joint (x6 joints), "
        f"world-coordinate ulp at |origin| max = {ulp.max():.1e} m -> theta floor ~ {ulp.max()/0.25:.1e} rad at 0.25 m range")
    say(f"  1e-6 m position: all {xc['pass_1e-6_position_all']}, near-origin {xc['pass_1e-6_position_near_origin']}; "
        f"1e-6 rad rotation: {xc['pass_1e-6_rad_rotation_all']}; 1e-6 rad theta (theta>5deg): "
        f"{xc['pass_1e-6_rad_theta_where_theta_gt_5deg']}  t={time.time()-T0:.0f}s")

    # ============================================================ 3. REACHABILITY
    say("\n[3] REACHABILITY -- pure kinematics")
    Ns = args.n_samples
    Q = LO + rng.uniform(size=(Ns, 6)) * (HI - LO)
    posS, RS, orgS = fk_optical(Q)
    zS = np.ascontiguousarray(RS[:, :, 2])
    zmin = orgS[:, 1:, 2].min(1)                        # link1..6 + optical origins
    valid = {"envelope": np.ones(Ns, bool), "ground_0.02": zmin >= 0.02, f"ground_{ANCHOR_MIN_LINK_Z}": zmin >= ANCHOR_MIN_LINK_Z}
    say(f"  {Ns} uniform draws over the 6-D envelope (seed {args.seed}); link origins >= 0.02 m: "
        f"{valid['ground_0.02'].mean():.3f}, >= {ANCHOR_MIN_LINK_Z}: {valid[f'ground_{ANCHOR_MIN_LINK_Z}'].mean():.3f}")

    # unique targets: one per (seed, env, seg) -- identical across variant and condition
    tkey, targets = {}, []
    for rec in seg_records:
        k = (rec["seed"], rec["env"], rec["seg"])
        if k not in tkey:
            tkey[k] = len(targets)
            targets.append(rec["target"])
        else:
            assert np.allclose(targets[tkey[k]], rec["target"], atol=1e-6)
    targets = np.array(targets)
    say(f"  {len(targets)} unique targets ((seed, env, segment) triples)")
    mins = theta_min_over_samples(posS, zS, targets, valid)
    say(f"  sampled minima done  t={time.time()-T0:.0f}s")
    res = {}
    zthr = {"envelope": -np.inf, "ground_0.02": 0.02, f"ground_{ANCHOR_MIN_LINK_Z}": ANCHOR_MIN_LINK_Z}
    for name, m in valid.items():
        th0, best = mins[name]
        thr = zthr[name]
        vf = (lambda org, thr=thr: org[:, 1:, 2].min(1) >= thr)
        qb, tb = refine(targets, Q[best], vf, rng)
        assert np.all(tb <= th0 + 1e-3), float((tb - th0).max())   # TH is float32
        res[name] = {"theta_min_sampled": th0, "theta_min": tb, "q_best": qb}
        say(f"  [{name:12s}] min theta: sampled med {np.median(th0):.3f} -> refined med {np.median(tb):.3f} deg; "
            f"reachable (<{FRUSTUM_DEG}) {np.mean(tb < FRUSTUM_DEG):.4f}  t={time.time()-T0:.0f}s")
    prim = res["envelope"]["theta_min"]
    margin = FRUSTUM_DEG - prim
    reach = prim < FRUSTUM_DEG

    # dense grid of the box, same classification
    g = args.grid
    gx = np.stack(np.meshgrid(*[np.linspace(BOX_LO[i], BOX_HI[i], g) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    _, bg = theta_min_over_samples(posS, zS, gx, {"envelope": valid["envelope"]})["envelope"]
    _, tg = refine(gx, Q[bg], lambda org: np.ones(org.shape[0], bool), rng, iters=80)
    grid_reach = tg < FRUSTUM_DEG
    say(f"  box grid {g}^3: unreachable fraction {1 - grid_reach.mean():.4f}  t={time.time()-T0:.0f}s")

    # inter-arm clearance at the right anchor (static condition), per (seed, env): min theta
    # over samples whose left links 3-6 are >= CLEAR_M from the right anchor's links 3-6.
    say(f"  right-arm clearance column (links 3-6 origins >= {CLEAR_M} m, right arm at its anchor) ...")
    anchors = {}
    for r in runs:
        z = r["static"]
        for n in range(z["q_start"].shape[0]):
            anchors.setdefault((int(z["seed"]), n), z["right_anchor_q"][n].astype(float))
    ak = sorted(anchors)
    _, orgR = fk_chain(np.array([anchors[k] for k in ak]), RIGHT_BASE)
    L36 = orgS[:, 3:7, :]                               # left links 3..6 origins (S,4,3)
    Rsub = rng.choice(Ns, size=min(Ns, 60_000), replace=False)
    L36s, posSs, zSs = L36[Rsub], posS[Rsub], zS[Rsub]
    clear_theta = {}
    for i, k in enumerate(ak):
        r36 = orgR[i, 3:7, :]                           # (4,3)
        dmin = np.linalg.norm(L36s[:, :, None, :] - r36[None, None, :, :], axis=-1).reshape(len(Rsub), -1).min(1)
        ok = dmin >= CLEAR_M
        for s in range(len(segs)):
            j = tkey[(k[0], k[1], s)]
            clear_theta[j] = float(theta_from_z(posSs[ok], zSs[ok], targets[j]).min()) if ok.any() else float("inf")
    clear_arr = np.array([clear_theta[j] for j in range(len(targets))])
    say(f"  clearance-constrained min theta: reachable {np.mean(clear_arr < FRUSTUM_DEG):.4f} (sampled only, {len(Rsub)} draws, no refinement)  t={time.time()-T0:.0f}s")

    # join back to the rollout records
    per_target = []
    for rec in seg_records:
        j = tkey[(rec["seed"], rec["env"], rec["seg"])]
        per_target.append({**{k: v for k, v in rec.items() if k != "target"},
                           "target_x": float(rec["target"][0]), "target_y": float(rec["target"][1]),
                           "target_z": float(rec["target"][2]),
                           "theta_min_kin_deg": float(prim[j]), "margin_deg": float(margin[j]),
                           "reachable": bool(reach[j]),
                           "theta_min_kin_ground0.02_deg": float(res["ground_0.02"]["theta_min"][j]),
                           f"theta_min_kin_ground{ANCHOR_MIN_LINK_Z}_deg": float(res[f"ground_{ANCHOR_MIN_LINK_Z}"]["theta_min"][j]),
                           "theta_min_kin_clear_right_deg": float(clear_arr[j]),
                           "gap_reached_minus_kin_deg": float(rec["theta_min_reached"] - prim[j])})
    keys = list(per_target[0].keys())
    with open(out / "reachability_per_target.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for row in per_target:
            f.write(",".join(str(row[k]) for k in keys) + "\n")

    def summarise(rows, label):
        m = np.array([r["margin_deg"] for r in rows])
        rr = np.array([r["reachable"] for r in rows])
        g2 = np.array([r["theta_min_kin_ground0.02_deg"] for r in rows]) < FRUSTUM_DEG
        g8 = np.array([r[f"theta_min_kin_ground{ANCHOR_MIN_LINK_Z}_deg"] for r in rows]) < FRUSTUM_DEG
        cl = np.array([r["theta_min_kin_clear_right_deg"] for r in rows]) < FRUSTUM_DEG
        gap = np.array([r["gap_reached_minus_kin_deg"] for r in rows])
        d = {"n": int(len(rows)), "reachable_n": int(rr.sum()), "reachable_frac": float(rr.mean()) if len(rows) else float("nan"),
             "margin_deg_min": float(m.min()) if len(rows) else float("nan"),
             "margin_deg_q05_25_50_75_95": [q(m, p) for p in (5, 25, 50, 75, 95)],
             "margin_lt_5deg_frac": float((m < 5).mean()) if len(rows) else float("nan"),
             "reachable_frac_ground0.02": float(g2.mean()) if len(rows) else float("nan"),
             f"reachable_frac_ground{ANCHOR_MIN_LINK_Z}": float(g8.mean()) if len(rows) else float("nan"),
             "reachable_frac_clear_of_right_anchor": float(cl.mean()) if len(rows) else float("nan"),
             "theta_reached_minus_kin_min_deg_q05_50_95": [q(gap, p) for p in (5, 50, 95)]}
        say(f"  {label:48s} n={d['n']:5d} reachable {d['reachable_n']:5d} ({100*d['reachable_frac']:.1f}%)  "
            f"margin min {d['margin_deg_min']:.2f} q05/50/95 {d['margin_deg_q05_25_50_75_95'][0]:.2f}/"
            f"{d['margin_deg_q05_25_50_75_95'][2]:.2f}/{d['margin_deg_q05_25_50_75_95'][4]:.2f}  "
            f"ground0.02 {100*d['reachable_frac_ground0.02']:.1f}%  ground{ANCHOR_MIN_LINK_Z} {100*d[f'reachable_frac_ground{ANCHOR_MIN_LINK_Z}']:.1f}%  "
            f"clear-of-right {100*d['reachable_frac_clear_of_right_anchor']:.1f}%")
        return d

    say("\n  --- reachable/unreachable split, per (env, segment) target ---")
    reach_summary = {}
    for variant in sorted({r["variant"] for r in per_target}):
        for c in ("static", "moving"):
            rows = [r for r in per_target if r["variant"] == variant and r["condition"] == c]
            reach_summary[f"{variant}/{c}"] = {
                "all_segments": summarise(rows, f"{variant}/{c} ALL segments"),
                "segment_never_in_frustum": summarise([r for r in rows if r["seg_never"]], f"{variant}/{c} segment NEVER in frustum"),
                "segment_acquired": summarise([r for r in rows if not r["seg_never"]], f"{variant}/{c} segment acquired (control)"),
                "env_never_acquired_segments": summarise([r for r in rows if r["env_never"]], f"{variant}/{c} segments of NEVER-acquired envs"),
                "env_acquired_segments": summarise([r for r in rows if not r["env_never"]], f"{variant}/{c} segments of acquired envs (control)"),
            }
            # env-level split for never-acquired envs
            envs_never = sorted({(r["seed"], r["env"]) for r in rows if r["env_never"]})
            cls = {"all_3_unreachable": 0, "some_reachable": 0, "all_3_reachable": 0}
            for k in envs_never:
                rr = [r["reachable"] for r in rows if (r["seed"], r["env"]) == k]
                cls["all_3_unreachable" if not any(rr) else ("all_3_reachable" if all(rr) else "some_reachable")] += 1
            reach_summary[f"{variant}/{c}"]["never_acquired_envs_by_reachability"] = {"n_envs": len(envs_never), **cls}
            say(f"  {variant}/{c} never-acquired ENVS n={len(envs_never)}: all-3-targets-unreachable {cls['all_3_unreachable']}, "
                f"some reachable {cls['some_reachable']}, all reachable {cls['all_3_reachable']}")
    # the classifier sanity check the task demands: acquired segments must all be reachable
    acq_rows_ = [r for r in per_target if not r["seg_never"]]
    n_bad = sum(not r["reachable"] for r in acq_rows_)
    say(f"  CLASSIFIER CHECK: acquired segments classified unreachable = {n_bad} / {len(acq_rows_)} "
        f"({'OK' if n_bad == 0 else 'CLASSIFIER WRONG'})")

    # ============================================================ 4. SATURATION
    say("\n[4] SATURATION -- never-acquired-but-reachable envs vs acquired envs (post-settle steps)")
    sat = {}
    for r in runs:
        for c in ("static", "moving"):
            z = r[c]
            variant, seed = str(z["variant"]), int(z["seed"])
            a = np.abs(z["a_left"][settle:])                          # (T',N,6)
            qq = z["q_left"][settle:]
            pin_lo = (qq - LO) < PIN_RAD
            pin_hi = (HI - qq) < PIN_RAD
            rows = [x for x in per_target if x["variant"] == variant and x["seed"] == seed and x["condition"] == c]
            env_never = np.zeros(qq.shape[1], bool); env_reach_any = np.zeros(qq.shape[1], bool)
            for x in rows:
                env_never[x["env"]] = x["env_never"]
                env_reach_any[x["env"]] |= x["reachable"]
            groups = {"never_acquired_reachable": env_never & env_reach_any,
                      "never_acquired_unreachable": env_never & ~env_reach_any,
                      "acquired": ~env_never}
            sat[f"{variant}/{c}/{seed}"] = {}
            for gname, gm in groups.items():
                if gm.sum() == 0:
                    sat[f"{variant}/{c}/{seed}"][gname] = {"n_envs": 0}
                    continue
                d = {"n_envs": int(gm.sum()),
                     "frac_steps_abs_a_ge_0.99_per_joint": a[:, gm].__ge__(SAT_A).mean((0, 1)).tolist(),
                     "frac_steps_pinned_lo_per_joint": pin_lo[:, gm].mean((0, 1)).tolist(),
                     "frac_steps_pinned_hi_per_joint": pin_hi[:, gm].mean((0, 1)).tolist(),
                     "frac_steps_any_joint_pinned": float((pin_lo[:, gm] | pin_hi[:, gm]).any(-1).mean()),
                     "mean_q_per_joint": qq[:, gm].mean((0, 1)).tolist()}
                sat[f"{variant}/{c}/{seed}"][gname] = d
    # pooled over seeds for the report
    sat_pool = {}
    for vc in sorted({k.rsplit("/", 1)[0] for k in sat}):
        sat_pool[vc] = {}
        for gname in ("never_acquired_reachable", "never_acquired_unreachable", "acquired"):
            ds = [sat[k][gname] for k in sat if k.startswith(vc + "/") and sat[k][gname]["n_envs"] > 0]
            if not ds:
                sat_pool[vc][gname] = {"n_envs": 0}; continue
            w = np.array([d["n_envs"] for d in ds], float)
            pooled = {"n_envs": int(w.sum())}
            for f_ in ("frac_steps_abs_a_ge_0.99_per_joint", "frac_steps_pinned_lo_per_joint", "frac_steps_pinned_hi_per_joint", "mean_q_per_joint"):
                pooled[f_] = (np.array([d[f_] for d in ds]) * w[:, None]).sum(0).__truediv__(w.sum()).tolist()
            pooled["frac_steps_any_joint_pinned"] = float((np.array([d["frac_steps_any_joint_pinned"] for d in ds]) * w).sum() / w.sum())
            sat_pool[vc][gname] = pooled
            say(f"  {vc:14s} {gname:28s} n={pooled['n_envs']:4d}  |a|>=0.99 per joint "
                + " ".join(f"{x:.3f}" for x in pooled["frac_steps_abs_a_ge_0.99_per_joint"])
                + "   pinned lo " + " ".join(f"{x:.3f}" for x in pooled["frac_steps_pinned_lo_per_joint"])
                + "   pinned hi " + " ".join(f"{x:.3f}" for x in pooled["frac_steps_pinned_hi_per_joint"]))

    # ============================================================ 5. BOX POSITION
    say("\n[5] BOX POSITION of unreachable targets (normalised box coords, 0 = low face, 1 = high face)")
    u_t = (targets - BOX_LO) / (BOX_HI - BOX_LO)
    u_g = (gx - BOX_LO) / (BOX_HI - BOX_LO)

    def axis_profile(u, ok, nb=4):
        prof = {}
        for i, ax in enumerate("xyz"):
            edges = np.linspace(0, 1, nb + 1)
            b = np.clip(np.digitize(u[:, i], edges) - 1, 0, nb - 1)
            prof[ax] = [float(1 - ok[b == k].mean()) if (b == k).any() else float("nan") for k in range(nb)]
        return prof

    box = {"targets": {"n_unreachable": int((~reach).sum()), "n": int(len(targets)),
                       "unreachable_mean_uvw": u_t[~reach].mean(0).tolist() if (~reach).any() else None,
                       "reachable_mean_uvw": u_t[reach].mean(0).tolist(),
                       "unreachable_frac_by_axis_quartile": axis_profile(u_t, reach)},
           "grid": {"g": g, "unreachable_frac": float(1 - grid_reach.mean()),
                    "unreachable_frac_by_axis_quartile": axis_profile(u_g, grid_reach),
                    "min_theta_deg_field_min_max": [float(tg.min()), float(tg.max())]}}
    # which face(s): fraction of unreachable within 10% of each face
    for name, (u, ok) in {"targets": (u_t, reach), "grid": (u_g, grid_reach)}.items():
        faces = {}
        bad = ~ok
        if bad.any():
            for i, ax in enumerate("xyz"):
                faces[f"{ax}_low_face"] = float((u[bad, i] < 0.1).mean())
                faces[f"{ax}_high_face"] = float((u[bad, i] > 0.9).mean())
        box[name]["unreachable_within_10pct_of_face"] = faces
        say(f"  {name}: unreachable {box[name]['n_unreachable'] if name=='targets' else round(box[name]['unreachable_frac'],4)}; "
            f"per-axis quartile unreachable fractions: " + "; ".join(f"{ax}: " + "/".join(f"{v:.2f}" for v in box[name]['unreachable_frac_by_axis_quartile'][ax]) for ax in 'xyz'))
        if faces:
            say("    within 10% of a face: " + ", ".join(f"{k} {v:.2f}" for k, v in faces.items()))
    # 2-D slices of the grid: unreachable fraction over x for (y, z) cells
    yz = np.zeros((g, g))
    for iy in range(g):
        for iz in range(g):
            m = (np.abs(u_g[:, 1] - iy / (g - 1)) < 1e-9) & (np.abs(u_g[:, 2] - iz / (g - 1)) < 1e-9)
            yz[iy, iz] = 1 - grid_reach[m].mean()
    box["grid"]["unreachable_frac_over_x_by_y_row_z_col"] = yz.round(3).tolist()

    # ============================================================ 6. LOOK-POINT COVERAGE
    say("\n[6] LOOK-POINT COVERAGE -- k fixed camera poses, greedy set cover, coverage = target inside the 52.640 frustum")
    cand = rng.choice(np.where(valid["ground_0.02"])[0], size=min(args.n_lookpoint_cands, int(valid["ground_0.02"].sum())), replace=False)
    C = (theta_matrix(posS[cand], zS[cand], targets) <= FRUSTUM_DEG).T      # (cand, M) bool, 92 MB
    unfound_j = sorted({tkey[(r["seed"], r["env"], r["seg"])] for r in per_target
                        if r["condition"] == "static" and r["seg_never"] and r["reachable"]})
    unfound_env_j = sorted({tkey[(r["seed"], r["env"], r["seg"])] for r in per_target
                            if r["condition"] == "static" and r["env_never"] and r["reachable"]})
    look = {}
    for set_name, idx in (("reachable_unfound_segments_static", unfound_j),
                          ("segments_of_never_acquired_envs_reachable_static", unfound_env_j),
                          ("all_reachable_targets", list(np.where(reach)[0]))):
        idx = np.array(idx, int)
        if len(idx) == 0:
            look[set_name] = {"n": 0}; continue
        Cs = C[:, idx]
        covered = np.zeros(len(idx), bool)
        chosen, cum = [], []
        for k in range(8):
            gain = (Cs & ~covered[None, :]).sum(1)
            b = int(gain.argmax())
            chosen.append(b); covered |= Cs[b]; cum.append(int(covered.sum()))
        look[set_name] = {"n": int(len(idx)),
                          "covered_at_k": {str(k): cum[k - 1] for k in (1, 2, 3, 5, 8)},
                          "covered_frac_at_k": {str(k): cum[k - 1] / len(idx) for k in (3, 5, 8)},
                          "poses_q": [Q[cand[b]].round(4).tolist() for b in chosen],
                          "poses_optical_z_axis_root": [zS[cand[b]].round(4).tolist() for b in chosen],
                          "poses_optical_pos_root": [posS[cand[b]].round(4).tolist() for b in chosen]}
        say(f"  {set_name:48s} n={len(idx):5d}  covered k=3 {cum[2]} ({100*cum[2]/len(idx):.1f}%)  "
            f"k=5 {cum[4]} ({100*cum[4]/len(idx):.1f}%)  k=8 {cum[7]} ({100*cum[7]/len(idx):.1f}%)")

    # ============================================================ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
        pairs = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
        never_static = np.zeros(len(targets), bool)
        for r in per_target:
            if r["condition"] == "static" and r["seg_never"]:
                never_static[tkey[(r["seed"], r["env"], r["seg"])]] = True
        for ax, (i, j, a_, b_) in zip(axs, pairs):
            sc = ax.scatter(targets[reach, i], targets[reach, j], c=margin[reach], s=8, cmap="viridis", vmin=0, vmax=FRUSTUM_DEG, label="reachable (colour = margin deg)")
            ax.scatter(targets[~reach, i], targets[~reach, j], c="red", s=14, marker="x", label="UNREACHABLE")
            m = never_static & reach
            ax.scatter(targets[m, i], targets[m, j], facecolors="none", edgecolors="k", s=40, label="never in frustum (static) but reachable")
            ax.set_xlabel(a_ + " (root frame, m)"); ax.set_ylabel(b_)
            ax.set_xlim(BOX_LO[i] - 0.01, BOX_HI[i] + 0.01); ax.set_ylim(BOX_LO[j] - 0.01, BOX_HI[j] + 0.01)
        axs[0].legend(fontsize=7, loc="upper left")
        fig.colorbar(sc, ax=axs, label="kinematic margin (deg)")
        fig.suptitle(f"right_ee_pose targets ({len(targets)}): kinematic reachability from the 0.9 envelope, frustum {FRUSTUM_DEG} deg")
        fig.savefig(out / "box_reachability.png", dpi=130)
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        im = ax2.imshow(yz, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="Reds", aspect="auto")
        ax2.set_xlabel("z (normalised, 0=0.25 m, 1=0.45 m)"); ax2.set_ylabel("y (normalised, 0=-0.30 m, 1=-0.05 m)")
        ax2.set_title("box grid: unreachable fraction over x, per (y, z) cell")
        fig2.colorbar(im, ax=ax2); fig2.savefig(out / "box_grid_unreachable_yz.png", dpi=130)
        fig3, ax3 = plt.subplots(figsize=(7, 4))
        for label_, m in (("acquired segments", ~never_static), ("never-in-frustum segments (static)", never_static)):
            ax3.hist(margin[m], bins=40, range=(-10, FRUSTUM_DEG), alpha=0.6, label=f"{label_} (n={m.sum()})", density=True)
        ax3.axvline(0, color="k", ls="--"); ax3.set_xlabel("kinematic margin = 52.640 - min theta (deg)"); ax3.legend()
        fig3.savefig(out / "margin_hist.png", dpi=130)
        say("  wrote box_reachability.png, box_grid_unreachable_yz.png, margin_hist.png")
    except Exception as e:  # pragma: no cover
        say(f"  (figures skipped: {e})")

    # ============================================================ write
    summary = {
        "config": {"optical_offset_pos": OFF_POS.tolist(), "optical_offset_quat_wxyz": OFF_QUAT.tolist(),
                   "cone_deg": CONE_DEG, "frustum_deg": FRUSTUM_DEG, "box_lo": BOX_LO.tolist(), "box_hi": BOX_HI.tolist(),
                   "envelope_lo": LO.tolist(), "envelope_hi": HI.tolist(), "n_samples": Ns, "sample_seed": args.seed,
                   "refine": {"iters": 120, "K": 8, "sigma0": 0.25, "sigma1": 0.002},
                   "settle_steps": settle, "segments_dump_steps": segs, "runs": [r["dir"] for r in runs],
                   "clear_m": CLEAR_M, "pin_rad": PIN_RAD, "sat_a": SAT_A},
        "acquisition_per_run": acq_summary, "acquisition_spans": spans,
        "fk_cross_check": xc, "reachability": reach_summary,
        "reachability_per_validity": {k: {"reachable_frac_all_targets": float((v["theta_min"] < FRUSTUM_DEG).mean())} for k, v in res.items()},
        "saturation_per_run": sat, "saturation_pooled": sat_pool, "box": box, "lookpoints": look,
        "wall_s": time.time() - T0,
    }
    (out / "find_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (out / "log.txt").write_text("\n".join(log) + "\n")
    say(f"\nwrote {out}/find_summary.json  wall {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
