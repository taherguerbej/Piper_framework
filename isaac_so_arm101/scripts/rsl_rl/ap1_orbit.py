"""AP-1 -- THE TANGENTIAL PRIMITIVE and its bound A. v5-S at the frozen pair, STATIC right arm,
privileged bearing, plus a scripted 2-D tangential camera velocity added to the joint command.
No student, no perception in the loop. K = 6 leaves are PLACED and read only as a measurement.

THE ACTION SPACE, PINNED
------------------------
    f      = unit ray from the optical origin to the TRUE target (the bearing)
    right  = normalise(f x z_world),  up = right x f            -- the tangent frame at the camera
    v_tan  = A * V_MAX * (cos(w t) right + sin(w t) up)         -- |v_tan| constant, ALWAYS _|_ f,
                                                                   so the range is held by construction
    q_res += J_pos^+(q) v_tan * dt                              -- damped least squares, lam = 0.02
    a_fed  = a_v5S + q_res / s                                  -- s = the 0.9-envelope half-width

`J_pos` is the position Jacobian of the OPTICAL ORIGIN w.r.t. left_joint1..6, from the same URDF
parse `perception.fk` uses. `a_fed` then goes through the env's existing filter stack unchanged --
the |a| <= 1 envelope clip, the j5 clip, and the D2 bridge's 0.15 rad/s rate clamp with
anti-windup. Nothing about v5-S is touched: it is fed the true bearing and its own action is
recorded beside the residual.

V_MAX is the tangential camera speed the 0.15 rad/s clamp buys, pinned as a CONSTANT (not
re-normalised per pose): the median over 2000 envelope configurations x random unit directions of
`QDOT_MAX / ||J^+ v_hat||_inf`. Printed, and identical for every run. A is therefore a fraction of
the clamp in the sense of the median configuration, and where a pose is worse than the median the
filter bites -- which is measured (`frac_rate_saturated`, `frac_action_clipped`) rather than hidden
by a per-pose rescale.

CROSS-CHECKS (a) and (b) run at start-up in every process; (c) is `--amplitude 0` compared with
`p3_results/v5s_noise/D1r2n128_seed12345` off-line.

THE LEAVES ARE PLACED AND UNUSED
--------------------------------
`add_render_scene(occluder="leaf", leaf_k=6)` fixes six leaves in the world around each episode's
target. Nothing in the loop reads them and the rendered frame is never consumed. Every step, the
target's `visible_fraction` behind those leaves is evaluated ANALYTICALLY at 4x supersampling by
the label's own rule (`synthetic.visible_fraction_from_depth` on the leaves' depth), batched on the
GPU and asserted at run time against the literal numpy function at 1x. That is the first
measurement of d(vf)/dt under a camera that is actually moving under a policy.
"""
from __future__ import annotations

import argparse, ast, json, math, os, sys, time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--steps", type=int, default=1050)
parser.add_argument("--outdir", required=True)
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S")
parser.add_argument("--amplitude", type=float, required=True, help="A: |v_tan| = A * V_MAX")
parser.add_argument("--omega", type=float, default=0.3, help="rad/s, rotation rate of v_tan's direction")
parser.add_argument("--lam", type=float, default=0.02, help="damped-least-squares lambda on the 3x6 position Jacobian")
parser.add_argument("--leaf-k", type=int, default=6)
parser.add_argument("--supersample", type=int, default=4, help="analytic vf raster factor")
parser.add_argument("--right-anchor-q", type=float, nargs=6, default=None, metavar="RAD")
parser.add_argument("--env-spacing", type=float, default=None)
parser.add_argument("--ortho-residual", choices=["on", "off"], default="on",
                    help="cross-check (b), PAIRED form: run the settle-and-hold with the residual ON or OFF; the "
                         "DIFFERENCE of the two optical trajectories is the primitive's own displacement, with the "
                         "plant's drift (gravity sag, the PD's own transient) differenced out")
parser.add_argument("--ortho-settle", type=int, default=90, help="hold steps before the residual is applied")
parser.add_argument("--ortho-steps", type=int, default=30, help="steps with the residual applied")
parser.add_argument("--ortho-check-only", action="store_true",
                    help="cross-check (b): hold the policy, apply v_tan for ONE step from rest, report the "
                         "radial component of the optical origin's displacement, then exit")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.mdp as mdp  # noqa: E402
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import DualPiperV5SPPORunnerCfg  # noqa: E402
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_v5s_obs import (  # noqa: E402
    POINTING_CONE_HALF_FOV_DEG as HALF_FOV_DEG, _optical_frame_world_pose)
from isaac_so_arm101.perception import fk as _pfk, geometry as _pgeo, labels as _plabels, occluders, synthetic  # noqa: E402
import v5s_student_adapter as sa  # noqa: E402

SMOKE = ROOT / "scripts" / "analysis" / "v5s_smoke.py"


def _import_settle_steps() -> int:
    for node in ast.walk(ast.parse(SMOKE.read_text(), filename=str(SMOKE))):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "SETTLE_STEPS":
                    return int(ast.literal_eval(node.value))
    raise RuntimeError("SETTLE_STEPS not found -- one definition site, no fallback.")


SETTLE_STEPS = _import_settle_steps()
COS_FOV = math.cos(math.radians(HALF_FOV_DEG))
QDOT_MAX = 0.15
CAM = dict(body_name="left_link6", offset_pos=ZED_OPTICAL_OFFSET_POS, offset_quat=ZED_OPTICAL_OFFSET_QUAT, command_name="right_ee_pose")
LEFT_LINKS = ("left_link3", "left_link4", "left_link5", "left_link6")
RIGHT_LINKS = ("right_link3", "right_link4", "right_link5", "right_link6")
K_NP = _plabels.default_intrinsics()
W_IMG, H_IMG = _plabels.IMAGE_WIDTH, _plabels.IMAGE_HEIGHT
R_T = _plabels.TARGET_RADIUS_M
TOL = synthetic.DEPTH_OCCLUSION_TOL_M
PAD = 512
CAM1 = (float(K_NP[0, 0]), float(K_NP[1, 1]), float(K_NP[0, 2]), float(K_NP[1, 2]), W_IMG, H_IMG, PAD)


# ------------------------------------------------------------------ FK chain + position Jacobian
class LeftChain:
    def __init__(self, device):
        self.dev = device
        self.fixed, self.axes = [], []
        for j in _pfk.LEFT_ARM_JOINTS:
            T = np.eye(4); T[:3, :3] = _pgeo.rpy_to_matrix(j.rpy); T[:3, 3] = j.xyz
            self.fixed.append(torch.tensor(T, dtype=torch.float64, device=device))
            self.axes.append(torch.tensor(j.axis / np.linalg.norm(j.axis), dtype=torch.float64, device=device))
        self.T_base = torch.eye(4, dtype=torch.float64, device=device)
        self.T_base[:3, 3] = torch.tensor(sa.LEFT_BASE_XYZ, dtype=torch.float64, device=device)
        self.T_opt = torch.tensor(_pgeo.T_link6_optical(), dtype=torch.float64, device=device)

    def _rot(self, axis, th):
        B = th.shape[0]
        Kx = torch.zeros(3, 3, dtype=torch.float64, device=self.dev)
        Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
        Rm = (torch.eye(3, dtype=torch.float64, device=self.dev)
              + torch.sin(th)[:, None, None] * Kx + (1.0 - torch.cos(th))[:, None, None] * (Kx @ Kx))
        T = torch.eye(4, dtype=torch.float64, device=self.dev).expand(B, 4, 4).clone(); T[:, :3, :3] = Rm
        return T

    def forward(self, q):
        """q (B,6) -> (T_leftbaseparent_optical (B,4,4), J_pos (B,3,6))."""
        B = q.shape[0]
        T = self.T_base.expand(B, 4, 4).clone()
        origins, axes_w = [], []
        for i, (Tf, ax) in enumerate(zip(self.fixed, self.axes)):
            Tj = T @ Tf
            origins.append(Tj[:, :3, 3]); axes_w.append(torch.einsum("bij,j->bi", Tj[:, :3, :3], ax))
            T = Tj @ self._rot(ax, q[:, i])
        T = T @ self.T_opt
        pe = T[:, :3, 3]
        J = torch.stack([torch.cross(axes_w[i], pe - origins[i], dim=-1) for i in range(6)], dim=-1)
        return T, J

    def pinv_v(self, J, v, lam):
        """Damped least squares q_dot = J^T (J J^T + lam^2 I)^-1 v."""
        A = J @ J.transpose(1, 2) + (lam ** 2) * torch.eye(3, dtype=torch.float64, device=self.dev)
        return torch.einsum("bji,bj->bi", J, torch.linalg.solve(A, v))

    def check(self, n=200, tol=1e-6):
        """Cross-check (a): analytic Jacobian vs a central finite difference on `n` random states."""
        rng = np.random.default_rng(0)
        lo, hi = _pfk.joint_limits()
        q = lo + rng.random((n, 6)) * (hi - lo)
        qt = torch.tensor(q, dtype=torch.float64, device=self.dev)
        T, J = self.forward(qt)
        Tn = T.cpu().numpy()
        dfk = 0.0
        for i in range(min(n, 20)):
            Tref = np.eye(4); Tref[:3, 3] = sa.LEFT_BASE_XYZ
            Tref = Tref @ _pfk.left_base_to_link6(q[i]) @ _pgeo.T_link6_optical()
            dfk = max(dfk, float(np.abs(Tn[i] - Tref).max()))
        h = 1e-6
        Jn = torch.zeros_like(J)
        for k in range(6):
            qp = qt.clone(); qp[:, k] += h; qm = qt.clone(); qm[:, k] -= h
            Jn[:, :, k] = (self.forward(qp)[0][:, :3, 3] - self.forward(qm)[0][:, :3, 3]) / (2 * h)
        dJ = float((J - Jn).abs().max())
        print(f"[xcheck a] FK vs perception.fk max|dT| {dfk:.3e} (20 states); Jacobian vs central difference "
              f"h={h} on {n} states: max|dJ| {dJ:.3e}  bar {tol}  {'PASS' if dJ < tol else 'FAIL'}")
        if dJ >= tol:
            raise SystemExit("ABORT: Jacobian cross-check (a) failed")
        return {"max_dT_vs_fk": dfk, "max_dJ_vs_fd": dJ, "n_states": n, "h": h, "bar": tol}

    def v_max(self, c, s, n=2000, seed=0):
        """The tangential camera speed the QDOT_MAX clamp buys at the MEDIAN envelope configuration."""
        rng = np.random.default_rng(seed)
        u = rng.uniform(-1.0, 1.0, size=(n, 6))
        q = c.double().cpu().numpy() + s.double().cpu().numpy() * u
        v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        qt = torch.tensor(q, dtype=torch.float64, device=self.dev)
        vt = torch.tensor(v, dtype=torch.float64, device=self.dev)
        _, J = self.forward(qt)
        dq = self.pinv_v(J, vt, 0.02)
        cost = dq.abs().max(dim=1).values                       # rad/s per 1 m/s
        return float(QDOT_MAX / torch.median(cost)), {"cost_p10": float(torch.quantile(cost, 0.1)),
                                                      "cost_p50": float(torch.median(cost)), "cost_p90": float(torch.quantile(cost, 0.9))}


# ------------------------------------------------------------------ analytic vf, per-env, batched
CUBE = None


def vf_perenv(c_cam, dc, dn, dr, cam, dtype=torch.float32):
    """visible_fraction of the target sphere behind per-env discs, by the LABEL's rule.

    c_cam (B,3) target centre in the camera frame; dc/dn (B,K,3), dr (B,K) discs in the camera
    frame. Same pixel-centre rays, same sphere hit test, same `_footprint_px` box and pad, same
    depth tolerance as `synthetic.visible_fraction_from_depth`; `cam` may be supersampled.
    """
    global CUBE
    dev = c_cam.device
    if CUBE is None or CUBE.device != dev:
        CUBE = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                            dtype=torch.float64, device=dev)
    fx, fy, cx, cy, Wc, Hc, pad = cam
    B = c_cam.shape[0]
    z = c_cam[:, 2]
    corners = c_cam[:, None, :] + R_T * CUBE[None, :, :]
    cz = corners[..., 2].clamp(min=1e-6)
    cu = corners[..., 0] / cz * fx + cx; cv = corners[..., 1] / cz * fy + cy
    ok = z > R_T
    zero = torch.zeros_like(z)
    iu0 = torch.where(ok, torch.floor(cu.min(1).values) - 1, zero).long()
    iu1 = torch.where(ok, torch.ceil(cu.max(1).values) + 1, zero).long()
    iv0 = torch.where(ok, torch.floor(cv.min(1).values) - 1, zero).long()
    iv1 = torch.where(ok, torch.ceil(cv.max(1).values) + 1, zero).long()
    zr = (z - R_T).clamp(min=1e-6)
    ru = fx * R_T / zr; rv = fy * R_T / zr
    u0 = c_cam[:, 0] / z.clamp(min=1e-9) * fx + cx; v0 = c_cam[:, 1] / z.clamp(min=1e-9) * fy + cy
    fu_lo = torch.floor(torch.clamp(u0 - ru - 2, max=0.0)).clamp(min=-pad); fu_hi = torch.ceil(torch.clamp(u0 + ru + 2, min=float(Wc))).clamp(max=Wc + pad)
    fv_lo = torch.floor(torch.clamp(v0 - rv - 2, max=0.0)).clamp(min=-pad); fv_hi = torch.ceil(torch.clamp(v0 + rv + 2, min=float(Hc))).clamp(max=Hc + pad)
    S = int(max(int((iu1 - iu0).max().item()) + 1, int((iv1 - iv0).max().item()) + 1, 1))
    S = min(S, 2 * pad + max(Wc, Hc))
    # Tripwire, not a cap: at these ranges (0.2-0.6 m for a 25 mm target) the 4x window is < 100 px.
    # A window this large would mean the target is nearly at the pupil, and silently truncating the
    # raster would mis-measure vf rather than fail.
    assert S <= 768, f"vf window {S} px: the target is at z = {float(z.min()):.4f} m, check the geometry"
    ar = torch.arange(S, device=dev)
    iu = iu0[:, None, None] + ar[None, None, :]
    iv = iv0[:, None, None] + ar[None, :, None]
    uu = iu.to(dtype) + 0.5; vv = iv.to(dtype) + 0.5
    dx = (uu - cx) / fx; dy = (vv - cy) / fy
    dd = dx * dx + dy * dy + 1.0
    c_ = c_cam.to(dtype)
    dcp = dx * c_[:, 0, None, None] + dy * c_[:, 1, None, None] + c_[:, 2, None, None]
    cc = (c_ * c_).sum(1) - R_T * R_T
    disc = dcp * dcp - dd * cc[:, None, None]
    hit = disc > 0.0
    t_t = (dcp - torch.sqrt(torch.where(hit, disc, torch.zeros_like(disc)))) / dd
    hit = hit & (t_t > 0.0)
    in_img = (iu >= 0) & (iu < Wc) & (iv >= 0) & (iv < Hc)
    in_fp = (iu >= fu_lo[:, None, None].long()) & (iu < fu_hi[:, None, None].long()) & (iv >= fv_lo[:, None, None].long()) & (iv < fv_hi[:, None, None].long())
    n_fp = (hit & in_fp).sum((1, 2)).double()
    inf = torch.full_like(t_t, float("inf"))
    other = inf.clone()
    Kd = dc.shape[1]
    dcd = dc.to(dtype); dnd = dn.to(dtype)
    for k in range(Kd):
        cd = dcd[:, k, :]; nd = dnd[:, k, :]; r_d = dr[:, k].to(dtype)
        denom = dx * nd[:, 0, None, None] + dy * nd[:, 1, None, None] + nd[:, 2, None, None]
        num = (cd * nd).sum(1)
        safe = denom.abs() > 1e-12
        td = torch.where(safe, num[:, None, None] / torch.where(safe, denom, torch.ones_like(denom)), inf)
        hd = torch.isfinite(td) & (td > 0.0)
        px = dx * td - cd[:, 0, None, None]; py = dy * td - cd[:, 1, None, None]; pz = td - cd[:, 2, None, None]
        hd = hd & ((px * px + py * py + pz * pz) <= (r_d * r_d)[:, None, None])
        other = torch.minimum(other, torch.where(hd, td, inf))
    nearer = torch.isfinite(other) & ((t_t - other) > TOL)
    n_vis = (hit & in_img & ~nearer).sum((1, 2)).double()
    vf = torch.where(n_fp > 0, (n_vis / n_fp.clamp(min=1)).clamp(max=1.0), torch.zeros_like(n_vis))
    return vf, n_vis, n_fp


def main() -> int:
    t0 = time.perf_counter()
    out = Path(args_cli.outdir); out.mkdir(parents=True, exist_ok=True)
    spec = gym.spec(args_cli.task)
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.env_spacing is not None:
        cfg.scene.env_spacing = args_cli.env_spacing
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.actions.right_arm_action.seed = args_cli.seed
    import v5s_regime
    print(f"[regime] {v5s_regime.install(cfg, regime='R-deploy', start_pose='home', right_anchor_q=args_cli.right_anchor_q)}")
    focal = sa.add_render_scene(cfg, env_spacing=args_cli.env_spacing, occluder="leaf", leaf_k=args_cli.leaf_k)
    env_w = sa.RenderEnv(cfg=cfg)
    print(f"[render] focal {focal:.6f}, housing hidden {env_w.n_housing_hidden}, spacing {cfg.scene.env_spacing}, leaves K={args_cli.leaf_k}")
    agent_cfg = DualPiperV5SPPORunnerCfg()
    wrapped = RslRlVecEnvWrapper(env_w, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)
    env = env_w.unwrapped
    right = env.action_manager.get_term("right_arm_action")
    left = env.action_manager.get_term("left_arm_action")
    robot = env.scene["robot"]
    dev = env.device
    chain = LeftChain(dev)
    xa = chain.check(n=200, tol=1e-6)
    c_env, s_env = left.envelope
    lo_env, hi_env = left.soft_limits
    V_MAX, vcost = chain.v_max(c_env[0], s_env[0])
    left_dof = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
    li = [robot.body_names.index(b) for b in LEFT_LINKS]
    ri = [robot.body_names.index(b) for b in RIGHT_LINKS]
    dt = float(env.step_dt)
    A = float(args_cli.amplitude)
    v_cmd = A * V_MAX
    SS = int(args_cli.supersample)
    CAMSS = (CAM1[0] * SS, CAM1[1] * SS, CAM1[2] * SS, CAM1[3] * SS, W_IMG * SS, H_IMG * SS, PAD * SS)
    print(f"[orbit] V_MAX {V_MAX:.5f} m/s (QDOT_MAX {QDOT_MAX} / median ||J+ v||_inf {vcost['cost_p50']:.3f} rad/s per m/s; "
          f"p10 {vcost['cost_p10']:.3f} p90 {vcost['cost_p90']:.3f});  A {A} -> |v_tan| {v_cmd:.5f} m/s;  "
          f"omega {args_cli.omega} rad/s, revolution {2*math.pi/args_cli.omega:.2f} s = {2*math.pi/args_cli.omega/dt:.0f} steps; residual ON from step {SETTLE_STEPS}")

    right.set_motion(False)
    right.reseed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    obs, _ = env.reset()
    N = env.num_envs

    # leaves, world frame, fixed for the episode -> (N,K,3)/(N,K,3)/(N,K)
    kmax = max(1, max(len(d) for d in env.ap0_discs_w))
    dcw = torch.zeros((N, kmax, 3), dtype=torch.float64, device=dev)
    dnw = torch.zeros((N, kmax, 3), dtype=torch.float64, device=dev); dnw[..., 2] = 1.0
    drw = torch.zeros((N, kmax), dtype=torch.float64, device=dev)
    discs_np = []
    for n in range(N):
        ds = tuple(env.ap0_discs_w[n]); discs_np.append(ds)
        for k, d in enumerate(ds):
            dcw[n, k] = torch.tensor(d.centre, device=dev); dnw[n, k] = torch.tensor(d.normal, device=dev); drw[n, k] = float(d.radius_m)
    print(f"[leaves] {kmax} discs per env placed, radius med {float(drw[drw>0].median()):.4f} m")

    def cam_frames():
        op, oq = _optical_frame_world_pose(env, body_name=CAM["body_name"], offset_pos=CAM["offset_pos"], offset_quat=CAM["offset_quat"])
        return op, matrix_from_quat(oq)

    def discs_cam(op, Rm):
        RT = Rm.transpose(1, 2).double()
        dc = torch.einsum("bij,bkj->bki", RT, dcw - op.double()[:, None, :])
        dn = torch.einsum("bij,bkj->bki", RT, dnw)
        return dc, dn

    # ---- cross-check (b), PAIRED: settle under hold, then run with the residual ON or OFF and
    # dump the optical trajectory. The two runs are bit-reproducible (no pixel is consumed), so their
    # DIFFERENCE is the primitive's displacement with the plant's own drift removed.
    if args_cli.ortho_check_only:
        a_hold = left.q_norm()
        ops, fs = [], []
        with torch.inference_mode():
            for t in range(args_cli.ortho_settle + args_cli.ortho_steps):
                q = robot.data.joint_pos[:, left_dof].double()
                T_c, J = chain.forward(q)
                p_cam, _, _ = mdp.camera_target_geometry(env, **CAM)
                f = torch.einsum("bij,bj->bi", T_c[:, :3, :3], p_cam.double())
                f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                a_res = torch.zeros_like(a_hold)
                if t >= args_cli.ortho_settle and args_cli.ortho_residual == "on":
                    zw = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev).expand(N, 3)
                    rt = torch.cross(f, zw, dim=-1); rt = rt / rt.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    up = torch.cross(rt, f, dim=-1); up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    ph = args_cli.omega * (t - args_cli.ortho_settle) * dt
                    v_tan = (A * V_MAX) * (math.cos(ph) * rt + math.sin(ph) * up)
                    q_res_o = chain.pinv_v(J, v_tan, args_cli.lam) * dt
                    if t == args_cli.ortho_settle:
                        q_acc = q_res_o
                    else:
                        q_acc = q_acc + q_res_o
                    a_res = (q_acc / s_env.double()).to(a_hold.dtype)
                if t == args_cli.ortho_settle:
                    ops.append(cam_frames()[0].double().cpu().numpy()); fs.append(f.cpu().numpy())
                a_hold = left.q_norm() if t < args_cli.ortho_settle else a_hold
                env.step((a_hold + a_res).clamp(-1.0, 1.0))
                if t >= args_cli.ortho_settle:
                    ops.append(cam_frames()[0].double().cpu().numpy())
        np.savez(out / f"ortho_{args_cli.ortho_residual}.npz", op=np.stack(ops), f=np.stack(fs)[0],
                 A=np.array(A), V_MAX=np.array(V_MAX), dt=np.array(dt), settle=np.array(args_cli.ortho_settle),
                 xcheck_a_dJ=np.array(xa["max_dJ_vs_fd"]))
        print(f"[xcheck b] residual {args_cli.ortho_residual}: wrote {out}/ortho_{args_cli.ortho_residual}.npz "
              f"({len(ops)} samples, A {A}, |v_tan| {A*V_MAX:.5f} m/s)")
        return 0

    # ---- validate the batched evaluator against the literal numpy function, 1x
    op, Rm = cam_frames()
    p_cam0, _, _ = mdp.camera_target_geometry(env, **CAM)
    dc, dn = discs_cam(op, Rm)
    vf1, nv1, nf1 = vf_perenv(p_cam0.double(), dc, dn, drw, CAM1, dtype=torch.float64)
    pc = p_cam0.double().cpu().numpy(); dcn = dc.cpu().numpy(); dnn = dn.cpu().numpy(); drn = drw.cpu().numpy()
    dmax = 0.0; nmax = 0
    for n in range(N):
        ds = tuple(occluders.LeafDisc(centre=dcn[n, k], normal=dnn[n, k], radius_m=float(drn[n, k])) for k in range(kmax) if drn[n, k] > 0)
        v, nv, nf = occluders.leaf_visible_fraction(synthetic.Sphere(pc[n], R_T), ds, K_NP, (H_IMG, W_IMG))
        dmax = max(dmax, abs(v - float(vf1[n]))); nmax = max(nmax, abs(nv - int(nv1[n])), abs(nf - int(nf1[n])))
    print(f"[vf] batched evaluator vs occluders.leaf_visible_fraction on {N} live configs: max|dvf| {dmax:.3e}, "
          f"max pixel-count difference {nmax}  {'PASS' if (dmax < 1e-12 and nmax == 0) else 'FAIL'}")
    if not (dmax < 1e-12 and nmax == 0):
        raise SystemExit("ABORT: the batched vf evaluator does not reproduce the label's function")

    LOG = {k: [] for k in ("theta", "in_view", "rng", "op", "q", "a_pol", "a_res", "inter", "vf", "qdot_sat", "clip", "clip_any")}
    zw = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev).expand(N, 3)
    q_res = torch.zeros((N, 6), dtype=torch.float64, device=dev)
    v_real = []
    with torch.inference_mode():
        for t in range(args_cli.steps):
            a_pol = policy(obs)
            a_res = torch.zeros_like(a_pol)
            if A > 0.0 and t >= SETTLE_STEPS:
                q = robot.data.joint_pos[:, left_dof].double()
                T_c, J = chain.forward(q)
                p_cam, _, _ = mdp.camera_target_geometry(env, **CAM)
                f = torch.einsum("bij,bj->bi", T_c[:, :3, :3], p_cam.double())
                f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                rt = torch.cross(f, zw, dim=-1)
                deg = rt.norm(dim=-1) < 1e-6
                rt = torch.where(deg[:, None], torch.cross(f, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=dev).expand(N, 3), dim=-1), rt)
                rt = rt / rt.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                up = torch.cross(rt, f, dim=-1); up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                ph = args_cli.omega * (t - SETTLE_STEPS) * dt
                v_tan = v_cmd * (math.cos(ph) * rt + math.sin(ph) * up)
                q_res = q_res + chain.pinv_v(J, v_tan, args_cli.lam) * dt
                a_res = (q_res / s_env.double()).to(a_pol.dtype)
            a_fed = a_pol + a_res
            LOG["clip"].append((a_fed.abs() > 1.0).float().mean(0).cpu())          # per joint, fraction of ENVS
            LOG["clip_any"].append((a_fed.abs() > 1.0).any(-1).float().mean().cpu())  # any joint, fraction of envs
            op_prev, _ = cam_frames()
            obs, _, _, _, _ = env.step(a_fed.clamp(-1.0, 1.0))
            p_cam, cos_a, th = mdp.camera_target_geometry(env, **CAM)
            op, Rm = cam_frames()
            dc, dn = discs_cam(op, Rm)
            vf, _, _ = vf_perenv(p_cam.double(), dc, dn, drw, CAMSS, dtype=torch.float32)
            LOG["theta"].append(torch.rad2deg(th).cpu()); LOG["in_view"].append((cos_a > COS_FOV).cpu())
            LOG["rng"].append(p_cam.norm(dim=-1).cpu()); LOG["op"].append(op.cpu())
            LOG["q"].append(robot.data.joint_pos[:, left_dof].cpu())
            LOG["a_pol"].append(a_pol.cpu()); LOG["a_res"].append(a_res.cpu()); LOG["vf"].append(vf.float().cpu())
            LOG["qdot_sat"].append((left.qdot_cmd.abs() >= 0.999 * QDOT_MAX).float().mean(0).cpu())
            lp, rp = robot.data.body_pos_w[:, li], robot.data.body_pos_w[:, ri]
            LOG["inter"].append((lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values.cpu())
            if A > 0.0 and t >= SETTLE_STEPS:
                d = (op - op_prev).double()
                v_real.append(torch.stack([(d - (d * f).sum(-1, keepdim=True) * f).norm(dim=-1) / dt, (d * f).sum(-1).abs() / dt], -1).cpu())
            if t % 200 == 0:
                print(f"  step {t:>5}/{args_cli.steps}  theta med {float(th.median())*57.2958:6.2f}  in_view {float((cos_a>COS_FOV).float().mean()):.3f}  vf med {float(vf.median()):.3f}  t {time.perf_counter()-t0:5.0f}s", flush=True)

    S = SETTLE_STEPS
    st = {k: torch.stack(v).numpy() for k, v in LOG.items()}
    TH, IV, RG, VF = st["theta"][S:], st["in_view"][S:], st["rng"][S:], st["vf"][S:]
    OP = st["op"]
    rbar = RG.mean(0, keepdims=True); drel = np.abs(RG - rbar) / np.maximum(rbar, 1e-9)
    AP = np.abs(st["a_pol"][S:]); AR = np.abs(st["a_res"][S:])
    q_l = st["q"][S:]; lo_np, hi_np = lo_env.flatten().cpu().numpy(), hi_env.flatten().cpu().numpy()
    marg = np.minimum(q_l - lo_np[None, None, :], hi_np[None, None, :] - q_l)
    vr = np.stack([x.numpy() for x in v_real]) if v_real else np.zeros((1, N, 2))
    rev = int(round(2 * math.pi / args_cli.omega / dt))
    vf0 = VF[0]; part0 = (vf0 > 0.10) & (vf0 < 0.90)
    horizon = VF[:min(rev, VF.shape[0])]
    reach_clear = (horizon >= 0.90).any(0)
    dvf = np.diff(VF, axis=0) / dt
    part_now = (VF[:-1] > 0.10) & (VF[:-1] < 0.90)
    res = {
        "amplitude": A, "V_MAX_mps": V_MAX, "v_cmd_mps": v_cmd, "omega": args_cli.omega, "lam": args_cli.lam,
        "seed": args_cli.seed, "num_envs": N, "steps": args_cli.steps, "settle_steps": S, "dt": dt,
        "leaf_k": args_cli.leaf_k, "supersample": SS, "xcheck_a": xa, "vmax_cost": vcost,
        "in_view_frac": float(IV.mean()), "tight_lt15_frac": float((TH < 15.0).mean()),
        "bearing_deg_p50": float(np.median(TH)), "bearing_deg_p95": float(np.percentile(TH, 95)),
        "range_m_med": float(np.median(RG)), "range_drift_rel_p50": float(np.median(drel)),
        "range_drift_rel_p90": float(np.percentile(drel, 90)), "range_drift_rel_max": float(drel.max()),
        "v_tan_realised_mps_p50": float(np.median(vr[..., 0])), "v_tan_realised_mps_p90": float(np.percentile(vr[..., 0], 90)),
        "v_radial_realised_mps_p50": float(np.median(vr[..., 1])),
        "v_tan_realised_over_cmd_p50": (float(np.median(vr[..., 0])) / v_cmd if v_cmd > 0 else float("nan")),
        "inter_arm_min_m": float(st["inter"][S:].min()), "inter_arm_med_m": float(np.median(st["inter"][S:])),
        "frac_action_clipped_per_joint": st["clip"][S:].mean(0).tolist(),
        "frac_action_clipped_any": float(st["clip_any"][S:].mean()),
        "frac_rate_saturated_per_joint": st["qdot_sat"][S:].mean(0).tolist(),
        "frac_rate_saturated_max_joint": float(st["qdot_sat"][S:].mean(0).max()),
        "joint_limit_min_margin_rad": float(marg.min()), "joint_limit_min_margin_per_joint": marg.min(axis=(0, 1)).tolist(),
        "a_v5s_rms": float(np.sqrt((AP ** 2).mean())), "a_v5s_rms_per_joint": np.sqrt((AP ** 2).mean(axis=(0, 1))).tolist(),
        "a_res_absmax": float(AR.max()), "a_res_rms": float(np.sqrt((AR ** 2).mean())),
        "vf_mean": float(VF.mean()), "vf_med": float(np.median(VF)),
        "vf_regime_frac": {"CLEAR": float((VF >= 0.90).mean()), "PARTIAL": float(((VF > 0.10) & (VF < 0.90)).mean()), "HIDDEN": float((VF <= 0.10).mean())},
        "dvf_dt_abs_med_all": float(np.median(np.abs(dvf))), "dvf_dt_abs_p90_all": float(np.percentile(np.abs(dvf), 90)),
        "dvf_dt_abs_med_partial": float(np.median(np.abs(dvf[part_now]))) if part_now.any() else float("nan"),
        "dvf_dt_abs_p90_partial": float(np.percentile(np.abs(dvf[part_now]), 90)) if part_now.any() else float("nan"),
        "n_partial_start": int(part0.sum()), "frac_partial_start": float(part0.mean()),
        "frac_partial_start_reaching_CLEAR_in_1rev": float(reach_clear[part0].mean()) if part0.any() else float("nan"),
        "revolution_steps": rev,
        "wall_clock_s": time.perf_counter() - t0,
    }
    (out / "ap1_orbit.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "per_env.npz", theta_deg=st["theta"], in_view=st["in_view"], range_m=st["rng"],
                        opt_pos=OP, q_left=st["q"], a_pol=st["a_pol"], a_res=st["a_res"], vf=st["vf"],
                        inter_arm=st["inter"], v_real=vr, soft_lo=lo_np, soft_hi=hi_np,
                        amplitude=np.array(A), seed=np.array(args_cli.seed), settle_steps=np.array(S), dt=np.array(dt))
    print("\n" + "=" * 78)
    for k in ("in_view_frac", "tight_lt15_frac", "range_drift_rel_p90", "v_tan_realised_mps_p50",
              "inter_arm_min_m", "frac_action_clipped_any", "frac_rate_saturated_max_joint", "a_v5s_rms",
              "vf_mean", "dvf_dt_abs_med_partial", "frac_partial_start_reaching_CLEAR_in_1rev"):
        print(f"  {k:<40} {res[k]}")
    print(f"  wrote {out}   {res['wall_clock_s']:.0f} s")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc(); rc = 1
    sys.stdout.flush(); os._exit(rc)
