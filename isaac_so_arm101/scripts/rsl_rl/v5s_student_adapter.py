"""PHASE 1a — the REAL student in the loop. Eval-side observation terms 4/5 for v5-S. READ-ONLY on
the policy. Default `--variant none` in eval_v5s.py never imports this module.

THE ADAPTER (V3: one controller, three bearing SOURCES):
  LIVE    c_hat >= T_NONE (0.10): bearing = normalize(K^-1 [u, v, 1]) from the student's keypoint.
  BRIDGE  no LIVE this step, a point is held and not expired: the last LIVE point, lifted to the
          base frame at the time it was seen (FK from joint readings + the ZED offset:
          `_optical_frame_world_pose`, which in sim IS the FK of the articulation state), is
          RE-PROJECTED through the current FK camera pose. Expires on 30 deg of accumulated
          camera rotation since the hold started, or after 60 steps (2 s).
  PRIOR   otherwise: the bearing to the BOX CENTRE from the FK camera pose.
  range   (term 5) student's range when c_hat >= T_RANGE (0.90); BRIDGE: the re-projected point's
          range; else the last claimed range; else the distance to the box centre.
The privileged target is read ONLY for diagnostics (never into b_out / range).

INDUCED GAP (P1a-gap): the wrist image handed to the student is blanked (rgb 0, depth invalid)
for `gap_len` steps from `gap_start` (dump index; counted from the reset call, so the injector
index convention of STEP33 does not apply here -- the gap is defined on the dump index).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "vision"))
from isaac_so_arm101.training.mdp.dual_piper_teacher_obs import _optical_frame_world_pose  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_CLIPPING_RANGE, CAMERA_HALF_FOV_DEG, CAMERA_HEIGHT, CAMERA_HORIZONTAL_APERTURE, CAMERA_WIDTH,
    TARGET_MARKER_CFG, URDF_OPTICAL_OFFSET_POS, URDF_OPTICAL_OFFSET_QUAT, _focal_length_for_half_fov)
from isaac_so_arm101.training.mdp.dual_piper_v5s_obs import camera_target_geometry  # noqa: E402

T_NONE, T_RANGE = 0.10, 0.90          # p4_phase_c D2c; pinned here to avoid importing torch-heavy code twice
RANGE_NORM_M = 2.0
FRUSTUM_DEG = 52.640
STUDENT_CKPT = str(ROOT / "p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt")


# ------------------------------------------------------------------ scene additions (--render)
class RenderEnv(ManagerBasedRLEnv):
    """v5-S env + the P3 target sphere synced to the command (both ends of step, on reset) + the ZED
    housing hidden. Physics- and RNG-neutral by construction; asserted bit-identical to the plain env
    by the STEP38 render-on unfed run against D1r2n128 seed 12345."""

    def __init__(self, cfg, **kw):
        super().__init__(cfg, **kw)
        from pxr import UsdGeom
        n = 0
        for prim in self.sim.stage.Traverse():
            p = str(prim.GetPath())
            if "/Robot/left_zed_camera_center/visuals" in p and p.endswith("visuals"):
                UsdGeom.Imageable(prim).MakeInvisible(); n += 1
        self.n_housing_hidden = n
        self._sync_target_marker()

    def _sync_target_marker(self):
        marker: RigidObject = self.scene["target_marker"]
        robot = self.scene["robot"]
        command = self.command_manager.get_command("right_ee_pose")
        pos_w, quat_w = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3], command[:, 3:7])
        marker.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=-1))

    def step(self, action):
        self._sync_target_marker(); out = super().step(action); self._sync_target_marker(); return out

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids); self._sync_target_marker()


def add_render_scene(cfg, env_spacing: float | None = None) -> float:
    """Camera + marker + AA off + rerender on reset; returns the solved focal length."""
    if env_spacing is not None:
        cfg.scene.env_spacing = env_spacing
    cfg.commands.right_ee_pose.debug_vis = False
    cfg.scene.target_marker = TARGET_MARKER_CFG
    focal = _focal_length_for_half_fov(CAMERA_HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
    cfg.scene.wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam", update_period=0.0, width=CAMERA_WIDTH, height=CAMERA_HEIGHT,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=CAMERA_HORIZONTAL_APERTURE, clipping_range=CAMERA_CLIPPING_RANGE),
        offset=TiledCameraCfg.OffsetCfg(pos=URDF_OPTICAL_OFFSET_POS, rot=URDF_OPTICAL_OFFSET_QUAT, convention="ros"))
    cfg.sim.render.antialiasing_mode = "Off"
    cfg.rerender_on_reset = True
    return focal


# ------------------------------------------------------------------ the student
def load_student(ckpt=STUDENT_CKPT):
    import p4_phase_c as pc
    net = pc.make_net_c(offset="ray").to(pc.DEV)
    net.load_state_dict(torch.load(ckpt, map_location=pc.DEV)); net.eval()
    return net, pc


@torch.no_grad()
def student_predict(net, pc, rgb_u8, depth, K):
    """EXACTLY `p4_smoke_p2.Data.batch` + `Net.forward` + `backproject_t` on live tensors."""
    rgb = rgb_u8.float() / 255.0
    d = depth.float()
    valid = torch.isfinite(d) & (d > 0.01) & (d < 20.0)
    d = torch.where(valid, d, torch.zeros_like(d))
    dn = ((d.clamp(0.10, 2.00) - 0.10) / 1.90) * valid
    x = torch.cat([rgb.permute(0, 3, 1, 2), dn[:, None], valid.float()[:, None]], 1)
    o = net(x, d, K)
    p = pc.p4.backproject_t(o["u"], o["v"], o["z"], K)
    return {"u": o["u"], "v": o["v"], "z": o["z"], "c_hat": torch.sigmoid(o["conf_logit"]).flatten(), "point_cam": p}


def _fk_segments_np():
    """Lazy import of the verified numpy chain (scripts/analysis) for the FK self-occlusion mask."""
    import sys as _s
    _s.path.insert(0, str(ROOT / "scripts" / "analysis"))
    _argv = _s.argv; _s.argv = [_argv[0]]
    import release_gate_mask as gm  # noqa
    _s.argv = _argv
    return gm


def fk_sightline_clear(gm, qL, qR, opt_pos_root, opt_quat_root, p_cam, r):
    """True where NO link segment of either arm (links 3-6 + gripper) is within r of the ray
    optical-origin -> camera-frame point p_cam. All numpy, root frame."""
    segs, _ = gm.segments_both_arms(qL, qR)
    pw = opt_pos_root + gm.qapply(opt_quat_root, p_cam)
    return gm.ray_min_dist(opt_pos_root, pw, segs).min(1) >= r


def border_dist_px(u, v, W=CAMERA_WIDTH, H=CAMERA_HEIGHT):
    return torch.minimum(torch.minimum(u, W - u), torch.minimum(v, H - v))


def bearing_from_uv(u, v, K):
    """THE ADAPTER's term-4 map: normalize(K^-1 [u, v, 1])."""
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    return d / d.norm(dim=-1, keepdim=True)


def quat_angle(qa, qb):
    """Angle (rad) of qa^-1 * qb, stable for small angles. (N,4) wxyz each."""
    qa = qa / qa.norm(dim=-1, keepdim=True); qb = qb / qb.norm(dim=-1, keepdim=True)
    w1, x1, y1, z1 = qa[:, 0], -qa[:, 1], -qa[:, 2], -qa[:, 3]
    w2, x2, y2, z2 = qb.unbind(-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return 2.0 * torch.atan2(torch.sqrt(x * x + y * y + z * z), w.abs())


def lift(opt_pos, opt_quat, p_cam):
    """camera-frame point -> base/world point through the FK camera pose (the BRIDGE store)."""
    return combine_frame_transforms(opt_pos, opt_quat, p_cam)[0]


def reproject(opt_pos, opt_quat, point_w):
    """base/world point -> camera-frame point through the CURRENT FK camera pose (the BRIDGE read)."""
    return subtract_frame_transforms(opt_pos, opt_quat, point_w)[0]


@dataclass
class AdapterSpec:
    name: str = "student"
    bridge: bool = True
    bridge_max_rot_deg: float = 30.0
    bridge_max_steps: int = 60
    gap_start: int | None = None        # dump index of the first blanked step (None = no gap)
    gap_len: int = 60
    student_ckpt: str = STUDENT_CKPT
    #: V3.1 (j'): LIVE additionally requires the keypoint >= this many px from the image border
    #: (None = the STEP38 rule, c_hat only). B0's one axis.
    live_border_px: float | None = None
    #: V3.1 (j'): the release-gate CLAIM = c_hat >= T_RANGE AND border mask AND FK mask (Phase 1b)
    claim_border_px: float | None = None
    claim_fk_mask: bool = False
    fk_mask_r: float = 0.04
    #: latch: N consecutive claims with |dR| < dr_mm over the window; latched point = window mean
    latch_n: int = 10
    latch_dr_mm: float = 10.0
    #: V3.1 (l): "range" = |dR| of the student's camera-frame range over the window (STEP40, fails
    #: whenever the camera moves radially); "base" = the DIAMETER of the FK-lifted base-frame points
    #: over the window (the camera's own motion cancels).
    latch_mode: str = "range"
    cam: dict = field(default_factory=dict)


SPECS = {
    "student": AdapterSpec("student"),
    "student-border": AdapterSpec("student-border", live_border_px=20.0),          # B0
    "student-gate": AdapterSpec("student-gate", live_border_px=20.0, claim_border_px=20.0, claim_fk_mask=True),   # Phase 1b (STEP40)
    "student-gate-base": AdapterSpec("student-gate-base", live_border_px=20.0, claim_border_px=20.0, claim_fk_mask=True, latch_mode="base"),  # V3.1 (l)
    "student-gap-bridge": AdapterSpec("student-gap-bridge", bridge=True, gap_start=300, gap_len=60),
    "student-gap-prior": AdapterSpec("student-gap-prior", bridge=False, gap_start=300, gap_len=60),
}


class StudentAdapter(ManagerTermBase):
    """Term 4. Publishes term 5 (`output_range_norm`) and per-step diagnostics (`arrays()`)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.spec: AdapterSpec = cfg.params["spec"]
        self.net, self.pc = load_student(self.spec.student_ckpt)
        N, dev = self.num_envs, self.device
        self._point_w = torch.zeros(N, 3, device=dev)
        self._have_point = torch.zeros(N, dtype=torch.bool, device=dev)
        self._hold_quat0 = torch.zeros(N, 4, device=dev); self._hold_quat0[:, 0] = 1.0
        self._hold_steps = torch.zeros(N, dtype=torch.long, device=dev)
        self._last_range = torch.full((N,), float("nan"), device=dev)
        self._step = torch.zeros(N, dtype=torch.long, device=dev)
        self.output_range_norm = torch.zeros(N, 1, device=dev)
        self._acc = {}
        self.last = None
        # latch state (Phase 1b): consecutive-claim counter, window of estimated points (root frame)
        self._claim_run = torch.zeros(N, dtype=torch.long, device=dev)
        self._win_pts = torch.zeros(self.spec.latch_n, N, 3, device=dev)
        self._win_r = torch.zeros(self.spec.latch_n, N, device=dev)
        self.latched = torch.zeros(N, dtype=torch.bool, device=dev)
        self.latch_step = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.latched_point_root = torch.zeros(N, 3, device=dev)
        self._gm = _fk_segments_np() if self.spec.claim_fk_mask else None
        env.v5s_student_adapter = self

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        if env_ids is None or (torch.is_tensor(env_ids) and env_ids.numel() == self.num_envs):
            self._acc = {}
        self._have_point[idx] = False
        self._hold_steps[idx] = 0
        self._last_range[idx] = float("nan")
        self._step[idx] = 0
        self._claim_run[idx] = 0
        self.latched[idx] = False
        self.latch_step[idx] = -1
        return {}

    def _push(self, k, v):
        self._acc.setdefault(k, []).append(v.detach().cpu().numpy())

    def arrays(self):
        return {k: np.stack(v) for k, v in self._acc.items()}

    def __call__(self, env, spec: AdapterSpec):
        cam = env.scene["wrist_cam"]
        cam.update(env.physics_dt, force_recompute=True)
        rgb = cam.data.output["rgb"]; dep = cam.data.output["distance_to_image_plane"].squeeze(-1)
        K = cam.data.intrinsic_matrices[0]
        gap = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if spec.gap_start is not None:
            # the term is called once at reset (step 0 of the dump = the first env.step's obs is step index 1 here);
            # the dump index t corresponds to self._step == t + 1 (the reset call is 0)
            gap = (self._step >= spec.gap_start + 1) & (self._step < spec.gap_start + 1 + spec.gap_len)
            if bool(gap.any()):
                rgb = torch.where(gap[:, None, None, None], torch.zeros_like(rgb), rgb)
                dep = torch.where(gap[:, None, None], torch.zeros_like(dep), dep)     # 0 -> invalid
        pr = student_predict(self.net, self.pc, rgb, dep, K)
        opt_pos, opt_quat = _optical_frame_world_pose(env, spec.cam["body_name"], spec.cam["offset_pos"], spec.cam["offset_quat"])
        robot: Articulation = env.scene["robot"]
        r = getattr(env.cfg.commands, spec.cam["command_name"]).ranges
        centre_b = torch.tensor([0.5 * (r.pos_x[0] + r.pos_x[1]), 0.5 * (r.pos_y[0] + r.pos_y[1]), 0.5 * (r.pos_z[0] + r.pos_z[1])],
                                device=self.device).expand(self.num_envs, 3)
        centre_w = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, centre_b)[0]
        p_prior = reproject(opt_pos, opt_quat, centre_w)
        r_prior = p_prior.norm(dim=-1); b_prior = p_prior / r_prior[:, None].clamp(min=1e-6)

        bd = border_dist_px(pr["u"], pr["v"])
        live = pr["c_hat"] >= T_NONE
        if spec.live_border_px is not None:
            live = live & (bd >= spec.live_border_px)                   # V3.1 (j'): the SOURCE's LIVE
        claim = pr["c_hat"] >= T_RANGE
        if spec.claim_border_px is not None:
            claim = claim & (bd >= spec.claim_border_px)                # (j') primary withhold
        b_live = bearing_from_uv(pr["u"], pr["v"], K)
        r_student = pr["point_cam"].norm(dim=-1)
        self._last_range = torch.where(claim, r_student, self._last_range)
        have_r = ~torch.isnan(self._last_range)
        r_live = torch.where(have_r, self._last_range, r_prior)          # term 5 on a LIVE step

        # --- BRIDGE bookkeeping
        if spec.bridge:
            rot = quat_angle(self._hold_quat0, opt_quat)
            expired = (rot >= math.radians(spec.bridge_max_rot_deg)) | (self._hold_steps >= spec.bridge_max_steps)
            bridge = ~live & self._have_point & ~expired
            p_b = reproject(opt_pos, opt_quat, self._point_w)
            r_bridge = p_b.norm(dim=-1); b_bridge = p_b / r_bridge[:, None].clamp(min=1e-6)
        else:
            bridge = torch.zeros_like(live); rot = torch.zeros_like(r_prior)
            b_bridge = b_prior; r_bridge = r_prior
        src = torch.where(live, 0, torch.where(bridge, 1, 2))
        b_out = torch.where(live[:, None], b_live, torch.where(bridge[:, None], b_bridge, b_prior))
        r_out = torch.where(live, r_live, torch.where(bridge, r_bridge, torch.where(have_r, self._last_range, r_prior)))
        self.output_range_norm = (r_out[:, None] / RANGE_NORM_M).clamp(0.0, 1.0)

        # state carried: a LIVE step (re)stores the point and restarts the hold clock
        self._point_w = torch.where(live[:, None], lift(opt_pos, opt_quat, b_live * r_live[:, None]), self._point_w)
        self._hold_quat0 = torch.where(live[:, None], opt_quat, self._hold_quat0)
        self._hold_steps = torch.where(live, torch.zeros_like(self._hold_steps), self._hold_steps + 1)
        self._have_point = self._have_point | live

        # --- (j') secondary withhold: FK self-occlusion mask on the ray to the ESTIMATED point
        fk_clear = torch.ones_like(claim)
        if spec.claim_fk_mask:
            origins = env.scene.env_origins
            qL = robot.data.joint_pos[:, self._lids].cpu().numpy().astype(float) if hasattr(self, "_lids") else None
            if qL is None:
                self._lids = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
                self._rids = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
                qL = robot.data.joint_pos[:, self._lids].cpu().numpy().astype(float)
            qR = robot.data.joint_pos[:, self._rids].cpu().numpy().astype(float)
            clear_np = fk_sightline_clear(self._gm, qL, qR, (opt_pos - origins).cpu().numpy().astype(float),
                                          opt_quat.cpu().numpy().astype(float), pr["point_cam"].cpu().numpy().astype(float), spec.fk_mask_r)
            fk_clear = torch.as_tensor(clear_np, device=self.device)
            claim = claim & fk_clear
        # --- latch bookkeeping (Phase 1b): N consecutive claims, |dR| < dr over the window
        p_root = lift(opt_pos, opt_quat, pr["point_cam"]) - env.scene.env_origins
        self._claim_run = torch.where(claim, self._claim_run + 1, torch.zeros_like(self._claim_run))
        self._win_pts = torch.roll(self._win_pts, -1, 0); self._win_pts[-1] = p_root
        self._win_r = torch.roll(self._win_r, -1, 0); self._win_r[-1] = r_student
        if spec.latch_mode == "base":
            W = self._win_pts                                        # (n, N, 3) lifted points, root frame
            diam = (W[:, None] - W[None, :]).norm(dim=-1).amax(dim=(0, 1))      # max pairwise distance per env
            stable = diam * 1000.0 < spec.latch_dr_mm
        else:
            stable = (self._win_r.max(0).values - self._win_r.min(0).values) * 1000.0 < spec.latch_dr_mm
        new_latch = (~self.latched) & (self._claim_run >= spec.latch_n) & stable
        self.latched_point_root = torch.where(new_latch[:, None], self._win_pts.mean(0), self.latched_point_root)
        self.latch_step = torch.where(new_latch, self._step, self.latch_step)
        self.latched = self.latched | new_latch

        # --- diagnostics ONLY (privileged): never enters b_out / r_out
        p_cam, cos_a, theta = camera_target_geometry(env, spec.cam["body_name"], spec.cam["offset_pos"], spec.cam["offset_quat"], spec.cam["command_name"])
        r_true = p_cam.norm(dim=-1); b_true = p_cam / r_true[:, None].clamp(min=1e-6)
        ang = lambda b: torch.rad2deg(torch.acos((b * b_true).sum(-1).clamp(-1.0, 1.0)))
        self._push("src", src.to(torch.int8)); self._push("c_hat", pr["c_hat"]); self._push("claim", claim)
        self._push("b_err_student_deg", ang(b_live)); self._push("b_err_fed_deg", ang(b_out))
        self._push("r_hat", r_student); self._push("r_fed", r_out); self._push("r_true", r_true)
        self._push("theta_true_deg", torch.rad2deg(theta)); self._push("in_frustum", theta <= math.radians(FRUSTUM_DEG))
        self._push("gap", gap); self._push("hold_rot_deg", torch.rad2deg(rot)); self._push("hold_steps", self._hold_steps)
        self._push("point_err_mm", (pr["point_cam"] - p_cam).norm(dim=-1) * 1000.0)
        # STEP39: what the release-gate mask needs offline -- the estimated point, the camera pose
        # (FK of the joint state, the verified chain) and the true camera-frame target, every step
        self._push("point_cam", pr["point_cam"]); self._push("opt_pos_w", opt_pos); self._push("opt_quat_w", opt_quat)
        self._push("p_cam_true", p_cam); self._push("uv", torch.stack([pr["u"], pr["v"]], -1))
        self._push("border_px", bd); self._push("fk_clear", fk_clear); self._push("latched", self.latched)
        self._push("p_est_root", p_root); self._push("opt_pos_root", opt_pos - env.scene.env_origins); self._push("win_stable", stable)
        self.last = {"u": pr["u"], "v": pr["v"], "c_hat": pr["c_hat"], "K": K, "src": src}
        self._step = self._step + 1
        return b_out


def student_range_norm(env, spec: AdapterSpec):
    return env.v5s_student_adapter.output_range_norm


def install(cfg, spec: AdapterSpec, cam: dict) -> None:
    spec.cam = cam
    cfg.observations.policy.target_bearing_cam.func = StudentAdapter
    cfg.observations.policy.target_bearing_cam.params = {"spec": spec}
    cfg.observations.policy.target_range_norm.func = student_range_norm
    cfg.observations.policy.target_range_norm.params = {"spec": spec}


# ------------------------------------------------------------------ cross-checks (a) and (c), from dump arrays
def xcheck_adapter_bearing(opt_pos, opt_quat, target_w, K, n=200, seed=0):
    """(a) 200 GT keypoints (true target projected with K) through `bearing_from_uv` vs the true bearing."""
    rng = np.random.default_rng(seed)
    p = subtract_frame_transforms(opt_pos, opt_quat, target_w)[0].double().cpu().numpy()
    p = p[p[:, 2] > 0.02]
    pick = rng.choice(len(p), size=min(n, len(p)), replace=False); p = p[pick]
    Kn = K.double().cpu().numpy()
    u = p[:, 0] / p[:, 2] * Kn[0, 0] + Kn[0, 2]; v = p[:, 1] / p[:, 2] * Kn[1, 1] + Kn[1, 2]
    d = np.stack([(u - Kn[0, 2]) / Kn[0, 0], (v - Kn[1, 2]) / Kn[1, 1], np.ones(len(p))], 1)
    b64 = d / np.linalg.norm(d, axis=1, keepdims=True); bt = p / np.linalg.norm(p, axis=1, keepdims=True)
    b32 = bearing_from_uv(torch.tensor(u, dtype=torch.float32), torch.tensor(v, dtype=torch.float32), K.cpu().float()).double().numpy()
    bflip = bearing_from_uv(torch.tensor(u, dtype=torch.float32), torch.tensor(-v + 2 * Kn[1, 2], dtype=torch.float32), K.cpu().float()).double().numpy()
    return {"n": int(len(p)), "float64_max_abs": float(np.abs(b64 - bt).max()), "float32_term_max_abs": float(np.abs(b32 - bt).max()),
            "v_sign_flip_control_max_abs": float(np.abs(bflip - bt).max()), "pass_1e-6_float64": bool(np.abs(b64 - bt).max() <= 1e-6)}


def xcheck_bridge_reprojection(opt_pos_sub, opt_quat_sub, target_w, n_pairs=50, seed=0):
    """(c) lift the TRUE camera-frame target at t0 through the FK pose, re-project at t1 through the FK pose,
    compare with the privileged camera-frame target at t1. opt_*_sub: (S,N,·) sub-sampled states; target_w (N,3)
    fixed per episode. Residuals must sit at the STEP33 float32 floor (world-coordinate ulps)."""
    rng = np.random.default_rng(seed)
    S, N = opt_pos_sub.shape[:2]
    res_m, res_rad = [], []
    for _ in range(n_pairs):
        n = int(rng.integers(N)); t0, t1 = sorted(rng.choice(S, size=2, replace=False))
        p0 = subtract_frame_transforms(opt_pos_sub[t0, n:n + 1], opt_quat_sub[t0, n:n + 1], target_w[n:n + 1])[0]
        lifted = lift(opt_pos_sub[t0, n:n + 1], opt_quat_sub[t0, n:n + 1], p0)
        p1_b = reproject(opt_pos_sub[t1, n:n + 1], opt_quat_sub[t1, n:n + 1], lifted)
        p1 = subtract_frame_transforms(opt_pos_sub[t1, n:n + 1], opt_quat_sub[t1, n:n + 1], target_w[n:n + 1])[0]
        res_m.append(float((p1_b - p1).norm()))
        c = (p1_b * p1).sum() / (p1_b.norm() * p1.norm()).clamp(min=1e-9)
        res_rad.append(float(torch.acos(c.clamp(-1, 1))))
    ulp = float(np.spacing(np.float32(float(opt_pos_sub.abs().max()))))
    return {"n_pairs": n_pairs, "max_pos_residual_m": max(res_m), "median_pos_residual_m": float(np.median(res_m)),
            "max_bearing_residual_rad": max(res_rad), "float32_ulp_at_max_world_coord_m": ulp,
            "max_pos_residual_in_ulps": max(res_m) / ulp}
