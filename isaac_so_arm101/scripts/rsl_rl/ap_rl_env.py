"""Phase C — `APRecoverVecEnv`: the AP RECOVER task as an rsl_rl VecEnv (PHASE_B_PREREG_2026-09-13.md §4, executor E0).

Built ON TOP of the scripted-driver harness's own pieces so the policy and the comparators share everything but the
driver: the same env cfg edits (v5s_regime R-deploy + the static right anchor, the student adapter term, the render
scene with K = 1 ray-placed leaves and pool starts), the same executor class (`ap_osc.OSC`, frozen parameters), the
same direct-reset acceptance rules and strata, the same (p) stop (`ap_rl_episode`), the same observation assembler
(`rl_ap_obs_spec_v1._row`). What is NEW here and nowhere in the harness: asynchronous per-env resets at termination
(A/B/C), the reward, the frame stack, and the critic's privileged group.

PHASE_B §8 amendments of 2026-09-13 (design audit): the action mapping is `ap_rl_action.direction_from_action` (normalise-raw,
dead zone, finite-checked, shared with the harness's --driver policy); A, B AND C are true terminals for PPO (`time_outs` is
all-False: no continuation bootstrap on the budget); an exhausted reset-retry budget ABORTS the run instead of admitting the
start; the executor's per-step wall trace is off (`trace=False`) so a 48,000-step run does not accumulate it.

Must be created AFTER `AppLauncher` (Isaac imports). One Isaac process at a time on this rig.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv

import ap1_common as C
import ap_rl_episode as E
import v5s_regime
import v5s_student_adapter as sa
from ap_osc import OSC, QDOT_MAX, frozen_params
from ap_rl_action import ACTION_DEAD, direction_from_action  # noqa: F401
from rl_ap_obs_spec_v1 import FRAME_STACK, IDX, OBS_DIM, PRIVILEGED_DENYLIST, _row, stop_hot  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]

# ---- the frozen stack (run_stage0b_mixed.sh:10-15; PHASE_B §4). Every value here is a Phase-B constant.
REST = (-0.7249, 2.4940, -2.3962, 1.0888, 0.7642, -0.2077)
COMP = (-0.7253, 2.3935, -2.4704, 1.0927, 0.7608, -0.2077)
STUDENT_SPEC = "student-gate-base-rd1d-diag"
LEAF_K, LEAF_PLACE, RAY_BAND_NAME = 1, "ray", "train"
START_STRATA = (0.15, 0.15, 0.70)
START_RANGE_M, START_CLEARANCE_M, START_EXEC_BAR, RESET_MAX_TRIES = (0.15, 0.80), 0.08, 0.5, 20
AMPLITUDE, SUPERSAMPLE, J6_FREE = 0.30, 4, True
NDIR = 16
CRITIC_DIM = 6                # vf_true, b_true_cam (3), r_true / 2, stop_hot on true vf
PRIV_FIELDS = ("vf_true", "b_true_cam_x", "b_true_cam_y", "b_true_cam_z", "r_true_norm", "true_clear")
STRATA_EDGES = (0.0, 0.7, 0.9, 1.01)


class APRecoverVecEnv(VecEnv):
    def __init__(self, *, num_envs: int, device: str, scene_seed: int, w_dense: float, w_time: float,
                 task: str = "Isaac-Dual-Piper-Search-v5S", env_spacing: float | None = None,
                 log_episodes: Path | None = None, clear_adapter_diag: bool = True, verbose: bool = True):
        import gymnasium as gym
        import importlib
        import isaac_so_arm101.training  # noqa: F401  (registers the task)
        import isaac_so_arm101.training.mdp as mdp
        from isaaclab.utils.math import matrix_from_quat
        from isaac_so_arm101.training.dual_piper_teacher_env_cfg import ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT
        from isaac_so_arm101.training.mdp.dual_piper_v5s_obs import POINTING_CONE_HALF_FOV_DEG, _optical_frame_world_pose
        from isaac_so_arm101.perception import occluders, synthetic
        self._mdp, self._m4q, self._ofwp = mdp, matrix_from_quat, _optical_frame_world_pose
        self._occluders, self._synthetic = occluders, synthetic
        self.CAM = dict(body_name="left_link6", offset_pos=ZED_OPTICAL_OFFSET_POS, offset_quat=ZED_OPTICAL_OFFSET_QUAT,
                        command_name="right_ee_pose")
        self.COS_FOV = math.cos(math.radians(POINTING_CONE_HALF_FOV_DEG))
        self.w_dense, self.w_time = float(w_dense), float(w_time)
        self.verbose = verbose; self.clear_adapter_diag = clear_adapter_diag
        self.num_envs = int(num_envs); self.num_actions = 2; self.device = torch.device(device)
        self.max_episode_length = E.BUDGET + 1
        self.scene_seed = int(scene_seed)
        self.cfg = {"task": "AP-RECOVER-v1 (PHASE_B_PREREG_2026-09-13 §4, E0)", "isaac_task": task, "scene_seed": self.scene_seed, "num_envs": self.num_envs,
                    "w_dense": self.w_dense, "w_time": self.w_time, "student_spec": STUDENT_SPEC, "leaf_k": LEAF_K,
                    "start_strata": START_STRATA, "amplitude": AMPLITUDE, "frame_stack": FRAME_STACK, "obs_dim": OBS_DIM}
        # ---- env cfg, exactly as ap1_osc.py builds it for an ap2 direct cell
        spec = gym.spec(task)
        mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
        cfg = getattr(importlib.import_module(mod_name), cls_name)()
        cfg.scene.num_envs = self.num_envs
        if env_spacing is not None:
            cfg.scene.env_spacing = env_spacing
        cfg.sim.device = device
        cfg.seed = self.scene_seed
        cfg.actions.right_arm_action.seed = self.scene_seed
        self.cfg["regime"] = v5s_regime.install(cfg, regime="R-deploy", start_pose="home", right_anchor_q=list(REST), right_anchor_cmd=list(COMP))
        aspec = sa.SPECS[STUDENT_SPEC]
        assert aspec.vf_hat_diag, "the stop needs vf_hat"
        sa.install(cfg, aspec, self.CAM)
        sa.add_render_scene(cfg, env_spacing=env_spacing, occluder="leaf", leaf_k=LEAF_K, leaf_place=LEAF_PLACE,
                            leaf_band=sa.RAY_BANDS[RAY_BAND_NAME], start_pose="pool", start_range=START_RANGE_M)
        self.env = sa.RenderEnv(cfg=cfg)
        env = self.env; dev = self.device; N = self.num_envs
        self.right = env.action_manager.get_term("right_arm_action"); self.left = env.action_manager.get_term("left_arm_action")
        self.robot = env.scene["robot"]
        self.chain = C.LeftChain(dev)
        xa = self.chain.check(n=200)
        if not xa["pass"]:
            raise RuntimeError("cross-check (a) failed")
        c_env, s_env = self.left.envelope
        lo_cmd, hi_cmd = self.left.soft_limits
        lo = lo_cmd[0].double().clone(); hi = hi_cmd[0].double().clone()
        lo[5] = max(float(lo_cmd[0, 5]), float(self.chain.urdf_lo[5])); hi[5] = min(float(hi_cmd[0, 5]), float(self.chain.urdf_hi[5]))
        self.left_dof = [self.robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
        self.right_dof = [self.robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
        LL = ("left_link3", "left_link4", "left_link5", "left_link6"); RL = ("right_link3", "right_link4", "right_link5", "right_link6")
        self.li = [self.robot.body_names.index(b) for b in LL]; self.ri = [self.robot.body_names.index(b) for b in RL]
        self.dt = float(env.step_dt)
        rng = np.random.default_rng(0)
        qs = c_env[0].double().cpu().numpy() + s_env[0].double().cpu().numpy() * rng.uniform(-1, 1, (2000, 6))
        vv = rng.normal(size=(2000, 3)); vv /= np.linalg.norm(vv, axis=1, keepdims=True)
        _, Jv_s, _ = self.chain.forward(torch.tensor(qs, dtype=torch.float64, device=dev))
        A_s = Jv_s @ Jv_s.transpose(1, 2) + 0.02 ** 2 * torch.eye(3, dtype=torch.float64, device=dev)
        dq_s = torch.einsum("bji,bj->bi", Jv_s, torch.linalg.solve(A_s, torch.tensor(vv, dtype=torch.float64, device=dev)))
        self.V_MAX = float(QDOT_MAX / torch.median(dq_s.abs().max(dim=1).values))
        self.A = AMPLITUDE; SS = SUPERSAMPLE
        self.CAMSS = (C.CAM1[0] * SS, C.CAM1[1] * SS, C.CAM1[2] * SS, C.CAM1[3] * SS, C.W_IMG * SS, C.H_IMG * SS, C.PAD * SS)
        self.P = frozen_params()
        self.cfg["executor"] = vars(self.P); self.cfg["V_MAX"] = self.V_MAX
        # the harness resets ONCE inside RslRlVecEnvWrapper(...) (isaaclab_rl vecenv_wrapper.py: `self.env.reset()` in __init__) and
        # once more after seeding; both advance the per-env scene streams (_pose_rng / _occ_rng), so the same two resets are made here
        env.reset()
        self.right.set_motion(False); self.right.reseed(self.scene_seed); torch.manual_seed(self.scene_seed)
        obs0, _ = env.reset()
        self.ada = env.v5s_student_adapter
        kmax = max(1, max(len(d) for d in env.ap0_discs_w))
        self.dcw = torch.zeros((N, kmax, 3), dtype=torch.float64, device=dev)
        self.dnw = torch.zeros((N, kmax, 3), dtype=torch.float64, device=dev); self.dnw[..., 2] = 1.0
        self.drw = torch.zeros((N, kmax), dtype=torch.float64, device=dev)
        self._refresh_discs(np.arange(N))
        self._validate_vf_evaluator()
        k_bridge, qdot_max_live, _ = self.left.bridge_gains
        assert abs(qdot_max_live - QDOT_MAX) < 1e-9
        self.osc = OSC(self.chain, lo[None, :].expand(N, 6).clone(), hi[None, :].expand(N, 6).clone(), c_env.double(), s_env.double(),
                       dev, not J6_FREE, -0.19, k_bridge, self.P, trace=False)     # no per-step wall trace in training
        self.osc.reset(self.robot.data.joint_pos[:, self.left_dof].double())
        # ---- strata by env index (exact quotas), wall pools
        fr = np.asarray(START_STRATA, np.float64); fr = fr / fr.sum()
        counts = np.floor(fr * N).astype(int); counts[-1] = N - counts[:-1].sum()
        self.want_stratum = np.concatenate([np.full(c, i) for i, c in enumerate(counts)])
        draw_of = {0: sa.DRAW_3J, 1: sa.DRAW_2J, 2: sa.DRAW_PLAIN}
        env.ap0_draw_type = np.array([draw_of[int(w)] for w in self.want_stratum], dtype=np.int64)
        self.cfg["pool_sizes"] = env.build_wall_pools(self.osc.lo[0].cpu().numpy(), self.osc.hi[0].cpu().numpy())
        self.th_e = torch.arange(NDIR, dtype=torch.float64, device=dev) * (2 * math.pi / NDIR)
        self.band_lo, self.band_hi = sa.RAY_BANDS[RAY_BAND_NAME]
        # ---- episode state
        self.k = torch.zeros(N, dtype=torch.long, device=dev)               # decision index per env
        self.episode_length_buf = self.k
        self.run = np.zeros(N, dtype=np.int64)                              # the (p) hold counter
        self.stop_run = np.zeros(N, dtype=np.int64)                         # the assembler's copy (must equal run)
        self.vf_prev = torch.zeros(N, dtype=torch.float64, device=dev)      # true vf of the state at the current decision
        self.start_vf = torch.zeros(N, dtype=torch.float64, device=dev)
        self.R0 = torch.ones(N, 1, dtype=torch.float64, device=dev)
        self.dirs = torch.zeros(N, 2, dtype=torch.float64, device=dev); self.dirs[:, 0] = 1.0
        self.stack = torch.zeros(N, FRAME_STACK, OBS_DIM, dtype=torch.float32, device=dev)
        self.priv = torch.zeros(N, CRITIC_DIM, dtype=torch.float32, device=dev)
        self.obs_row = np.zeros((N, OBS_DIM), dtype=np.float64)
        self.reset_tries = np.zeros(N, dtype=np.int64)
        self.n_resets = 0; self.n_reset_attempts = 0; self.reject_hist = {}
        self.ep_stats = {"A": 0, "B": 0, "C": 0, "len_sum": 0, "n": 0}
        self.total_steps = 0; self.t_wall0 = time.perf_counter()
        self._ep_log = open(log_episodes, "a") if log_episodes else None
        self.starts = {k: [] for k in ("env_id", "vf", "range_m", "clearance_m", "left_q", "exec_frac", "reset_index")}   # every accepted start
        # every env starts a fresh episode: the first reset is the harness's direct reset for ALL envs
        self._reset_envs(np.arange(N), first=True)
        if verbose:
            print(f"[ap_rl_env] N {N}  scene_seed {self.scene_seed}  V_MAX {self.V_MAX:.5f}  |v_tan| {self.A * self.V_MAX:.5f} m/s  "
                  f"w_dense {self.w_dense} w_time {self.w_time}  obs {OBS_DIM}x{FRAME_STACK}={OBS_DIM * FRAME_STACK}  critic +{CRITIC_DIM}  "
                  f"pools {self.cfg['pool_sizes']}", flush=True)

    # ------------------------------------------------------------------ geometry helpers (the harness's, verbatim)
    def _cam_frames(self):
        op, oq = self._ofwp(self.env, body_name=self.CAM["body_name"], offset_pos=self.CAM["offset_pos"], offset_quat=self.CAM["offset_quat"])
        return op, self._m4q(oq)

    def _vf_now(self, p_cam, op, Rm):
        RT = Rm.transpose(1, 2).double()
        dc = torch.einsum("bij,bkj->bki", RT, self.dcw - op.double()[:, None, :])
        dn = torch.einsum("bij,bkj->bki", RT, self.dnw)
        return C.vf_perenv(p_cam.double(), dc, dn, self.drw, self.CAMSS, dtype=torch.float32)[0]

    def _refresh_discs(self, ids_np):
        for n in ids_np:
            for k_, d in enumerate(tuple(self.env.ap0_discs_w[n])):
                self.dcw[n, k_] = torch.tensor(d.centre, device=self.device); self.dnw[n, k_] = torch.tensor(d.normal, device=self.device)
                self.drw[n, k_] = float(d.radius_m)

    def _validate_vf_evaluator(self):
        op, Rm = self._cam_frames(); p_cam0, _, _ = self._mdp.camera_target_geometry(self.env, **self.CAM)
        RT = Rm.transpose(1, 2).double()
        dc0 = torch.einsum("bij,bkj->bki", RT, self.dcw - op.double()[:, None, :]); dn0 = torch.einsum("bij,bkj->bki", RT, self.dnw)
        v1, nv1, nf1 = C.vf_perenv(p_cam0.double(), dc0, dn0, self.drw, C.CAM1, dtype=torch.float64)
        pcn = p_cam0.double().cpu().numpy(); dcn = dc0.cpu().numpy(); dnn = dn0.cpu().numpy(); drn = self.drw.cpu().numpy()
        dmax, nmax = 0.0, 0
        for n in range(self.num_envs):
            ds = tuple(self._occluders.LeafDisc(centre=dcn[n, k], normal=dnn[n, k], radius_m=float(drn[n, k])) for k in range(drn.shape[1]) if drn[n, k] > 0)
            v_, nv_, nf_ = self._occluders.leaf_visible_fraction(self._synthetic.Sphere(pcn[n], C.R_T), ds, C.K_NP, (C.H_IMG, C.W_IMG))
            dmax = max(dmax, abs(v_ - float(v1[n]))); nmax = max(nmax, abs(nv_ - int(nv1[n])), abs(nf_ - int(nf1[n])))
        if not (dmax < 1e-12 and nmax == 0):
            raise RuntimeError(f"vf evaluator mismatch {dmax} {nmax}")

    def _start_metrics(self, obs):
        env, N, dev = self.env, self.num_envs, self.device
        q_ = self.robot.data.joint_pos[:, self.left_dof].double()
        p_cam_, cos_a_, th_ = self._mdp.camera_target_geometry(env, **self.CAM)
        op_, Rm_ = self._cam_frames()
        vf_ = self._vf_now(p_cam_, op_, Rm_).double()
        rng_ = p_cam_.double().norm(dim=-1)
        lp_, rp_ = self.robot.data.body_pos_w[:, self.li], self.robot.data.body_pos_w[:, self.ri]
        clr_ = (lp_.unsqueeze(2) - rp_.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values.double()
        T_, Jv_, Jw_ = self.chain.forward(q_)
        fh_w_ = torch.einsum("bij,bj->bi", Rm_.double(), p_cam_.double()); fh_w_ = fh_w_ / fh_w_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        zw_ = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
        rt_ = torch.cross(fh_w_, zw_.expand(N, 3), dim=-1); rt_ = rt_ / rt_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        up_ = torch.cross(rt_, fh_w_, dim=-1); up_ = up_ / up_.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        dw_ = torch.cos(self.th_e)[None, :, None] * rt_[:, None, :] + torch.sin(self.th_e)[None, :, None] * up_[:, None, :]
        P = self.P
        ex_ = torch.stack([C.wall_project(Jv_, Jw_, rt_, up_, q_, self.osc.lo, self.osc.hi, dw_[:, i], P.rho, P.lam, P.wall_margin, self.osc.ncols)[0].norm(dim=-1)
                           for i in range(NDIR)], dim=1)
        exec_frac_ = (ex_ > START_EXEC_BAR).double().mean(1)
        ob_ = obs["policy"] if isinstance(obs, dict) and "policy" in obs else obs
        obs_ok_ = torch.isfinite(ob_).all(dim=1) if torch.is_tensor(ob_) else torch.ones(N, dtype=torch.bool, device=dev)
        return dict(q=q_, p_cam=p_cam_, cos_a=cos_a_, vf=vf_, rng=rng_, clr=clr_, exec_frac=exec_frac_, obs_ok=obs_ok_)

    # ------------------------------------------------------------------ the adapter's per-env state (snapshot / restore around a partial reset)
    _ADA_FIELDS = ("_point_w", "_have_point", "_hold_quat0", "_hold_steps", "_last_range", "_step", "output_range_norm", "last_vf_hat",
                   "last_claim", "_claim_run", "latched", "latch_step", "latched_point_root", "_entry_ok", "_entry_pt_root", "_entry_nfp",
                   "_entry_r", "_entry_src", "last_b_out", "last_r_out", "last_src", "last_c_hat")

    def _ada_snapshot(self):
        snap = {f: getattr(self.ada, f).clone() for f in self._ADA_FIELDS if getattr(self.ada, f, None) is not None}
        snap["_win_pts"] = self.ada._win_pts.clone(); snap["_win_r"] = self.ada._win_r.clone()
        return snap

    def _ada_restore(self, snap, keep_ids):
        """Restore the adapter's per-env state on `keep_ids` (the envs NOT being reset): the extra observation_manager
        calls a partial reset needs are stateful for every env."""
        kt = torch.as_tensor(np.asarray(keep_ids, dtype=np.int64), device=self.device)
        if kt.numel() == 0:
            return
        for f, v in snap.items():
            cur = getattr(self.ada, f)
            if f in ("_win_pts", "_win_r"):
                cur[:, kt] = v[:, kt]
            else:
                cur[kt] = v[kt]

    # ------------------------------------------------------------------ direct reset with acceptance, per env subset
    def _reset_envs(self, ids_np, first=False):
        env, dev, N = self.env, self.device, self.num_envs
        ids_np = np.asarray(ids_np, dtype=np.int64)
        if ids_np.size == 0:
            return
        keep = np.setdiff1d(np.arange(N), ids_np)
        snap = None if first else self._ada_snapshot()
        todo = torch.as_tensor(ids_np, device=dev)
        accepted = np.zeros(N, dtype=bool); accepted[keep] = True
        tries = np.zeros(N, dtype=np.int64); last_reason = {}
        obs = None
        for attempt in range(RESET_MAX_TRIES + 1):
            env._reset_idx(todo)
            if env.sim.has_rtx_sensors():
                env.sim.render()
            env.scene.update(dt=env.physics_dt)
            obs = env.observation_manager.compute()
            self._refresh_discs(todo.cpu().numpy())
            self.n_reset_attempts += int(todo.numel())
            m = self._start_metrics(obs)
            bad = {"vf_out_of_band": ~((m["vf"] >= self.band_lo) & (m["vf"] < self.band_hi)),
                   "no_ray_plan": torch.tensor([not bool(env.ap0_leaf_ray_ok[n]) for n in range(N)], device=dev),
                   "target_out_of_fov": ~(m["cos_a"] > self.COS_FOV),
                   "inter_arm_clearance": m["clr"] < START_CLEARANCE_M,
                   "range_out_of_band": ~((m["rng"] >= START_RANGE_M[0]) & (m["rng"] <= START_RANGE_M[1])),
                   "no_executable_motion": m["exec_frac"] <= 0.0,
                   "obs_not_finite": ~m["obs_ok"]}
            got = np.digitize(m["exec_frac"].cpu().numpy(), STRATA_EDGES[1:-1])
            bad["wrong_stratum"] = torch.as_tensor(got != self.want_stratum, device=dev)
            rej = torch.zeros(N, dtype=torch.bool, device=dev)
            for msk in bad.values():
                rej |= msk
            rej_np = rej.cpu().numpy()
            cand = todo.cpu().numpy()
            newly = cand[rej_np[cand]]
            accepted[cand[~rej_np[cand]]] = True
            for n in newly:
                rs = [nm for nm, msk in bad.items() if bool(msk[n])]
                last_reason[int(n)] = "+".join(rs)
                for r_ in rs:
                    self.reject_hist[r_] = self.reject_hist.get(r_, 0) + 1
            if newly.size == 0:
                break
            if attempt == RESET_MAX_TRIES:
                # PHASE_B §8 (2026-09-13): an exhausted retry budget is a fault, not a start (F3: 0 of 1,485 resets got here)
                raise RuntimeError(f"reset retry budget ({RESET_MAX_TRIES}) exhausted on envs {newly.tolist()} after {self.n_resets} resets; "
                                   f"last reasons {{{', '.join(f'{int(n)}: {last_reason[int(n)]}' for n in newly)}}}")
            tries[newly] += 1
            todo = torch.as_tensor(newly, device=dev)
        self.reset_tries[ids_np] = tries[ids_np]
        if snap is not None:
            self._ada_restore(snap, keep)
        # the accepted start is s_0 for these envs: the adapter's counters restart (harness: ada.reset() at k = 0)
        ids_t = torch.as_tensor(ids_np, device=dev)
        self.ada.reset(env_ids=ids_t)
        m = self._start_metrics(obs)
        self.start_vf[ids_t] = m["vf"][ids_t]; self.vf_prev[ids_t] = m["vf"][ids_t]
        for key, arr in (("vf", m["vf"]), ("range_m", m["rng"]), ("clearance_m", m["clr"]), ("left_q", m["q"]), ("exec_frac", m["exec_frac"])):
            self.starts[key].append(arr[ids_t].float().cpu().numpy())
        self.starts["env_id"].append(ids_np.copy()); self.starts["reset_index"].append(np.full(ids_np.size, self.n_resets, dtype=np.int64))
        self.k[ids_t] = 0
        self.osc.q_cmd[ids_t] = m["q"][ids_t]
        self.R0[ids_t] = m["p_cam"].double().norm(dim=-1, keepdim=True)[ids_t]
        self.dirs[ids_t, 0] = 1.0; self.dirs[ids_t, 1] = 0.0
        # decision 0: the stop counter and o_0 (no previous action), the frame stack filled with o_0
        self.run[ids_np] = 0; self.stop_run[ids_np] = 0
        self._assemble_rows(ids_np, prev=None)
        self.run[ids_np] = self.stop_run[ids_np]                      # advance_run(0, ...) == the assembler's own step
        self.stack[ids_t] = torch.as_tensor(self.obs_row[ids_np], dtype=torch.float32, device=dev)[:, None, :].expand(-1, FRAME_STACK, -1)
        self._fill_priv(ids_t, m["vf"][ids_t], m["p_cam"][ids_t])
        self.n_resets += int(ids_np.size)
        if self.clear_adapter_diag:
            self.ada._acc = {}

    def _assemble_rows(self, ids_np, prev):
        """o for the envs `ids_np` from the adapter's live attributes; `prev` = (dirs, v_cmd, v_exec) of the previous step or None."""
        a = self.ada; sel = torch.as_tensor(ids_np, device=self.device)
        pd = None if prev is None else tuple(p[sel] for p in prev)
        X, sr = _row(a.last_b_out[sel], a.last_r_out[sel], a.last_c_hat[sel], a.last_claim[sel], a.last_vf_hat[sel], a._claim_run[sel],
                     a.latched[sel], a.last_src[sel], *(pd if pd is not None else (None, None, None)), self.stop_run[ids_np])
        if not np.isfinite(X).all():           # the training path bypasses ObsV1Online.step's assertion; assert here instead
            bad = np.nonzero(~np.isfinite(X).all(axis=1))[0]
            raise RuntimeError(f"non-finite observation row on envs {ids_np[bad].tolist()} (fields {[n for n in IDX if not np.isfinite(X[bad][:, IDX[n]]).all()]})")
        self.obs_row[ids_np] = X; self.stop_run[ids_np] = sr

    def _fill_priv(self, ids_t, vf_true, p_cam):
        r = p_cam.double().norm(dim=-1, keepdim=True).clamp(min=1e-9)
        self.priv[ids_t, 0] = vf_true.float()
        self.priv[ids_t, 1:4] = (p_cam.double() / r).float()
        self.priv[ids_t, 4] = (r.squeeze(-1) / 2.0).clamp(0, 1).float()
        self.priv[ids_t, 5] = (vf_true >= E.CLEAR).float()

    # ------------------------------------------------------------------ VecEnv interface
    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.stack.reshape(self.num_envs, -1).clone(), "critic": self.priv.clone()}, batch_size=[self.num_envs])

    def reset(self):
        return self.get_observations(), {}

    def step(self, actions: torch.Tensor):
        env, dev, N = self.env, self.device, self.num_envs
        with torch.inference_mode():
            self.dirs = direction_from_action(actions, self.dirs)          # the shared, finite-checked mapping (normalise-raw)
            q_meas = self.robot.data.joint_pos[:, self.left_dof].double()
            p_cam_pre, _, _ = self._mdp.camera_target_geometry(env, **self.CAM)
            T_meas = self.chain.forward(q_meas)[0]
            p_tgt = torch.einsum("bij,bj->bi", T_meas[:, :3, :3], p_cam_pre.double()) + T_meas[:, :3, 3]
            amp = torch.full((N,), self.A, dtype=torch.float64, device=dev)
            a_osc, info = self.osc.step(q_meas, p_tgt, self.R0, self.dirs, amp, self.dt, self.V_MAX)
            env.step(a_osc.to(torch.float32).clamp(-1.0, 1.0))
            self.total_steps += 1
            p_cam, _, _ = self._mdp.camera_target_geometry(env, **self.CAM)
            op, Rm = self._cam_frames()
            vf_next = self._vf_now(p_cam, op, Rm).double()
            self.k += 1
            k_np = self.k.cpu().numpy()
            # decision k+1: the stop on the NEW perception, scored on the true vf of the state it reads
            vfh = self.ada.last_vf_hat.cpu().numpy(); cl = self.ada.last_claim.cpu().numpy()
            self.run, _ = E.advance_run(self.run, vfh, cl)
            done_np, bucket = E.decide(k_np, self.run, vf_next.cpu().numpy())
            rew_np = E.reward(self.vf_prev.cpu().numpy(), vf_next.cpu().numpy(), self.w_dense, self.w_time, bucket)
            self.vf_prev = vf_next
            # o_{k+1} for every env (the done envs' rows are overwritten by their reset below)
            v_cmd = info["v_tan_raw"].norm(dim=-1); v_exec = info["v_tan_cmd"].norm(dim=-1)
            self._assemble_rows(np.arange(N), prev=(self.dirs, v_cmd, v_exec))
            assert np.array_equal(self.stop_run, self.run), "assembler stop_run != the (p) hold counter"
            self.stack = torch.roll(self.stack, -1, dims=1)
            self.stack[:, -1] = torch.as_tensor(self.obs_row, dtype=torch.float32, device=dev)
            self._fill_priv(torch.arange(N, device=dev), vf_next, p_cam)
            # A, B and C are all TRUE terminals of the finite-budget task: no bootstrap on C (PHASE_B §8, 2026-09-13)
            time_outs = torch.zeros(N, dtype=torch.bool, device=dev)
            done_ids = np.where(done_np)[0]
            if self._ep_log is not None:
                for e in done_ids:
                    self._ep_log.write(f"{self.total_steps},{int(e)},{bucket[e]},{int(k_np[e])},{float(self.start_vf[e]):.4f},{float(vf_next[e]):.4f}\n")
                self._ep_log.flush()
            for e in done_ids:
                b = bucket[e]; self.ep_stats["A" if b == E.A else "B" if b == E.B else "C"] += 1
                self.ep_stats["len_sum"] += int(k_np[e]); self.ep_stats["n"] += 1
            if self.clear_adapter_diag:
                self.ada._acc = {}
            if done_ids.size:
                self._reset_envs(done_ids)
            log = {}
            if self.ep_stats["n"] >= 64:
                n = self.ep_stats["n"]
                log = {"/ep/frac_A_correct_stop": self.ep_stats["A"] / n, "/ep/frac_B_false_stop": self.ep_stats["B"] / n,
                       "/ep/frac_C_timeout": self.ep_stats["C"] / n, "/ep/len_mean": self.ep_stats["len_sum"] / n,
                       "/reset/attempts_per_reset": self.n_reset_attempts / max(self.n_resets, 1), "/reset/tries_max": float(self.reset_tries.max()),
                       "/wall/steps_per_s": self.total_steps / max(time.perf_counter() - self.t_wall0, 1e-9)}
                self.ep_stats = {"A": 0, "B": 0, "C": 0, "len_sum": 0, "n": 0}
            obs = self.get_observations()
            rew = torch.as_tensor(rew_np, dtype=torch.float32, device=dev)
            dones = torch.as_tensor(done_np, device=dev).to(torch.long)
            return obs, rew, dones, {"time_outs": time_outs, "log": log}

    def save_starts(self, path):
        """The accepted start states of every reset so far, in start_state.npz's dtypes (float32 vf/range/clearance/left_q), for the
        scene-disjointness test (PHASE_B §1.2)."""
        d = {k: np.concatenate(v, 0) for k, v in self.starts.items() if v}
        Path(path).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(path, **d)
        return {k: v.shape for k, v in d.items()}

    def close(self):
        if self._ep_log is not None:
            self._ep_log.close()
        self.env.close()
