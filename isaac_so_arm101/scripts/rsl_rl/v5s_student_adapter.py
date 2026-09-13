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
from isaac_so_arm101.perception import fk as _pfk, geometry as _pgeo, labels as _plabels, occluders, occluders_isaac, synthetic as _psynth  # noqa: E402

T_NONE, T_RANGE = 0.10, 0.90          # p4_phase_c D2c; pinned here to avoid importing torch-heavy code twice
RANGE_NORM_M = 2.0
FRUSTUM_DEG = 52.640
STUDENT_CKPT = str(ROOT / "p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt")
#: AP-1c: the STEP46 retrain, adopted for AP work only (switch AND gate). sim-v1 keeps STUDENT_CKPT.
STUDENT_CKPT_RETRAINED = str(ROOT / "p3_results/ap0/student_retrain/phasec_seed20260901/phaseC_seed20260901_selected.pt")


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
        # AP-0 occluders (opt-in through add_render_scene(occluder=...); None = the frozen sim-v1 scene, untouched)
        self._ap0 = getattr(cfg, "ap0_occluder", None)
        if self._ap0 is not None:
            self._leaf_k = int(getattr(cfg, "ap0_leaf_k", 6))
            self._leaf_place = str(getattr(cfg, "ap0_leaf_place", "spec"))
            self._leaf_band = tuple(getattr(cfg, "ap0_leaf_band", RAY_BANDS["legacy"]))
            # STAGE-0 item 1/5: "pool" = the LEFT arm's start pose is drawn at every reset from the
            # ground-clear pool over the 0.9 envelope (the same sampler the exogenous terms use), teleported,
            # and THEN the leaf is planted on that camera's ray -- one reset, one scene identity. "cfg" = the
            # regime's start pose (home / trained), today's path, byte for byte.
            self._start_pose = str(getattr(cfg, "ap0_start_pose", "cfg"))
            if self._start_pose == "pool":
                from isaac_so_arm101.training.mdp.dual_piper_left_exogenous_action import (
                    ANCHOR_MIN_LINK_Z, sample_ground_clear_anchors)
                plain = sample_ground_clear_anchors(LEFT_POOL_N, seed=int(cfg.seed or 0) + 4244)
                # the mask must accept every pose the frozen sampler produced, or the two have diverged
                assert bool(ground_clear_mask(plain, ANCHOR_MIN_LINK_Z).all()), \
                    "ground_clear_mask disagrees with sample_ground_clear_anchors"
                self._left_pool = torch.as_tensor(plain, dtype=torch.float32, device=self.device)
                self._pool_by_draw = {DRAW_PLAIN: plain}
                #: set by the harness before a reset: which pool each env draws from (STAGE-0b item B)
                self.ap0_draw_type = np.zeros(self.num_envs, dtype=np.int64)
                self._pool_seed = int(cfg.seed or 0)
                self._pose_rng = [np.random.default_rng(np.random.SeedSequence([int(cfg.seed or 0), 4244, i])) for i in range(self.num_envs)]
                self.ap0_left_start_q = np.full((self.num_envs, 6), np.nan)
                self._start_range = tuple(getattr(cfg, "ap0_start_range", (0.15, 0.80)))
                self.ap0_left_pool_draws = np.zeros(self.num_envs, dtype=np.int64)   # draws spent per env at the last reset
            self._leaves = occluders_isaac.LeafPrims(self.sim.stage, self.num_envs, occluders.LEAF_K_MAX, fabric=bool(self.sim.cfg.use_fabric)) if self._ap0 == "leaf" else None
            self._occ_rng = [np.random.default_rng(np.random.SeedSequence([int(cfg.seed or 0), 4243, i])) for i in range(self.num_envs)]
            self._lids = [self.scene["robot"].joint_names.index(f"left_joint{i}") for i in range(1, 7)]
            self.ap0_discs_w = [() for _ in range(self.num_envs)]          # placed leaves, WORLD frame (diagnostics / analytic vf)
            self.ap0_leaf_ray_ok = [None] * self.num_envs                  # leaf_place="ray": did disc 0 find a PARTIAL plan at reset
            self.ap0_leaf_ray_vf = np.full(self.num_envs, np.nan)      # and the vf it was ACCEPTED at (the start distribution, item 3)
            self.ap0_sphere_w = np.full((self.num_envs, 4), np.nan)         # placed sphere: centre xyz + radius, WORLD frame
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
        super()._reset_idx(env_ids)
        if self._ap0 is not None and getattr(self, "_start_pose", "cfg") == "pool":
            self._teleport_left_from_pool(env_ids)
        self._sync_target_marker()
        if self._ap0 is not None:
            self._place_occluders(env_ids)

    def build_wall_pools(self, osc_lo, osc_hi) -> dict:
        """STAGE-0b item B: build the wall-adjacent pools. The OSC box is only known after the harness
        has intersected the command envelope with the realised one, which happens AFTER construction --
        so this is called by the harness, once, before the stratified resets. Idempotent."""
        from isaac_so_arm101.training.mdp.dual_piper_left_exogenous_action import ANCHOR_MIN_LINK_Z
        from isaac_so_arm101.bridge import training_envelope
        if DRAW_2J in self._pool_by_draw:
            return {k: len(v) for k, v in self._pool_by_draw.items()}
        envp = training_envelope("left")
        lo = np.asarray(osc_lo, dtype=np.float64); hi = np.asarray(osc_hi, dtype=np.float64)
        for dt, nj in ((DRAW_2J, 2), (DRAW_3J, 3)):
            self._pool_by_draw[dt] = wall_adjacent_pool(
                LEFT_POOL_N // 4, self._pool_seed + 4245 + nj, nj, lo, hi,
                envp.soft_lo, envp.soft_hi, ANCHOR_MIN_LINK_Z)
        return {k: len(v) for k, v in self._pool_by_draw.items()}

    def _teleport_left_from_pool(self, env_ids):
        """One pool posture per env (its own stream, 4244, separate from the leaf stream 4243 so the leaf
        draw count is untouched), written as the joint STATE with zero velocity -- the same write the
        right-arm anchor uses."""
        ids = [int(i) for i in (env_ids.tolist() if torch.is_tensor(env_ids) else env_ids)]
        robot = self.scene["robot"]
        # The pool is uniform over the ground-clear 0.9 envelope, which points the wrist camera ANYWHERE:
        # measured 2026-09-09, only ~6 % of draws had the target inside the 52.64 deg cone (acceptance per
        # draw 0.067, HANDOFF_STEP63 s13). So the draw is CONDITIONED, by FK alone (no render), on the
        # target being in the cone and in the executor's range band -- the start distribution is then
        # "uniform over pool poses that see the target", which is the meaningful AP problem item 4 asks
        # for. The full validity rules still run in the harness afterwards.
        tw = self._target_w(env_ids)
        Kl = _plabels.default_intrinsics(); r_lo, r_hi = self._start_range
        rp = robot.data.root_pos_w[env_ids].double().cpu().numpy(); rq = robot.data.root_quat_w[env_ids].double().cpu().numpy()
        qs = np.zeros((len(ids), 6))
        for j, n in enumerate(ids):
            T_root = np.eye(4); T_root[:3, :3] = _pgeo.quat_wxyz_to_matrix(rq[j]); T_root[:3, 3] = rp[j]
            T_rb = T_root @ np.block([[np.eye(3), LEFT_BASE_XYZ[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            pool = self._pool_by_draw.get(int(self.ap0_draw_type[n]), self._pool_by_draw[DRAW_PLAIN])
            rng = self._pose_rng[n]; q = pool[int(rng.integers(0, pool.shape[0]))]; draws = 1
            for _ in range(LEFT_POOL_MAX_DRAWS - 1):
                T = T_rb @ _pfk.left_base_to_link6(q) @ _pgeo.T_link6_optical()
                p_cam = _pgeo.transform_point(_pgeo.invert_transform(T), tw[j])
                r = float(np.linalg.norm(p_cam))
                if _plabels.in_frustum(p_cam, Kl) and r_lo <= r <= r_hi:
                    break
                q = pool[int(rng.integers(0, pool.shape[0]))]; draws += 1
            qs[j] = q; self.ap0_left_pool_draws[n] = draws
        qt = torch.as_tensor(qs, dtype=torch.float32, device=self.device)
        eid = torch.as_tensor(ids, device=self.device)
        robot.write_joint_state_to_sim(qt, torch.zeros_like(qt), joint_ids=self._lids, env_ids=eid)
        self.ap0_left_start_q[ids] = qs

    # ---- AP-0: occluders placed at RESET around the episode's target (fixed in the world for the episode)
    def _target_w(self, env_ids):
        robot = self.scene["robot"]; command = self.command_manager.get_command("right_ee_pose")
        pos_w, _ = combine_frame_transforms(robot.data.root_pos_w[env_ids], robot.data.root_quat_w[env_ids], command[env_ids, :3], command[env_ids, 3:7])
        return pos_w.double().cpu().numpy()

    def _camera_T_w_at_reset(self, env_ids):
        """FK camera pose from the joint state the reset just wrote. `body_pos_w` is STALE before the first
        sim.step (2026-08-14 trap), so the pose is composed: root ⊕ left base ⊕ FK(q) ⊕ T_link6_optical."""
        robot = self.scene["robot"]
        q = robot.data.joint_pos[env_ids][:, self._lids].double().cpu().numpy()
        rp = robot.data.root_pos_w[env_ids].double().cpu().numpy(); rq = robot.data.root_quat_w[env_ids].double().cpu().numpy()
        out = []
        for i in range(len(q)):
            T_root = np.eye(4); T_root[:3, :3] = _pgeo.quat_wxyz_to_matrix(rq[i]); T_root[:3, 3] = rp[i]
            T_base = np.eye(4); T_base[:3, 3] = LEFT_BASE_XYZ
            out.append(T_root @ T_base @ _pfk.left_base_to_link6(q[i]) @ _pgeo.T_link6_optical())
        return out

    def _place_occluders(self, env_ids):
        ids = [int(i) for i in (env_ids.tolist() if torch.is_tensor(env_ids) else env_ids)]
        tw = self._target_w(env_ids)
        if self._ap0 == "leaf":
            ray = self._leaf_place == "ray"
            Ts = self._camera_T_w_at_reset(env_ids) if ray else None
            Kl = _plabels.default_intrinsics() if ray else None
            HWl = (_plabels.IMAGE_HEIGHT, _plabels.IMAGE_WIDTH)
            for j, n in enumerate(ids):
                discs = occluders.sample_leaf_discs(self._occ_rng[n], tw[j], occluders.LEAF_K_MAX)[: self._leaf_k]
                if ray:
                    # DISC 0 ONLY is re-placed, on the reset camera's ray, keeping its SPEC radius; discs
                    # 1..K-1 are the spec draw untouched. Frozen in the world with the rest for the episode.
                    p_cam = _pgeo.transform_point(_pgeo.invert_transform(Ts[j]), tw[j])
                    plan = (plan_leaf_on_ray(self._occ_rng[n], p_cam, discs[0].radius_m, Kl, HWl,
                                             self._leaf_band[0], self._leaf_band[1])
                            if _plabels.in_frustum(p_cam, Kl) else None)
                    self.ap0_leaf_ray_ok[n] = plan is not None
                    self.ap0_leaf_ray_vf[n] = np.nan if plan is None else plan[2]
                    if plan is not None:
                        c_w = _pgeo.transform_point(Ts[j], plan[0])
                        n_w = Ts[j][:3, :3] @ plan[1]
                        discs = (occluders.LeafDisc(centre=c_w, normal=n_w, radius_m=discs[0].radius_m),) + tuple(discs[1:])
                self.ap0_discs_w[n] = discs; self._leaves.place(n, discs)
        elif self._ap0 == "sphere":
            # the pilot's occluder, planned on the RESET camera's ray to the target and then FROZEN in the world
            Ts = self._camera_T_w_at_reset(env_ids); sph: RigidObject = self.scene["ap0_sphere"]
            K = _plabels.default_intrinsics(); HW = (_plabels.IMAGE_HEIGHT, _plabels.IMAGE_WIDTH)
            pose = torch.zeros((len(ids), 7), dtype=torch.float32); pose[:, 3] = 1.0
            for j, n in enumerate(ids):
                p_cam = _pgeo.transform_point(_pgeo.invert_transform(Ts[j]), tw[j])
                plan = (occluders.plan_ray_sphere_partial(self._occ_rng[n], p_cam, K, HW, _plabels.TAU_LO, _plabels.TAU_HI, radius_m=AP0_SPHERE_RADIUS)
                        if _plabels.in_frustum(p_cam, K) else None)
                if plan is None:
                    pose[j, :3] = torch.tensor(occluders_isaac.PARK_POS); self.ap0_sphere_w[n] = np.nan
                else:
                    c_w = _pgeo.transform_point(Ts[j], plan.sphere_in_camera(p_cam).centre_cam)
                    pose[j, :3] = torch.tensor(c_w, dtype=torch.float32); self.ap0_sphere_w[n] = [*c_w, AP0_SPHERE_RADIUS]
            sph.write_root_pose_to_sim(pose.to(sph.device), env_ids=env_ids)


#: STAGE-0 item 1 (operator, 2026-09-09): the ray placement's visible-fraction bands, HALF-OPEN
#: [lo, hi). `train` is the Stage-0 training distribution; `stress` is an evaluation-only
#: distribution that is KEPT, not discarded; `legacy` is the label's own PARTIAL band, which is what
#: the planner used before the bands existed and is retained only to reproduce STEP62's cells.
#: The two named distributions are NEVER pooled -- see `add_render_scene`'s `leaf_place` note.
RAY_BANDS: dict[str, tuple[float, float]] = {
    "train": (0.20, 0.90),
    "stress": (0.10, 0.20),
    "legacy": (_plabels.TAU_LO, _plabels.TAU_HI),
}


def plan_leaf_on_ray(rng, p_cam, radius_m, K, image_size, tau_lo=_plabels.TAU_LO, tau_hi=_plabels.TAU_HI, tries: int = 40):
    """ONE disc planted on the camera->target ray, FACING the camera, in the CAMERA frame.

    The draw mirrors `occluders.plan_ray_sphere_partial` -- z fraction U(0.45, 0.80) of the target's
    depth, lateral offset U(-1.6, 1.6) r along camera x or y, up to `tries` rejections -- with two
    differences: acceptance runs the LEAF evaluator (`occluders.leaf_visible_fraction`, the label's own
    rule) rather than the sphere's, and the radius is the SPEC draw's, not a fresh one. Returns
    (centre_cam, normal_cam, vf_achieved) or None if no draw landed in [tau_lo, tau_hi).

    NOT the pilot sphere. That one is re-planted on the render pose's ray in EVERY frame, which is why
    the pilot's vf has no viewpoint derivative (STEP30 section 3). This is planted once, at reset, and
    then frozen in the world like every other leaf -- only the STARTING configuration is chosen, so
    d(vf)/d(camera pose) is nonzero and the viewpoint can still drive out from behind it.
    """
    p = np.asarray(p_cam, dtype=np.float64)
    tgt = _psynth.Sphere(p, _plabels.TARGET_RADIUS_M)
    z_frac = float(rng.uniform(0.45, 0.80))
    for _ in range(int(tries)):
        off = float(rng.uniform(-1.6, 1.6) * radius_m)
        axis = 0 if rng.random() < 0.5 else 1
        centre = p * z_frac
        centre[axis] += off
        nrm = -centre / max(float(np.linalg.norm(centre)), 1e-12)      # face the camera (at the origin)
        disc = occluders.LeafDisc(centre=centre, normal=nrm, radius_m=float(radius_m))
        vf = occluders.leaf_visible_fraction(tgt, (disc,), K, image_size)[0]
        # HALF-OPEN [lo, hi): vf == hi is not in the band. At the training band's hi = 0.90 that
        # matters -- 0.90 IS the CLEAR threshold (`--exit-vf`), so a closed interval would accept a
        # start that is already solved.
        if tau_lo <= vf < tau_hi:
            return centre, nrm, float(vf)
    return None


def _left_base_xyz():
    import xml.etree.ElementTree as ET
    for j in ET.parse(_pfk._URDF_PATH).getroot().findall("joint"):
        if j.get("name") == "left_base_joint":
            return np.array([float(x) for x in j.find("origin").get("xyz").split()])
    raise RuntimeError("left_base_joint not in the URDF")


LEFT_BASE_XYZ = _left_base_xyz()
LEFT_POOL_N = 16384              # STAGE-0: the left start-pose pool (== the exogenous terms' anchor_pool_size)
LEFT_POOL_MAX_DRAWS = 64         # per env per reset; at ~6 % in-cone per draw, P(all miss) ~ 2 % -> the harness re-resets
#: STAGE-0b item B: the plain pool cannot produce blocked terrain -- measured offline, 0 of 156 in-cone
#: poses below exec_frac 0.7 and a minimum of 0.81, because the wall projection only blocks a direction
#: when a joint sits within `--wall-margin` of its OSC bound and a uniform envelope draw rarely does.
#: A WALL-ADJACENT draw does: pushing 2 joints to within 0.03 rad of a bound gives 21 % below 0.7 and
#: 62 % in [0.7, 0.9); 3 joints gives 70 % below 0.7. Both keep the ground-clear guarantee via
#: `ground_clear_mask`, which is asserted to accept every pose the frozen sampler itself returns.
WALL_ADJACENT_DELTA_RAD = 0.03
DRAW_PLAIN, DRAW_2J, DRAW_3J = 0, 1, 2


def ground_clear_mask(q: np.ndarray, min_z: float) -> np.ndarray:
    """(n,) bool: does every left link origin sit at or above `min_z`? The SAME chain and rule as
    `dual_piper_left_exogenous_action.sample_ground_clear_anchors`, applied to arbitrary postures
    rather than to its own uniform draw. Cross-checked at construction against that function's output:
    every pose it returns must pass here, so the two cannot silently diverge."""
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    joints = _pfk.load_left_arm_joints()
    T = np.broadcast_to(np.eye(4), (q.shape[0], 4, 4)).copy()
    z_min = np.full(q.shape[0], np.inf)
    for i, j in enumerate(joints):
        fixed = np.eye(4); fixed[:3, :3] = _pgeo.rpy_to_matrix(j.rpy); fixed[:3, 3] = j.xyz
        T = T @ fixed
        axis = np.asarray(j.axis, dtype=np.float64); axis = axis / np.linalg.norm(axis)
        Kx = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        th = q[:, i][:, None, None]
        rot = np.broadcast_to(np.eye(4), (q.shape[0], 4, 4)).copy()
        rot[:, :3, :3] = np.eye(3) + np.sin(th) * Kx + (1.0 - np.cos(th)) * (Kx @ Kx)
        T = T @ rot
        z_min = np.minimum(z_min, T[:, 2, 3])
    return z_min >= min_z


def wall_adjacent_pool(n: int, seed: int, n_joints: int, lo: np.ndarray, hi: np.ndarray,
                       env_lo: np.ndarray, env_hi: np.ndarray, min_z: float,
                       delta: float = WALL_ADJACENT_DELTA_RAD, oversample: int = 6) -> np.ndarray:
    """`n` ground-clear postures with `n_joints` joints pushed to within `delta` of an OSC bound."""
    rng = np.random.default_rng(seed)
    m = n * oversample
    q = env_lo + rng.uniform(size=(m, 6)) * (env_hi - env_lo)
    for r in range(m):
        for jj in rng.choice(6, size=n_joints, replace=False):
            q[r, jj] = (lo[jj] + rng.uniform(0, delta)) if rng.random() < 0.5 else (hi[jj] - rng.uniform(0, delta))
    q = np.clip(q, env_lo, env_hi)
    keep = q[ground_clear_mask(q, min_z)]
    if len(keep) < n:
        raise RuntimeError(f"only {len(keep)}/{n} ground-clear wall-adjacent anchors; raise oversample")
    return keep[:n]
AP0_SPHERE_RADIUS = 0.045          # == p3_isaac_batched.OCC_RADIUS: a spawned sphere cannot be rescaled at run time


def add_render_scene(cfg, env_spacing: float | None = None, occluder: str | None = None, leaf_k: int = 6,
                     leaf_place: str = "spec", leaf_band: tuple[float, float] | None = None,
                     start_pose: str = "cfg", start_range: tuple[float, float] = (0.15, 0.80),
                     osc_limits: tuple | None = None) -> float:
    """Camera + marker + AA off + rerender on reset; returns the solved focal length.

    `occluder` (AP-0, opt-in; None = the frozen sim-v1 scene, byte-for-byte the same code path):
      "leaf"   -- LEAF_K_MAX leaf prims per env (`occluders_isaac`), the first `leaf_k` placed at every
                  reset around the episode's target by `occluders.sample_leaf_discs` (ONE implementation
                  with the P3 generator), fixed in the world for the episode;
      "sphere" -- the pilot's sphere, planned on the reset camera's ray (`plan_ray_sphere_partial`) and
                  frozen in the world for the episode. Kinematic, no collider, physics-neutral.

    `leaf_place` ("spec" = the frozen AP-0 draw, the default and the byte-identical path; "ray" =
    disc 0 is re-placed on the RESET camera's ray by `plan_leaf_on_ray` so the target starts PARTIAL
    by construction, discs 1..K-1 unchanged). "ray" is a DEMONSTRATION placement: the offline
    reconstructions (`ap3_map.py`, `aggregate_ap31_cue.py`) regenerate leaves from the RNG stream
    assuming "spec" and will NOT reproduce a "ray" cell.
    """
    if env_spacing is not None:
        cfg.scene.env_spacing = env_spacing
    if occluder == "leaf":
        occluders_isaac.install_leaf_assets(cfg.scene, occluders.LEAF_K_MAX)
    elif occluder == "sphere":
        from isaaclab.assets import RigidObjectCfg
        cfg.scene.ap0_sphere = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/AP0Sphere",
            spawn=sim_utils.SphereCfg(radius=AP0_SPHERE_RADIUS, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=occluders.LEAF_COLOR, metallic=0.0, roughness=0.9),
                                      rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True), mass_props=sim_utils.MassPropertiesCfg(mass=1e-4)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=occluders_isaac.PARK_POS))
    elif occluder is not None:
        raise ValueError(f"occluder must be None, 'leaf' or 'sphere', got {occluder!r}")
    if leaf_place not in ("spec", "ray"):
        raise ValueError(f"leaf_place must be 'spec' or 'ray', got {leaf_place!r}")
    if leaf_place == "ray" and leaf_band is None:
        raise ValueError("leaf_place='ray' requires an explicit leaf_band -- STAGE-0 item 1: the training "
                         "path must not silently inherit the legacy [0.10, 0.90]. Use RAY_BANDS['train'] "
                         "(0.20, 0.90), RAY_BANDS['stress'] (0.10, 0.20), or RAY_BANDS['legacy'].")
    band = tuple(leaf_band) if leaf_band is not None else RAY_BANDS["legacy"]
    if not (0.0 <= band[0] < band[1] <= 1.0):
        raise ValueError(f"leaf_band must satisfy 0 <= lo < hi <= 1, got {band}")
    cfg.ap0_occluder = occluder; cfg.ap0_leaf_k = int(leaf_k); cfg.ap0_leaf_place = str(leaf_place)
    if start_pose not in ("cfg", "pool"):
        raise ValueError(f"start_pose must be 'cfg' or 'pool', got {start_pose!r}")
    cfg.ap0_leaf_band = band; cfg.ap0_start_pose = str(start_pose); cfg.ap0_start_range = tuple(start_range)
    cfg.ap0_osc_lo = None if osc_limits is None else list(osc_limits[0])
    cfg.ap0_osc_hi = None if osc_limits is None else list(osc_limits[1])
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
def student_predict(net, pc, rgb_u8, depth, K, mask_aware: bool = False):
    """EXACTLY `p4_smoke_p2.Data.batch` + `Net.forward` + `backproject_t` on live tensors.

    `mask_aware` is D1d: the `valid` mask handed to the DEPTH REDUCTION is intersected with the
    detected target's own pixels, so a leaf or a link inside the 1 px disk cannot supply the depth.
    The network input is unchanged, so `u`, `v` and `c_hat` are bit-identical either way -- only the
    range moves. False is the sim-v1 path.
    """
    rgb = rgb_u8.float() / 255.0
    d = depth.float()
    valid = torch.isfinite(d) & (d > 0.01) & (d < 20.0)
    d = torch.where(valid, d, torch.zeros_like(d))
    dn = ((d.clamp(0.10, 2.00) - 0.10) / 1.90) * valid
    x = torch.cat([rgb.permute(0, 3, 1, 2), dn[:, None], valid.float()[:, None]], 1)
    if mask_aware:
        import ap1_common as _C
        vred = (valid & _C.red_mask_t(rgb_u8, depth)).float()
        o = net.head(net.bb(x), d, vred, K)
    else:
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


N_SECTOR = 8


def vf_hat_observables(rgb_u8, depth, point_cam, K, opt_quat):
    """STEP52 (b)+(g): the deployment-side observables of "how much of the target do I see, and from
    which way is it blocked", computed from the CLAIM alone -- no privileged geometry enters.

    * `n_red` -- the D1d red-mask pixel count (`ap1_common.red_mask_t`, the batched
      `detect_red_blob(strict=False)` rule);
    * `n_fp_hat` -- the LABEL rule's own footprint count for a target sphere at the CLAIMED point:
      `vf_perenv` with no occluders at the live intrinsics, so `vf_hat = n_red / n_fp_hat` carries the
      same pixel quantisation as the label's `visible_fraction` (one pixel of a 28 px footprint is
      0.036 of vf_hat);
    * `occ_sector` -- of the pixels whose ray meets that claimed sphere, those whose DEPTH BUFFER is
      nearer than the sphere's own surface by more than the label's tolerance, histogrammed into
      `N_SECTOR` sectors of the OSC's (rt, up) tangent basis at the CLAIMED ray, projected into the
      image (an image offset (du, dv) is the tangent-plane vector (du/fx, dv/fy)).

    Returns n_red (N,), n_fp_hat (N,), occ_sector (N, N_SECTOR), occ_n (N,). All diagnostics.
    """
    import ap1_common as _C
    dev = depth.device
    N, H, W = depth.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    n_red = _C.red_mask_t(rgb_u8, depth).flatten(1).sum(1)
    zc = torch.zeros(N, 1, 3, dtype=torch.float64, device=dev)
    zn = zc.clone(); zn[..., 2] = 1.0
    zr = torch.zeros(N, 1, dtype=torch.float64, device=dev)
    n_fp = _C.vf_perenv(point_cam.double(), zc, zn, zr, (fx, fy, cx, cy, W, H, _C.PAD), dtype=torch.float32)[2]

    c = point_cam.float()
    dx = ((torch.arange(W, device=dev, dtype=torch.float32) + 0.5 - cx) / fx)[None, None, :]
    dy = ((torch.arange(H, device=dev, dtype=torch.float32) + 0.5 - cy) / fy)[None, :, None]
    dd = dx * dx + dy * dy + 1.0
    dcp = dx * c[:, 0, None, None] + dy * c[:, 1, None, None] + c[:, 2, None, None]
    cc = (c * c).sum(1) - _C.R_T * _C.R_T
    disc = dcp * dcp - dd * cc[:, None, None]
    t = (dcp - torch.sqrt(disc.clamp(min=0.0))) / dd
    hit = (disc > 0.0) & (t > 0.0)
    d = depth.float()
    occ = hit & torch.isfinite(d) & (d > 0.0) & ((t - d) > _C.TOL)

    from isaaclab.utils.math import matrix_from_quat
    Rc = matrix_from_quat(opt_quat).float()                                  # camera -> world
    fh_c = c / c.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    fh_w = torch.einsum("bij,bj->bi", Rc, fh_c)
    rt_w, up_w = _C.tangent_basis(fh_w.double())
    rt_c = torch.einsum("bji,bj->bi", Rc, rt_w.float()); up_c = torch.einsum("bji,bj->bi", Rc, up_w.float())
    ox = dx - (c[:, 0] / c[:, 2].clamp(min=1e-9))[:, None, None]             # offset from the claimed keypoint,
    oy = dy - (c[:, 1] / c[:, 2].clamp(min=1e-9))[:, None, None]             # in normalised image coordinates
    a = ox * rt_c[:, 0, None, None] + oy * rt_c[:, 1, None, None]
    b = ox * up_c[:, 0, None, None] + oy * up_c[:, 1, None, None]
    sec = torch.floor((torch.atan2(b, a) % (2 * math.pi)) / (2 * math.pi / N_SECTOR)).long().clamp(0, N_SECTOR - 1)
    hist = torch.zeros(N, N_SECTOR, dtype=torch.float32, device=dev)
    hist.scatter_add_(1, sec.reshape(N, -1), occ.reshape(N, -1).float())
    return n_red, n_fp, hist, occ.flatten(1).sum(1)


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
    #: D1d (AP-1c, STEP48 A1): intersect the depth-reduction disk with `detect_red_blob`'s mask.
    #: False is the sim-v1 path, byte for byte.
    mask_aware: bool = False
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
    #: STEP52 (b)+(g): log, per frame, the three observables a deployment stop could read --
    #: `n_red` (the D1d red-mask pixel count), `n_fp_hat` (the label rule's footprint count at the
    #: CLAIMED point, so vf_hat = n_red / n_fp_hat), and the 8-sector histogram of depth-buffer
    #: pixels inside the claimed footprint that are nearer than the claimed surface. Diagnostics
    #: only -- nothing here reaches b_out or r_out, and the policy path is untouched.
    vf_hat_diag: bool = False
    #: AP-3.1 item 2: the vf_hat DENOMINATOR is tracked from a point frozen at RECOVER entry instead of
    #: recomputed at the live claim each step. At entry the base-frame point of the last trusted claim is
    #: frozen (latched point > current claim > the box-centre PRIOR, in that order) together with its
    #: footprint n_fp_entry and range r_entry; thereafter
    #:     n_fp(t) = n_fp_entry * (r_entry / r_FK(t))^2,   r_FK(t) = |entry point - camera(t)| by FK.
    #: This removes the CLAIM noise from the denominator (the defect) while tracking the GEOMETRY (which
    #: is known). A frozen SCALAR would instead mis-read vf_hat by +10.8 % at 0.95 r0 and -17.4 % at
    #: 1.10 r0 -- larger than the bias below -- and would fight a trained a3, which parks the range at
    #: exactly those band edges. False = the STEP52/53 path, byte for byte.
    vf_hat_tracked: bool = False
    #: AP-3.1 item 2: one multiplicative bias on n_red/n_fp, fitted OUT-OF-SAMPLE on the STEP53 (b)
    #: CLEAR population and reported. 1.0 = no correction.
    vf_hat_bias: float = 1.0
    #: AP-3.2 (b): how the tracked denominator follows the frozen point. 'scalar' = STEP55's
    #: n_fp_entry (r_entry / r_FK)^2 (float-exact, and the wrong model: STEP55 §6.1); 'perenv' = vf_perenv
    #: RECOMPUTED each frame at the point's FK re-projection, border clipping included -- pose and clipping,
    #: not range, drive the footprint under a hold (corr with n_red 0.74-0.77 live vs 0.02-0.35 scalar).
    vf_hat_law: str = "scalar"
    cam: dict = field(default_factory=dict)


SPECS = {
    "student": AdapterSpec("student"),
    "student-border": AdapterSpec("student-border", live_border_px=20.0),          # B0
    "student-gate": AdapterSpec("student-gate", live_border_px=20.0, claim_border_px=20.0, claim_fk_mask=True),   # Phase 1b (STEP40)
    "student-gate-base": AdapterSpec("student-gate-base", live_border_px=20.0, claim_border_px=20.0, claim_fk_mask=True, latch_mode="base"),  # V3.1 (l)
    "student-gap-bridge": AdapterSpec("student-gap-bridge", bridge=True, gap_start=300, gap_len=60),
    "student-gap-prior": AdapterSpec("student-gap-prior", bridge=False, gap_start=300, gap_len=60),
    # AP-1c: the retrained student, with and without D1d, on the Phase 1b gate + base-frame latch
    "student-gate-base-r": AdapterSpec("student-gate-base-r", live_border_px=20.0, claim_border_px=20.0,
                                       claim_fk_mask=True, latch_mode="base", student_ckpt=STUDENT_CKPT_RETRAINED),
    "student-gate-base-rd1d": AdapterSpec("student-gate-base-rd1d", live_border_px=20.0, claim_border_px=20.0,
                                          claim_fk_mask=True, latch_mode="base", student_ckpt=STUDENT_CKPT_RETRAINED,
                                          mask_aware=True),
    # STEP52 (b)+(g): the adopted spec with the vf_hat / occluder-direction logging on. ONE axis.
    "student-gate-base-rd1d-diag": AdapterSpec("student-gate-base-rd1d-diag", live_border_px=20.0, claim_border_px=20.0,
                                               claim_fk_mask=True, latch_mode="base", student_ckpt=STUDENT_CKPT_RETRAINED,
                                               mask_aware=True, vf_hat_diag=True),
    # AP-3.1 item 2: the SAME spec with the tracked vf_hat denominator and the out-of-sample bias.
    # ONE axis against `student-gate-base-rd1d-diag`. bias 0.9899 = median(true_vf / vf_hat) over the
    # 337,316 CLEAR+LIVE frames of the nine STEP53 (b) cells (p3_results/ap31/vf_hat_bias.json).
    "student-gate-base-rd1d-diag-tracked": AdapterSpec("student-gate-base-rd1d-diag-tracked",
                                               live_border_px=20.0, claim_border_px=20.0,
                                               claim_fk_mask=True, latch_mode="base", student_ckpt=STUDENT_CKPT_RETRAINED,
                                               mask_aware=True, vf_hat_diag=True,
                                               vf_hat_tracked=True, vf_hat_bias=0.9899),
    # AP-3.2 arm 3: the frozen point with the per-frame vf_perenv law (b). Arming as STEP55 (latched > claim > PRIOR).
    "student-gate-base-rd1d-diag-perenv": AdapterSpec("student-gate-base-rd1d-diag-perenv",
                                               live_border_px=20.0, claim_border_px=20.0,
                                               claim_fk_mask=True, latch_mode="base", student_ckpt=STUDENT_CKPT_RETRAINED,
                                               mask_aware=True, vf_hat_diag=True,
                                               vf_hat_tracked=True, vf_hat_bias=0.9899, vf_hat_law="perenv"),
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
        self.last_vf_hat = None                 # STEP52 (b): the stop signal, when spec.vf_hat_diag
        self.last_claim = None                  # AP-3.2 (c): this frame's CLAIM, for --stop-gate claim
        # latch state (Phase 1b): consecutive-claim counter, window of estimated points (root frame)
        self._claim_run = torch.zeros(N, dtype=torch.long, device=dev)
        self._win_pts = torch.zeros(self.spec.latch_n, N, 3, device=dev)
        self._win_r = torch.zeros(self.spec.latch_n, N, device=dev)
        self.latched = torch.zeros(N, dtype=torch.bool, device=dev)
        self.latch_step = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.latched_point_root = torch.zeros(N, 3, device=dev)
        # AP-3.1 item 2: the frozen entry point and its footprint/range (see AdapterSpec.vf_hat_tracked)
        self._entry_ok = torch.zeros(N, dtype=torch.bool, device=dev)
        self._entry_pt_root = torch.zeros(N, 3, device=dev)
        self._entry_nfp = torch.zeros(N, dtype=torch.float64, device=dev)
        self._entry_r = torch.zeros(N, dtype=torch.float64, device=dev)
        self._entry_src = torch.zeros(N, dtype=torch.int8, device=dev)     # 0 latched, 1 claim, 2 PRIOR
        self._gm = _fk_segments_np() if self.spec.claim_fk_mask else None
        env.v5s_student_adapter = self

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        # STAGE-0 item 12: the diagnostic history is cleared ONLY by a whole-adapter reset (env_ids is
        # None). It used to be cleared whenever `env_ids.numel() == self.num_envs` too, which is the
        # same thing at N > 1 by accident and NOT the same thing at N = 1: there a PER-ENV reset -- the
        # one the AP-2 stop issues for the envs that stopped -- wiped the entire log. Measured before
        # the fix, N = 1, stop at k = 194: `adapter.npz` carried 166 rows against the ap2 log's 360,
        # exactly 360 - 194, and the harness's own alignment check said `length FAIL` (STEP62 section 11).
        # `_acc` is not purely diagnostic -- `v5s_phase1b.py` reads `_acc["fk_clear"][-1]` and
        # `_acc["claim"][-1]` as live gate state -- so clearing it LESS often is safe in both callers.
        if env_ids is None:
            self._acc = {}
        self._have_point[idx] = False
        self._hold_steps[idx] = 0
        self._last_range[idx] = float("nan")
        self._step[idx] = 0
        self._claim_run[idx] = 0
        self.latched[idx] = False
        self.latch_step[idx] = -1
        self._entry_ok[idx] = False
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
        pr = student_predict(self.net, self.pc, rgb, dep, K, mask_aware=self.spec.mask_aware)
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
        # Phase A (A1/A4): the quantities the loop reads at the top of the NEXT decision, as attributes.
        # Pure stores -- nothing downstream reads them in the legacy path (no-op gate unaffected).
        self.last_b_out = b_out; self.last_r_out = r_out; self.last_src = src; self.last_c_hat = pr["c_hat"]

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
        self.last_claim = claim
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
        self._push("b_fed", b_out)      # STAGE-0 item 7: the bearing the policy WOULD read (RL_AP_OBS_SPEC_V0)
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
        if spec.vf_hat_diag:
            n_red, n_fp_hat, occ_sec, occ_n = vf_hat_observables(rgb, dep, pr["point_cam"], K, opt_quat)
            # vf_hat is defined on LIVE frames only (the (j') border rule); the range it is evaluated at is
            # THIS frame's estimate, not the last claimed one -- strictly more available than the deployment
            # rule the brief describes, and the difference is reported rather than assumed away.
            if spec.vf_hat_tracked:
                # AP-3.1 item 2. (a) ARM at RECOVER entry -- reset() clears _entry_ok, so this fires on the
                # first step of each RECOVER window; the frozen point is the last TRUSTED claim, in order
                # latched point > current claim > box-centre PRIOR (entry_src 0/1/2, logged so the false-stop
                # column can be split by range source: a PRIOR entry is the STEP38 15 mm-1.5 m regime).
                import ap1_common as _C
                origins_w = env.scene.env_origins
                arm = ~self._entry_ok
                if bool(arm.any()):
                    src_pt = torch.where(self.latched[:, None], self.latched_point_root,
                                         torch.where(claim[:, None], p_root, centre_w - origins_w))
                    esrc = torch.where(self.latched, torch.zeros_like(self._entry_src),
                                       torch.where(claim, torch.ones_like(self._entry_src),
                                                   torch.full_like(self._entry_src, 2)))
                    p_e_cam = reproject(opt_pos, opt_quat, src_pt + origins_w).double()
                    zc = torch.zeros(self.num_envs, 1, 3, dtype=torch.float64, device=self.device)
                    zn = zc.clone(); zn[..., 2] = 1.0
                    zr = torch.zeros(self.num_envs, 1, dtype=torch.float64, device=self.device)
                    fx, fy = float(K[0, 0]), float(K[1, 1]); cx, cy = float(K[0, 2]), float(K[1, 2])
                    Hh, Ww = int(dep.shape[-2]), int(dep.shape[-1])
                    nfp_e = _C.vf_perenv(p_e_cam, zc, zn, zr, (fx, fy, cx, cy, Ww, Hh, _C.PAD),
                                         dtype=torch.float32)[2].double()
                    self._entry_pt_root = torch.where(arm[:, None], src_pt, self._entry_pt_root)
                    self._entry_nfp = torch.where(arm, nfp_e, self._entry_nfp)
                    self._entry_r = torch.where(arm, p_e_cam.norm(dim=-1), self._entry_r)
                    self._entry_src = torch.where(arm, esrc, self._entry_src)
                    self._entry_ok = self._entry_ok | arm
                # (b) TRACK: the frozen point re-projected by FK gives the range; the footprint scales 1/r^2.
                p_fz_cam = reproject(opt_pos, opt_quat, self._entry_pt_root + origins_w).double()
                r_fk = p_fz_cam.norm(dim=-1)
                if spec.vf_hat_law == "perenv":
                    # AP-3.2 (b): the footprint the label rule would count for a sphere at the FROZEN point as
                    # seen from THIS frame's camera -- geometry (pose, border clipping) followed exactly.
                    zc2 = torch.zeros(self.num_envs, 1, 3, dtype=torch.float64, device=self.device)
                    zn2 = zc2.clone(); zn2[..., 2] = 1.0
                    zr2 = torch.zeros(self.num_envs, 1, dtype=torch.float64, device=self.device)
                    fx2, fy2 = float(K[0, 0]), float(K[1, 1]); cx2, cy2 = float(K[0, 2]), float(K[1, 2])
                    nfp_fz = _C.vf_perenv(p_fz_cam, zc2, zn2, zr2, (fx2, fy2, cx2, cy2, int(dep.shape[-1]), int(dep.shape[-2]), _C.PAD),
                                          dtype=torch.float32)[2].double()
                    n_fp_used = torch.where(self._entry_ok & (p_fz_cam[:, 2] > 1e-6), nfp_fz, n_fp_hat.double())
                else:
                    n_fp_used = torch.where(self._entry_ok & (r_fk > 1e-6),
                                            self._entry_nfp * (self._entry_r / r_fk.clamp(min=1e-6)) ** 2,
                                            n_fp_hat.double())
                vfh = torch.where(live & (n_fp_used > 0),
                                  spec.vf_hat_bias * n_red.double() / n_fp_used.clamp(min=1.0),
                                  torch.full_like(n_fp_used, float("nan")))
                self._push("n_fp_tracked", n_fp_used); self._push("r_fk", r_fk)
                self._push("entry_src", self._entry_src); self._push("entry_r", self._entry_r)
            else:
                vfh = torch.where(live & (n_fp_hat > 0), n_red.double() / n_fp_hat.clamp(min=1.0),
                                  torch.full_like(n_fp_hat, float("nan")))
            self.last_vf_hat = vfh
            self._push("n_red", n_red); self._push("n_fp_hat", n_fp_hat); self._push("vf_hat", vfh)
            self._push("occ_sector", occ_sec); self._push("occ_n", occ_n)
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
