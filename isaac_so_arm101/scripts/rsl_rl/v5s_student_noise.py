"""EVAL-SIDE student-perception injection for the v5-S searcher. READ-ONLY on the policy.

STEP26 established that v5-S was trained against a PRIVILEGED bearing: `target_bearing_cam`
reads the true commanded target, noiseless, same-step, never unavailable, and the 23-D
observation carries no staleness. This module replaces exactly two observation terms --
`target_bearing_cam` (3) and `target_range_norm` (1) -- with a student-shaped estimate, so
the frozen policy can be scored under the perception it would actually be handed.

NOTHING ELSE MOVES. Terms 1-3 and 6 are untouched, no cfg of the trained env is edited, no
weight is loaded differently, and the GATE ITSELF still reads the TRUE geometry
(`eval_v5s.run_condition` calls `mdp.camera_target_geometry` directly), so the metric cannot
be contaminated by the injection it is measuring.

THE NOISE MODEL, pinned from STEP23 section 2 (< 1.0 m, pooled bearing error by regime):

    regime               median deg   p95 deg
    CLEAR                    0.17        0.39
    PARTIAL                  0.54        2.10
    HIDDEN (in-frustum)      2.90       21.00

Distribution: **log-normal magnitude, uniform azimuth about the true bearing.** Two
parameters, two pinned quantiles, exactly determined -- for magnitude `A ~ LogNormal(mu, sd)`,
`median = exp(mu)` and `p95 = exp(mu + 1.645 sd)`, so

    mu = ln(median)                      sd = ln(p95 / median) / 1.6448536269514722

Log-normal is the minimal heavy-tailed choice that hits both quantiles with no free
parameter left over; it is right-skewed, so the p95/median ratio of 12.1 in the HIDDEN row
is reproduced by construction rather than by tuning. The perturbation rotates the true unit
bearing by `A` degrees about a uniformly random axis perpendicular to it, which is the
isotropic angular error the (median, p95) pair describes.

STATED LIMITATION, not hidden: the draw is **i.i.d. per step**. Real perception error is
correlated frame to frame, and an i.i.d. error at 30 Hz is heavily attenuated by the policy's
own low-pass behaviour. This injection is therefore the OPTIMISTIC end of the student-noise
question; a temporally correlated error of the same marginal distribution would be worse.

RNG DISCIPLINE. Every draw comes from this term's OWN generator, re-seeded on the full reset
that begins each condition. The gate is PAIRED -- static and moving must see the same
right-arm anchors, the same left-arm reset scales and now the same noise sequence -- and a
draw taken from the global torch stream would both break that pairing and shift every
subsequent sim draw away from the baseline rollout. Same reasoning as `BurstDropout`'s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import combine_frame_transforms, quat_mul, subtract_frame_transforms

from isaac_so_arm101.teacher_compat.dropout import BurstDropout
from isaac_so_arm101.training.mdp.dual_piper_teacher_obs import _optical_frame_world_pose

#: STEP23 section 2, < 1.0 m pooled. (median_deg, p95_deg) per synthesised regime.
BEARING_ERR_DEG = {
    "clear": (0.17, 0.39),
    "partial": (0.54, 2.10),
    "hidden": (2.90, 21.00),
}

#: The CAMERA's optical half-field (`perception/labels.HALF_FOV_DEG`), NOT the 55 deg
#: pointing cone the gate scores. Out-of-frustum is where a real student has no target in
#: the image at all, so its bearing is meaningless and the frame is a dropout.
FRUSTUM_HALF_FOV_DEG = 52.640

#: v5-R's correlated-dropout dwell times, `dual_piper_v5r_env_cfg.py:68-69`. Stationary
#: occluded fraction 45/(90+45) = 0.3333.
BURST_MEAN_VISIBLE_STEPS = 90.0
BURST_MEAN_OCCLUDED_STEPS = 45.0

RANGE_NORM_M = 2.0          # `dual_piper_v5s_obs.RANGE_NORM_M`, unchanged
_Z95 = 1.6448536269514722


def lognormal_params(median_deg: float, p95_deg: float) -> tuple[float, float]:
    """(mu, sd) of the log-normal whose median and 95th percentile are as given."""
    return math.log(median_deg), math.log(p95_deg / median_deg) / _Z95


@dataclass
class StudentNoiseCfg:
    """One variant. Every field is one axis; a variant sets the minimum number of them."""

    name: str = "none"
    #: Bearing error level while the estimate IS available. None = no perturbation.
    bearing_level: str | None = None
    #: Level used while burst-occluded when the burst does NOT cause a dropout (V4c).
    bearing_level_occluded: str | None = None
    bursts: bool = False
    burst_causes_dropout: bool = True
    dropout_out_of_frustum: bool = False
    #: "camera" freeze in the optical frame | "world" freeze a world point via TRUE poses
    #: | "none" keep emitting a live estimate.
    hold: str = "camera"
    #: "true" | "held" (last available) | "prior" (workspace-centre range, from FK)
    range_mode: str = "true"
    #: Steps of forced unavailability (V6's prior outage). 30 == 1.0 s at 30 Hz.
    prior_steps: int = 0
    #: Step index at which that outage OPENS, counted from reset. 0 = the cold start.
    #: STEP27 s5.3: at offset 0 the whole transient lands inside SETTLE_STEPS=90 and is
    #: discarded before measurement, so V6 could not see its own cost. Offset 120
    #: (= SETTLE_STEPS + 30) puts it inside the measured window.
    prior_offset: int = 0
    #: STEP30. Hand-eye ROTATION miscalibration, degrees, for the WORLD hold ONLY.
    #: The world hold is the only path that needs a camera pose in a fixed frame, and in
    #: deployment that pose is FK composed with a calibrated `T_link6_cam`. A hand-eye
    #: error is a CONSTANT rotation of the believed optical axes, not per-step noise, so
    #: it is drawn ONCE per env per episode at exactly this magnitude about a uniformly
    #: random axis. It does NOT touch the live bearing: a camera-frame measurement is
    #: unaffected by what the robot believes the camera's pose to be.
    handeye_err_deg: float = 0.0
    #: AR(1) temporally correlated perturbation instead of i.i.d. See `_perturb`.
    correlated: bool = False
    #: Correlation time in policy steps; phi = exp(-1/tau). 5 steps == 167 ms at 30 Hz.
    corr_tau_steps: float = 5.0
    seed: int = 0
    command_name: str = "right_ee_pose"
    cam: dict = field(default_factory=dict)


class StudentPerception(ManagerTermBase):
    """Stateful replacement for `target_bearing_cam`. Publishes range for the sibling term.

    Registers itself as `env.v5s_student_perception`; `student_range_norm` (declared AFTER
    this term in the group, exactly as the teacher's `estimate_staleness` is) reads the
    range this call already computed, so the two terms cannot disagree about which step's
    estimate they describe.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.spec: StudentNoiseCfg = cfg.params["spec"]
        N, dev = self.num_envs, self.device
        self._gen = torch.Generator(device=dev)
        self._burst = (
            BurstDropout(N, dev, mean_visible_steps=BURST_MEAN_VISIBLE_STEPS,
                         mean_occluded_steps=BURST_MEAN_OCCLUDED_STEPS,
                         seed=self.spec.seed + 7717)
            if self.spec.bursts else None
        )
        self._held_bearing_cam = torch.zeros(N, 3, device=dev)
        self._held_bearing_cam[:, 2] = 1.0
        self._held_point_w = torch.zeros(N, 3, device=dev)
        self._held_range = torch.full((N,), 0.5, device=dev)
        self._ever_available = torch.zeros(N, dtype=torch.bool, device=dev)
        # AR(1) latent state: `_ar_x` drives the magnitude in LOG space, `_ar_r` the axis.
        # Both are standard normal at stationarity, which is what preserves the marginals.
        self._ar_x = torch.zeros(N, device=dev)
        self._ar_r = torch.zeros(N, 3, device=dev)
        # Hand-eye miscalibration, as a unit quaternion (wxyz). Identity = perfect.
        self._he_quat = torch.zeros(N, 4, device=dev)
        self._he_quat[:, 0] = 1.0
        self._step = torch.zeros(N, dtype=torch.long, device=dev)
        # Step index of each env's FIRST available estimate, -1 = never. Diagnostic only.
        self._first_avail = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.output_range_norm = torch.zeros(N, 1, device=dev)
        # Diagnostics, read by the eval script after each condition.
        self.n_steps = 0
        self.sum_available = 0.0
        self.sum_applied_err_deg = 0.0
        self.sum_out_of_frustum = 0.0
        # Error accumulated over HELD steps only -- the direct mechanism readout for the
        # hold, which the all-step mean dilutes with the (available) live-estimate steps.
        self.sum_err_held = 0.0
        self.n_held = 0.0
        env.v5s_student_perception = self

    # -- the workspace-centre PRIOR point, in world, from the command sampling box -------
    def _prior_point_w(self, env) -> torch.Tensor:
        """Centre of the command sampling box, composed through the TRUE robot root.

        The teacher's estimator approximates this as `env.scene.env_origins + centre`
        (`dual_piper_teacher_obs.py:196-204`); composing through the root instead matches
        `camera_target_geometry`'s own composition of the true target exactly.
        """
        r = getattr(env.cfg.commands, self.spec.command_name).ranges
        centre_b = torch.tensor(
            [0.5 * (r.pos_x[0] + r.pos_x[1]),
             0.5 * (r.pos_y[0] + r.pos_y[1]),
             0.5 * (r.pos_z[0] + r.pos_z[1])], device=self.device
        ).expand(self.num_envs, 3)
        asset: Articulation = env.scene["robot"]
        return combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, centre_b)[0]

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        # Re-seed on the FULL reset that opens each condition, so `static` and `moving`
        # see an identical noise sequence and the gate stays paired.
        if env_ids is None or (torch.is_tensor(env_ids) and env_ids.numel() == self.num_envs):
            self._gen.manual_seed(int(self.spec.seed) + 104729)
            if self._burst is not None:
                self._burst._gen.manual_seed(int(self.spec.seed) + 7717)
            self.n_steps = 0
            self.sum_available = self.sum_applied_err_deg = self.sum_out_of_frustum = 0.0
            self.sum_err_held = self.n_held = 0.0
        if self._burst is not None:
            self._burst.reset(env_ids)
        self._ever_available[idx] = False
        self._first_avail[idx] = -1
        self._step[idx] = 0
        self._held_bearing_cam[idx] = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        self._held_range[idx] = 0.5
        # ONLY draw when the AR(1) path is active. These draws come from the same
        # generator the perturbation uses, so seeding them unconditionally would shift the
        # noise stream of every i.i.d. variant and silently break comparability with
        # STEP27's completed runs. Gated, an i.i.d. variant's stream is bit-identical to
        # before this file gained the AR(1) path -- asserted by re-running V7ccam.
        if self.spec.correlated:
            n = self._ar_x[idx].shape[0]
            self._ar_x[idx] = torch.randn(n, generator=self._gen, device=self.device)
            self._ar_r[idx] = torch.randn(n, 3, generator=self._gen, device=self.device)
        # Same gating discipline: drawn ONLY when the axis is active, so every variant run
        # before STEP30 keeps a bit-identical noise stream. Verified by re-running V7c.
        if self.spec.handeye_err_deg > 0.0:
            n = self._he_quat[idx].shape[0]
            u = torch.randn(n, 3, generator=self._gen, device=self.device)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            half = math.radians(self.spec.handeye_err_deg) * 0.5
            q = torch.empty(n, 4, device=self.device)
            q[:, 0] = math.cos(half)
            q[:, 1:] = math.sin(half) * u
            self._he_quat[idx] = q
        return {}

    def _advance_ar1(self) -> None:
        """One step of the AR(1) latents. EXACT PROCESS, stated:

            phi   = exp(-1 / tau)                       tau = `corr_tau_steps` policy steps
            x_t   = phi x_{t-1} + sqrt(1 - phi^2) e_t          e_t ~ N(0, 1)      (magnitude)
            r_t   = phi r_{t-1} + sqrt(1 - phi^2) n_t          n_t ~ N(0, I_3)    (axis)

        Both are stationary standard normal, so mapping `x_t` through `mu + sd x_t` in LOG
        space leaves the magnitude EXACTLY LogNormal(mu, sd) and `r_t` exactly isotropic --
        the marginals are the same ones the i.i.d. run used, and only the time structure
        changes. That is what makes this a one-axis variant. Lag-1 autocorrelation of the
        log-magnitude is phi = 0.8187 at tau = 5; the error decays to 1/e over 5 steps
        (167 ms at 30 Hz).
        """
        phi = math.exp(-1.0 / float(self.spec.corr_tau_steps))
        k = math.sqrt(max(1.0 - phi * phi, 0.0))
        n = self.num_envs
        self._ar_x = phi * self._ar_x + k * torch.randn(n, generator=self._gen, device=self.device)
        self._ar_r = phi * self._ar_r + k * torch.randn(n, 3, generator=self._gen, device=self.device)

    def _perturb(self, b: torch.Tensor, level: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate unit bearings `b` by a log-normal angle about a random perpendicular axis."""
        mu, sd = lognormal_params(*BEARING_ERR_DEG[level])
        n = b.shape[0]
        if self.spec.correlated:
            ang = torch.exp(mu + sd * self._ar_x)
            r = self._ar_r
        else:
            ang = torch.exp(mu + sd * torch.randn(n, generator=self._gen, device=self.device))
            r = torch.randn(n, 3, generator=self._gen, device=self.device)
        ang_rad = torch.deg2rad(ang)
        e = r - (r * b).sum(-1, keepdim=True) * b
        e = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        out = torch.cos(ang_rad)[:, None] * b + torch.sin(ang_rad)[:, None] * e
        return out / out.norm(dim=-1, keepdim=True).clamp(min=1e-6), ang

    def __call__(self, env, spec: StudentNoiseCfg) -> torch.Tensor:
        cam = spec.cam
        asset: Articulation = env.scene["robot"]
        optical_pos_w, optical_quat_w = _optical_frame_world_pose(
            env, cam["body_name"], cam["offset_pos"], cam["offset_quat"]
        )
        target_pos_w = combine_frame_transforms(
            asset.data.root_pos_w, asset.data.root_quat_w,
            env.command_manager.get_command(spec.command_name)[:, :3],
        )[0]
        # EXACTLY `camera_target_geometry`'s composition -- same primitive, same order --
        # so the injected "true" bearing cannot drift from the one the gate scores.
        p_cam = subtract_frame_transforms(optical_pos_w, optical_quat_w, target_pos_w)[0]
        rng_true = p_cam.norm(dim=-1).clamp(min=1e-6)
        b_true = p_cam / rng_true[:, None]

        theta = torch.acos((p_cam[:, 2] / rng_true).clamp(-1.0, 1.0))
        out_of_frustum = theta > math.radians(FRUSTUM_HALF_FOV_DEG)
        occluded = self._burst.step() if self._burst is not None else torch.zeros_like(out_of_frustum)

        available = torch.ones_like(out_of_frustum)
        if spec.dropout_out_of_frustum:
            available &= ~out_of_frustum
        if self._burst is not None and spec.burst_causes_dropout:
            available &= ~occluded
        in_prior_window = torch.zeros_like(out_of_frustum)
        if spec.prior_steps > 0:
            in_prior_window = ((self._step >= spec.prior_offset)
                               & (self._step < spec.prior_offset + spec.prior_steps))
            available &= ~in_prior_window

        # --- the live estimate, where one exists -------------------------------------
        level = spec.bearing_level
        b_live, err = b_true.clone(), torch.zeros_like(rng_true)
        if level is not None:
            b_live, err = self._perturb(b_true, level)
        if (spec.bearing_level_occluded is not None and self._burst is not None
                and not spec.burst_causes_dropout):
            b_occ, err_occ = self._perturb(b_true, spec.bearing_level_occluded)
            b_live = torch.where(occluded[:, None], b_occ, b_live)
            err = torch.where(occluded, err_occ, err)

        # --- HOLD / PRIOR, where none does -------------------------------------------
        prior_w = self._prior_point_w(env)
        b_prior = subtract_frame_transforms(optical_pos_w, optical_quat_w, prior_w)[0]
        rng_prior = b_prior.norm(dim=-1).clamp(min=1e-6)
        b_prior = b_prior / rng_prior[:, None]

        # The orientation the ADAPTER BELIEVES the optical frame has: true, composed with
        # a constant hand-eye rotation error. Only the world hold reads this.
        #
        # THE ZERO-ERROR PATH MUST BYPASS `quat_mul` ENTIRELY, and this was measured, not
        # assumed. IsaacLab's `quat_mul` is the 9-multiply Karatsuba form, in which
        # `q * identity` computes w as `0.5 * ((w1 - y1) + (w1 + y1))` -- a cancellation
        # that is NOT bit-exact in float32. Composing an identity quaternion therefore
        # perturbs the believed pose by ~1 ulp, and over a 1050-step rollout that grows
        # into the third decimal of the gate (measured: ratio 1.046566 -> 1.045699,
        # tight 0.377380 -> 0.377690 on V7c seed 12345), which would have silently
        # unmoored every STEP27 world-hold comparator. Gated, V7c reproduces exactly.
        q_est = (quat_mul(optical_quat_w, self._he_quat) if spec.handeye_err_deg > 0.0
                 else optical_quat_w)

        if spec.hold == "world":
            # Relative-FK compensation: the last available estimate is stored as a WORLD
            # point and re-projected through the CURRENT optical pose, so the camera's own
            # motion is compensated. At zero hand-eye error this is exact; a constant
            # rotation error does NOT cancel, because the store and the readout happen at
            # different true orientations and the error does not commute with the rotation
            # between them.
            b_held = subtract_frame_transforms(
                optical_pos_w, q_est, self._held_point_w)[0]
            b_held = b_held / b_held.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        elif spec.hold == "camera":
            # Frozen in the frame it was last valid in: the stored vector is re-emitted
            # verbatim, so the searcher's own rotation carries the target off it.
            b_held = self._held_bearing_cam
        else:                       # "none" -- keep emitting the live (noisy) estimate
            b_held = b_live

        # Inside the prior window the estimator is treated as having NO memory -- that is
        # what makes it a COLD start rather than a hold. Outside it, normal acquisition.
        acquired = self._ever_available & ~in_prior_window
        b_out = torch.where(
            available[:, None], b_live, torch.where(acquired[:, None], b_held, b_prior)
        )
        b_out = b_out / b_out.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        # --- range --------------------------------------------------------------------
        if spec.range_mode == "true":
            rng_out = rng_true
        elif spec.range_mode == "prior":
            rng_out = rng_prior
        else:                        # "held"
            rng_out = torch.where(
                available, rng_true, torch.where(acquired, self._held_range, rng_prior)
            )
        self.output_range_norm = (rng_out[:, None] / RANGE_NORM_M).clamp(0.0, 1.0)

        # --- state carried to the next step -------------------------------------------
        av3 = available[:, None]
        self._held_bearing_cam = torch.where(av3, b_out, self._held_bearing_cam)
        est_point_w = combine_frame_transforms(
            optical_pos_w, q_est, b_out * rng_out[:, None])[0]
        self._held_point_w = torch.where(av3, est_point_w, self._held_point_w)
        self._held_range = torch.where(available, rng_true, self._held_range)
        self._first_avail = torch.where(available & (self._first_avail < 0),
                                        self._step, self._first_avail)
        self._ever_available = self._ever_available | available
        self._step = self._step + 1
        if spec.correlated:
            self._advance_ar1()

        self.n_steps += 1
        self.sum_available += float(available.float().mean())
        self.sum_out_of_frustum += float(out_of_frustum.float().mean())
        err_deg = torch.rad2deg(torch.acos((b_out * b_true).sum(-1).clamp(-1.0, 1.0)))
        self.sum_applied_err_deg += float(err_deg.mean())
        held = ~available & acquired
        self.sum_err_held += float((err_deg * held.float()).sum())
        self.n_held += float(held.float().sum())
        return b_out

    def diagnostics(self) -> dict:
        n = max(self.n_steps, 1)
        return {
            "available_frac": self.sum_available / n,
            "out_of_frustum_frac": self.sum_out_of_frustum / n,
            "applied_bearing_err_deg_mean": self.sum_applied_err_deg / n,
            "held_bearing_err_deg_mean": (self.sum_err_held / self.n_held
                                          if self.n_held > 0 else None),
            "held_frac": self.n_held / (n * self.num_envs),
            # Acquisition: which envs ever got an estimate, and when. Separates "held"
            # from "never acquired" -- both are unavailable, only one is a hold.
            "never_acquired_frac": float((self._first_avail < 0).float().mean()),
            "first_acq_step_median": (float(self._first_avail[self._first_avail >= 0].float().median())
                                      if (self._first_avail >= 0).any() else None),
            "first_acq_step_p90": (float(self._first_avail[self._first_avail >= 0].float().quantile(0.9))
                                   if (self._first_avail >= 0).any() else None),
            "n_steps": self.n_steps,
        }


def student_range_norm(env, spec: StudentNoiseCfg) -> torch.Tensor:
    """Term 5, taken from the estimate `StudentPerception` computed on THIS step."""
    return env.v5s_student_perception.output_range_norm


def install(cfg, spec: StudentNoiseCfg, cam: dict) -> None:
    """Swap terms 4 and 5 of the POLICY group in-place, before `gym.make`. Nothing else."""
    spec.cam = cam
    spec.command_name = cam["command_name"]
    cfg.observations.policy.target_bearing_cam.func = StudentPerception
    cfg.observations.policy.target_bearing_cam.params = {"spec": spec}
    cfg.observations.policy.target_range_norm.func = student_range_norm
    cfg.observations.policy.target_range_norm.params = {"spec": spec}


# --------------------------------------------------------------------- the variant table
#
# ONE AXIS PER LINK, each stated against its own comparator:
#
#   V1/V2/V3  vs baseline   -- bearing noise only, always available, no dropout of any kind.
#   V4a/b/c   vs baseline   -- adds the burst chain; bearing noise held at CLEAR (V1, the
#                              level V1 shows to be harmless) so the HOLD is the axis.
#   V5a/b/c   vs V4b        -- V5a IS V4b by construction and is run as a reproducibility
#                              check; b and c move range only. Bearing hold is "world" (the
#                              ideal) throughout so range is the only thing varying.
#   V6        vs baseline   -- a prior start, nothing else.
#   V7        vs baseline   -- the combined student scenario. FOUR axes at once, including
#                              out-of-frustum dropout, which no single variant isolates.
#
def _v(name, **kw):
    return StudentNoiseCfg(name=name, **kw)


VARIANTS: dict[str, StudentNoiseCfg] = {
    "V1": _v("V1", bearing_level="clear"),
    "V2": _v("V2", bearing_level="partial"),
    "V3": _v("V3", bearing_level="hidden"),
    "V4a": _v("V4a", bearing_level="clear", bursts=True, hold="camera"),
    "V4b": _v("V4b", bearing_level="clear", bursts=True, hold="world"),
    "V4c": _v("V4c", bearing_level="clear", bearing_level_occluded="hidden",
              bursts=True, burst_causes_dropout=False, hold="none"),
    "V5a": _v("V5a", bearing_level="clear", bursts=True, hold="world", range_mode="true"),
    "V5b": _v("V5b", bearing_level="clear", bursts=True, hold="world", range_mode="held"),
    "V5c": _v("V5c", bearing_level="clear", bursts=True, hold="world", range_mode="prior"),
    "V6": _v("V6", bearing_level="clear", prior_steps=30, range_mode="true"),
    # V7's `hold` is overwritten from V4's result before it runs -- see the eval script's
    # --hold override. The stored default is the ideal, which is what V4b measures.
    "V7": _v("V7", bearing_level="hidden", bursts=True, hold="world",
             dropout_out_of_frustum=True, range_mode="held", prior_steps=30),
    # V7c -- the OC-1-INFORMED reading of the combined case. V4c measured that a burst
    # needs no hold at all: the student still sees the target through an occluder, and
    # STEP23/OC-1 measured that BEARING survives occlusion (2.9 deg on HIDDEN in-frustum)
    # where range does not. So the burst degrades the bearing to HIDDEN level rather than
    # removing it, and the ONLY genuine unavailability is out-of-frustum, where there is no
    # target in the image to measure at all and a hold is forced. Hold is world -- V4's best
    # TRUE hold, since "no hold" is not a legal option when there is nothing to emit.
    "V7c": _v("V7c", bearing_level="hidden", bearing_level_occluded="hidden", bursts=True,
              burst_causes_dropout=False, hold="world", dropout_out_of_frustum=True,
              range_mode="held", prior_steps=30),
    # --- STEP28 -------------------------------------------------------------------------
    # The ADOPTED deployment configuration (STEP27 decision): V7c with a CAMERA-frame hold,
    # fired only out-of-frustum. No T_base_cam, no section 6.1 deviation.
    "V7ccam": _v("V7ccam", bearing_level="hidden", bearing_level_occluded="hidden",
                 bursts=True, burst_causes_dropout=False, hold="camera",
                 dropout_out_of_frustum=True, range_mode="held", prior_steps=30),
    # A -- the same 1 s cold outage, moved INSIDE the measured window (SETTLE_STEPS + 30).
    "V6r": _v("V6r", bearing_level="hidden", bearing_level_occluded="hidden",
              bursts=True, burst_causes_dropout=False, hold="camera",
              dropout_out_of_frustum=True, range_mode="held",
              prior_steps=30, prior_offset=120),
    # B -- the adopted config with AR(1) correlated noise. ONE axis vs V7ccam.
    "V8": _v("V8", bearing_level="hidden", bearing_level_occluded="hidden",
             bursts=True, burst_causes_dropout=False, hold="camera",
             dropout_out_of_frustum=True, range_mode="held", prior_steps=30,
             correlated=True, corr_tau_steps=5.0),
    # --- STEP29 -------------------------------------------------------------------------
    # V9 -- the ADAPTER'S ACTUAL OPERATING POINT. One axis vs V7ccam: burst occlusion now
    # causes UNAVAILABILITY (and therefore a camera-frame hold) instead of a degraded but
    # live bearing. This is what an adapter keyed on `c_hat < T_none` necessarily does,
    # because STEP28 C found NO existing signal that separates in-frustum occlusion from
    # out-of-frustum (best oriented AUROC 0.687 against a 0.95 bar), and `c_hat` reads
    # ~0.001 on HIDDEN in-frustum -- indistinguishable from the 0.0001 of an absent target.
    # Note the axis is not noise-paired with V7ccam by construction: with
    # `burst_causes_dropout=True` the `bearing_level_occluded` second `_perturb` draw is
    # never taken, so the two variants consume their generator differently. Unavoidable --
    # it IS the axis -- and the same situation as every other pair in the STEP27 matrix.
    "V9": _v("V9", bearing_level="hidden", bearing_level_occluded="hidden", bursts=True,
             burst_causes_dropout=True, hold="camera", dropout_out_of_frustum=True,
             range_mode="held", prior_steps=30),
    # Attribution for V7, only run if V7 fails: V7 minus the out-of-frustum dropout axis.
    "V7n": _v("V7n", bearing_level="hidden", bursts=True, hold="world",
              dropout_out_of_frustum=False, range_mode="held", prior_steps=30),
}
