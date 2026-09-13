"""The (o) task-space executor, moved verbatim from ap1_osc.py (Phase C, 2026-09-13) so the RL environment and
the scripted-driver harness share ONE class. `P` is the parameter namespace: ap1_osc.py passes its `args_cli`
(so every attribute read is the same object it was), the RL env passes an `OSCParams` with the frozen values.
Every `args_cli.<x>` of the original became `self.P.<x>`; nothing else changed (diff against
scratchpad/ap1_osc.py.bak; the sweep no-op gate is the check)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

import ap1_common as C

QDOT_MAX = 0.15   # == ap1_osc.QDOT_MAX (asserted there)


def frozen_params(**overrides) -> SimpleNamespace:
    """The executor parameters of the frozen Stage-0b/Phase A stack (run_stage0b_mixed.sh:10-15 + the harness
    defaults for everything the launcher does not set). Keyword overrides for diagnostics only."""
    P = dict(wall_aware=True, rho=0.30, lam=0.02, wall_margin=0.05, range_setpoint=0.0, range_barrier=0.05,
             range_band_hi=0.10, a3=-1.0 / 3.0, kr=2.0, kp=1.0, wmax=0.12, w_radial=1.0, w_tangential=1.0,
             klim=4.0, barrier_alpha=4.0, barrier_diag=False)
    P.update(overrides)
    return SimpleNamespace(**P)


class OSC:
    """The controller. Owns `q_cmd`; every call returns the normalised action to feed."""

    def __init__(self, chain, lo, hi, c, s, dev, j6_locked, j6_hold, k_bridge, P, trace=True):
        self.P = P; self.trace = bool(trace)     # trace=False: no per-step wall lists (training; they grew without bound)
        self.ch = chain; self.lo = lo; self.hi = hi; self.c = c; self.s = s; self.dev = dev
        self.j6_locked = j6_locked; self.j6_hold = j6_hold; self.k_bridge = float(k_bridge)
        self.ncols = 5 if j6_locked else 6
        self.n_cbf = 0; self.n_steps = 0; self.cbf_per_joint = torch.zeros(6, dtype=torch.float64, device=dev)
        self.n_barrier_hits = 0.0; self.n_barrier_steps = 0
        self.zw = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
        self.diag = {k: [] for k in ("intended", "realised", "hit", "at_bound", "headroom", "h_bar", "gap_pre", "gap_post")}
        self.wall = {k: [] for k in ("v_cmd", "v_exec", "ratio", "dir_err_deg", "phase", "n_walls", "wall_joint")}

    def reset(self, q):
        self.q_cmd = q.clone()

    def step(self, q_meas, p_tgt, R0, dirs, amp, dt, vmax, null_j6=None, phase_log=None, a3=None):
        """One OSC step. `dirs` (B,2) = the commanded unit direction in the local (rt, up) tangent basis,
        `amp` (B,) = the per-env amplitude (STEP51: per env, so a driver can stop one env while others
        drive; the sweep passes the orbit phase as (cos, sin) and a constant amplitude, which is the
        STEP49/50 arithmetic element for element). `null_j6`: if not None, a null-space target for j6
        (the hand-off's return), applied through the task-space null projector so the pointing task is
        untouched to first order. `phase_log` (B,): what the wall log records as the commanded phase."""
        B = q_meas.shape[0]
        # CLOSED ON THE MEASUREMENT. Running the model on `q_cmd` and integrating `q_cmd` from
        # itself is an open loop around the plant: the D2 bridge lags, the model believes it is
        # already pointing, and the command winds into the box corners while the real bearing
        # drifts back out (measured: theta 4.1 deg at step 190 -> 12.1 deg at step 990, j1/j2/j4
        # pinned on their bounds 72/94/66 % of the time). The task is therefore evaluated at
        # `q_meas` every step, and the command is the bridge's own inverse.
        T, Jv, Jw = self.ch.forward(q_meas)
        p_cam = T[:, :3, 3]; zc = T[:, :3, 2]
        f = p_tgt - p_cam
        R = f.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        fh = f / R
        rt = torch.cross(fh, self.zw.expand(B, 3), dim=-1)
        deg = rt.norm(dim=-1) < 1e-6
        rt = torch.where(deg[:, None], torch.cross(fh, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=self.dev).expand(B, 3), dim=-1), rt)
        rt = rt / rt.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        up = torch.cross(rt, fh, dim=-1); up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        v_tan = (amp * vmax)[:, None] * (dirs[:, 0:1] * rt + dirs[:, 1:2] * up)
        v_tan_raw = v_tan
        if self.P.wall_aware and bool((amp > 0.0).any()):
            # EXECUTOR FEASIBILITY. The map from a commanded task velocity to joint j's rate is row j of
            # the damped pseudo-inverse of the SAME task the controller solves below, so the component of
            # v_tan that drives j is exactly g_j . v_tan with g_j that row. A joint whose margin to its
            # 0.9 bound is under `wall_margin` AND which v_tan is driving further in is a WALL: its row is
            # projected out of v_tan, and what remains is executed. Nothing else changes -- pointing, the
            # range barrier and the rate CBF are untouched, so this only removes infeasible commands.
            # The rule lives in `ap1_common.wall_project` so the offline (c) map scores on the executor's
            # own arithmetic; moving it there is bit-identical (STEP52 A/A cell).
            v_tan, into, _ = C.wall_project(Jv, Jw, rt, up, q_meas, self.lo, self.hi, v_tan, self.P.rho,
                                            self.P.lam, self.P.wall_margin, self.ncols)
            nrm_raw = v_tan_raw.norm(dim=-1); nrm_ex = v_tan.norm(dim=-1)
            cosd = (v_tan * v_tan_raw).sum(-1) / (nrm_ex * nrm_raw).clamp(min=1e-15)
            if self.trace:
                self.wall["v_cmd"].append(nrm_raw.cpu()); self.wall["v_exec"].append(nrm_ex.cpu())
                self.wall["ratio"].append((nrm_ex / nrm_raw.clamp(min=1e-15)).cpu())
                self.wall["dir_err_deg"].append(torch.rad2deg(torch.acos(cosd.clamp(-1, 1))).cpu())
                self.wall["phase"].append((phase_log if phase_log is not None else torch.zeros_like(nrm_raw)).cpu())
                self.wall["n_walls"].append(into.double().sum(-1).cpu()); self.wall["wall_joint"].append(into.double().cpu())
        # RANGE. Either the STEP47 proportional pull (a gain: it lets the range leave the band and then
        # drags it back) or the AP-1c BARRIER (an inequality on the radial rate: the range cannot leave
        # the band at all). The barrier is applied to qdot below, not to the task velocity.
        # STEP52 §1: with --range-setpoint K_R > 0 the third action dimension enters here as a SETPOINT
        # r* inside the band, tracked by STEP47's pull aimed at r* instead of r0. dR/dt = -fh . v, so the
        # camera velocity K_R (R - r*) fh IS the commanded range rate K_R (r* - R) the contract names.
        KR = self.P.range_setpoint
        if KR > 0.0:
            f_lo, f_hi = self.P.range_barrier, self.P.range_band_hi
            a3v = (torch.full((B,), self.P.a3, dtype=torch.float64, device=self.dev) if a3 is None else a3.double())
            r_star = R0 * (1.0 - f_lo + 0.5 * (f_lo + f_hi) * (a3v[:, None] + 1.0))
            v_rng = KR * (R - r_star) * fh
        else:
            r_star = R0
            v_rng = (self.P.kr * (R - R0) * fh) if self.P.range_barrier <= 0.0 else torch.zeros_like(fh)
        v_des = v_tan + v_rng
        ax = torch.cross(zc, fh, dim=-1)
        sn = ax.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        theta = torch.atan2(sn.squeeze(-1), (zc * fh).sum(-1))
        w_des = (self.P.kp * theta).clamp(max=self.P.wmax)[:, None] * (ax / sn)
        Jvc, Jwc = Jv[:, :, :self.ncols], Jw[:, :, :self.ncols]
        # POINTING IS ROLL-FREE. Only the two angular components PERPENDICULAR to the optical axis
        # aim the camera; the third is roll about it, which the pointing task must not spend a
        # degree of freedom pinning (STEP47: J6 is exactly that roll, plus an 84 mm lateral lever).
        P = torch.stack([rt, up], dim=1)                                    # (B,2,3), both _|_ zc-ish
        Jwp = torch.einsum("bij,bjk->bik", P, Jwc)                          # (B,2,ncols)
        wp = torch.einsum("bij,bj->bi", P, w_des)                           # (B,2)
        if self.P.w_radial == 1.0 and self.P.w_tangential == 1.0:
            M = torch.cat([Jvc, self.P.rho * Jwp], dim=1)                     # (B,5,ncols)
            b = torch.cat([v_des, self.P.rho * wp], dim=1)                    # (B,5)
        else:
            # AP-3.1 item 4: the linear task split along the range direction (see --w-radial)
            I3 = torch.eye(3, dtype=torch.float64, device=self.dev)
            Pp = I3[None] - fh[:, :, None] * fh[:, None, :]                            # (B,3,3) projector _|_ fh
            Mr = self.P.w_radial * torch.einsum("bj,bjk->bk", fh, Jvc)[:, None, :]     # (B,1,ncols)
            Mt = self.P.w_tangential * torch.einsum("bij,bjk->bik", Pp, Jvc)           # (B,3,ncols), rank 2
            br = self.P.w_radial * (fh * v_des).sum(-1, keepdim=True)
            bt = self.P.w_tangential * torch.einsum("bij,bj->bi", Pp, v_des)
            M = torch.cat([Mr, Mt, self.P.rho * Jwp], dim=1)                          # (B,6,ncols)
            b = torch.cat([br, bt, self.P.rho * wp], dim=1)                            # (B,6)
        I_n = torch.eye(self.ncols, dtype=torch.float64, device=self.dev)
        hi_rate = torch.minimum(torch.full((B, self.ncols), QDOT_MAX, dtype=torch.float64, device=self.dev),
                                self.P.klim * (self.hi[:, :self.ncols] - q_meas[:, :self.ncols])).clamp(min=0.0)
        lo_rate = -torch.minimum(torch.full((B, self.ncols), QDOT_MAX, dtype=torch.float64, device=self.dev),
                                 self.P.klim * (q_meas[:, :self.ncols] - self.lo[:, :self.ncols])).clamp(min=0.0)
        # ACTIVE-SET CBF: a joint that would leave its box is FIXED at its bound and the task is
        # re-solved on the rest, so the remaining joints absorb the demand. Clamping after a
        # single solve instead lets a pinned joint (v5-S's realised box pins j2 and j4) corrupt
        # the whole task velocity -- measured, not assumed: it cost 0.75 of tight<15.
        # The range barrier, as a CBF: h = frac*r0 - |r - r0| >= 0, hdot = -sign(r-r0) * rdot and
        # rdot = -fh . (Jv qdot), so the condition hdot >= -alpha h is LINEAR in qdot:
        #     a . qdot >= -alpha h,   a = sign(r - r0) * (fh^T Jv)
        # It is enforced by the minimum-norm correction after the task solve, then re-checked after the
        # joint-rate active set has clamped, so both constraints hold on the command that is issued.
        bar_on = self.P.range_barrier > 0.0
        if bar_on:
            Rs, R0s = R.squeeze(-1), R0.squeeze(-1)                    # both (B,): R is kept (B,1) above
            if KR > 0.0:
                # ASYMMETRIC GUARD (STEP52 §1). A setpoint above r0 must be reachable inside its own
                # guard, so the band becomes [(1 - f_lo) r0, (1 + f_hi) r0]; the binding side is the
                # smaller margin, which on a symmetric band is exactly the sign(R - r0) rule below.
                h_lo = Rs - (1.0 - self.P.range_barrier) * R0s
                h_hi = (1.0 + self.P.range_band_hi) * R0s - Rs
                h_bar = torch.minimum(h_lo, h_hi)
                sgn = torch.where(h_hi <= h_lo, torch.ones_like(Rs), -torch.ones_like(Rs))
            else:
                h_bar = self.P.range_barrier * R0s - (Rs - R0s).abs()
                sgn = torch.sign(Rs - R0s)
            a_bar = sgn[:, None] * torch.einsum("bj,bjk->bk", fh, Jvc)
            b_bar = -self.P.barrier_alpha * h_bar
        act = torch.zeros(B, self.ncols, dtype=torch.bool, device=self.dev)
        qfix = torch.zeros(B, self.ncols, dtype=torch.float64, device=self.dev)
        qd = torch.zeros_like(qfix)
        n_bar = 0.0
        for _ in range(self.ncols):
            free = (~act).double()
            Mf = M * free[:, None, :]
            b_eff = b - torch.einsum("bij,bj->bi", M, qfix)
            A_ = Mf.transpose(1, 2) @ Mf + (self.P.lam ** 2) * I_n
            qsol = torch.linalg.solve(A_, torch.einsum("bji,bj->bi", Mf, b_eff)) * free
            qd = qsol + qfix
            if bar_on:
                av = a_bar * free                                  # only the free columns can correct
                gap = b_bar - torch.einsum("bk,bk->b", av, qd)
                nrm = (av * av).sum(-1).clamp(min=1e-12)
                hit = gap > 0.0
                n_bar = max(n_bar, float(hit.double().mean()))
                qd = qd + torch.where(hit[:, None], av * (gap / nrm)[:, None], torch.zeros_like(qd))
            bad = ((qd > hi_rate) | (qd < lo_rate)) & ~act
            if not bool(bad.any()):
                break
            qfix = torch.where(bad, torch.clamp(qd, lo_rate, hi_rate), qfix)
            act = act | bad
        qd = torch.clamp(qd, lo_rate, hi_rate)
        if bar_on:                                                  # re-check after the rate clamp
            gap = b_bar - torch.einsum("bk,bk->b", a_bar, qd)
            nrm = (a_bar * a_bar).sum(-1).clamp(min=1e-12)
            hit = gap > 0.0
            qd_pre = qd
            corr = torch.where(hit[:, None], a_bar * (gap / nrm)[:, None], torch.zeros_like(qd))
            qd = torch.clamp(qd_pre + corr, lo_rate, hi_rate)
            if self.P.barrier_diag:
                # INTENDED = the barrier's own minimum-norm push, per joint, before the rate clamp.
                # REALISED = what survives it. Their ratio per joint is the pre-registered question.
                # `headroom` is how much rate the joint still has in the push's direction; `at_bound`
                # is the joint sitting within 0.05 rad of its 0.9-envelope bound (the wall).
                realised = qd - qd_pre
                head = torch.where(corr > 0, (hi_rate - qd_pre).clamp(min=0.0), (qd_pre - lo_rate).clamp(min=0.0))
                near = (torch.minimum(q_meas[:, :self.ncols] - self.lo[:, :self.ncols],
                                      self.hi[:, :self.ncols] - q_meas[:, :self.ncols]) < 0.05)
                self.diag["intended"].append(corr.abs().mean(0).cpu())
                self.diag["realised"].append(realised.abs().mean(0).cpu())
                self.diag["headroom"].append(head.mean(0).cpu())
                self.diag["at_bound"].append(near.double().mean(0).cpu())
                self.diag["hit"].append(hit.double().mean().cpu())
                self.diag["h_bar"].append(h_bar.mean().cpu())
                self.diag["gap_pre"].append(gap.clamp(min=0.0).mean().cpu())
                self.diag["gap_post"].append((b_bar - torch.einsum("bk,bk->b", a_bar, qd)).clamp(min=0.0).mean().cpu())
        self.cbf_per_joint[:self.ncols] += act.double().mean(0)
        self.n_cbf += int(act.any(-1).sum()); self.n_steps += B
        frac_cbf = act.double().mean().item()
        self.n_barrier_hits += n_bar; self.n_barrier_steps += 1
        if null_j6 is not None and not self.j6_locked:
            # null-space of the TASK (pointing + tangential + range): qdot += (I - M^+ M) qdot_null,
            # qdot_null = k_n (j6* - j6) e6. The projector makes the return invisible to the task to
            # first order; what it costs in practice is measured, not assumed.
            Mp = torch.linalg.solve(A_, M.transpose(1, 2))                  # (B,ncols,6) = damped M^+
            Nn = torch.eye(self.ncols, dtype=torch.float64, device=self.dev) - Mp @ M
            qn = torch.zeros(B, self.ncols, dtype=torch.float64, device=self.dev)
            qn[:, 5] = 2.0 * (null_j6 - q_meas[:, 5])
            qd = torch.clamp(qd + torch.einsum("bij,bj->bi", Nn, qn), lo_rate, hi_rate)
        # THE EXECUTED TRIPLE (STEP52 §1). The tangential pair is v_tan (executed) against v_tan_raw
        # (commanded); the third is the range rate the joint solve actually produces -- after the walls,
        # the rate CBF and the barrier -- against the one the setpoint asked for. dR/dt = -fh . (Jv qdot).
        rdot_exec = -torch.einsum("bj,bjk,bk->b", fh, Jvc, qd)
        rdot_cmd = (KR * (r_star - R)).squeeze(-1) if KR > 0.0 else torch.zeros_like(rdot_exec)
        if self.ncols == 5:
            qd = torch.cat([qd, torch.zeros(B, 1, dtype=torch.float64, device=self.dev)], dim=1)
        # The D2 bridge produces qdot_bridge = clamp(k_bridge (q_des - q_meas), +-qdot_max), so
        # q_des = q_meas + qdot/k_bridge realises EXACTLY the wanted qdot while |qdot| <= qdot_max.
        # Inverting the known plant, not a lead gain chosen to make a number come out.
        self.q_cmd = torch.clamp(q_meas + qd / self.k_bridge, self.lo, self.hi)
        if self.j6_locked:
            self.q_cmd[:, 5] = self.j6_hold
        a = (self.q_cmd - self.c) / self.s
        return a, {"theta": theta, "R": R.squeeze(-1), "v_tan_cmd": v_tan, "v_tan_raw": v_tan_raw, "fh": fh,
                   "rt": rt, "up": up, "qd": qd, "frac_cbf": frac_cbf, "cbf_env": act.double().mean(-1),
                   "rdot_exec": rdot_exec, "rdot_cmd": rdot_cmd, "r_star": r_star.squeeze(-1)}
