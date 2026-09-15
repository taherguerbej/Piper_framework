"""Prospective estimated-vf memory controller; CPU tested, Isaac qualification pending.

No true visibility or geometry is accepted. rt/up are supplied by the executor, which
retains its separately declared privileged-pointing caveat.
"""
import math
import torch


class EstimatedMemory:
    def __init__(self, n, device, window=30, floor=1., dt=1/30, v_nom=.30*.0466):
        if window < 2 or not math.isfinite(floor) or floor < 0:
            raise ValueError('Invalid memory configuration')
        self.n, self.window, self.floor = n, window, floor
        self.dt, self.v_nom = dt, v_nom
        self.phi = torch.zeros(n, dtype=torch.float64, device=device)
        self.previous = self.phi.clone()
        self.previous_valid = torch.zeros(n, dtype=torch.bool, device=device)
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.D = torch.zeros(n, window, 3, dtype=torch.float64, device=device)
        self.Y = torch.zeros(n, window, dtype=torch.float64, device=device)
        self.travel = torch.zeros(n, 10, dtype=torch.float64, device=device)
        self.travel_count = torch.zeros(n, dtype=torch.long, device=device)
        self.n_turn = self.phi.clone()
        self.trace = []

    def command(self, k, vf_hat, live, dop, rt, up, active):
        hat = torch.as_tensor(vf_hat, dtype=self.phi.dtype, device=self.phi.device)
        live = torch.as_tensor(live, dtype=torch.bool, device=self.phi.device)
        active = torch.as_tensor(active, dtype=torch.bool, device=self.phi.device)
        if hat.shape != (self.n,) or live.shape != hat.shape or active.shape != hat.shape:
            raise ValueError('Expected one estimate/validity flag per environment')
        d = torch.zeros_like(self.D[:, 0]) if dop is None else torch.as_tensor(dop, dtype=self.phi.dtype, device=self.phi.device)
        if d.shape != (self.n, 3) or rt.shape != d.shape or up.shape != d.shape:
            raise ValueError('Incorrect displacement/basis shape')
        if not torch.isfinite(d).all() or not torch.isfinite(rt).all() or not torch.isfinite(up).all():
            raise ValueError('Nonfinite motion/basis')
        valid = active & live & torch.isfinite(hat)
        if k == 0:
            self.previous_valid.zero_(); self.count.zero_(); self.phi.zero_()
            self.D.zero_(); self.Y.zero_(); self.travel.zero_(); self.travel_count.zero_()
        transition = valid & self.previous_valid & (k > 0)
        self.D = torch.roll(self.D, -1, dims=1)
        self.Y = torch.roll(self.Y, -1, dims=1)
        self.D[:, -1] = d
        self.Y[:, -1] = torch.where(transition, hat - self.previous, 0.)
        self.D[~transition] = 0.; self.Y[~transition] = 0.
        self.count = torch.where(transition, (self.count+1).clamp(max=self.window), 0)
        self.previous = torch.where(valid, hat, 0.)
        self.previous_valid = valid
        if k > 0:
            self.travel = torch.roll(self.travel, -1, dims=1)
            self.travel[:, -1] = d.norm(dim=-1)
            self.travel_count = torch.where(active, (self.travel_count+1).clamp(max=10), 0)
            self.travel[~active] = 0.
        X = torch.stack(((self.D*rt[:, None]).sum(-1), (self.D*up[:, None]).sum(-1)), dim=-1)
        raw = X.transpose(1, 2) @ X
        eye = torch.eye(2, dtype=self.phi.dtype, device=self.phi.device)
        g = torch.linalg.solve(raw + 1e-8*eye, (X.transpose(1, 2) @ self.Y[..., None]))[..., 0]
        ready = valid & (self.count >= self.window)
        floor_pass = g.norm(dim=-1) > self.floor
        old = self.phi.clone()
        self.phi = torch.where(ready & floor_pass, torch.atan2(g[:, 1], g[:, 0]), self.phi)
        stuck = torch.zeros_like(active)
        if k >= 10 and k % 10 == 0:
            stuck = active & (self.travel_count >= 10) & (self.travel.sum(1) < .2*10*self.v_nom*self.dt)
            self.phi = torch.where(stuck, self.phi + math.pi/2, self.phi)
            self.n_turn += stuck.double()
        delta = torch.atan2(torch.sin(self.phi-old), torch.cos(self.phi-old))
        self.trace.append({'eligible': ready.cpu(), 'floor_pass': (ready & floor_pass).cpu(),
                           'valid': valid.cpu(), 'count': self.count.cpu(),
                           'raw_eigenvalues': torch.linalg.eigvalsh(raw).cpu(),
                           'gradient': g.cpu(), 'heading_change': delta.cpu(), 'stuck': stuck.cpu()})
        return torch.stack((torch.cos(self.phi), torch.sin(self.phi)), dim=-1)

    def arrays(self):
        return {name: torch.stack([r[name] for r in self.trace]).numpy() for name in self.trace[0]} if self.trace else {}
