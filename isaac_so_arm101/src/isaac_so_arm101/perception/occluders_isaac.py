"""AP-0 -- the leaf occluder's ISAAC side: spawn cfg + placement, shared by the two callers
(`scripts/vision/p3_isaac_batched.py --occluder leaf` and `v5s_student_adapter.add_render_scene(
occluder="leaf")`). Geometry, sampling and the analytic evaluator live in `occluders.py`; this
module only turns a `LeafDisc` into a prim pose. Imports `isaaclab`/`pxr` lazily so `occluders.py`
and its tests stay importable without a SimulationApp.

A leaf is a PLAIN prim (no rigid body, no collider, no physics): `sim_utils.CylinderCfg(axis="Z")`
of radius `LEAF_RADIUS_M[1]` (the spec's maximum) and height `LEAF_THICKNESS_M`, matte green,
spawned per env as `{ENV_REGEX_NS}/Leaf_i` through an `AssetBaseCfg` (the way the ground plane and
the dome light are). It is PLACED by writing its WORLD transform -- translate, orient (+Z onto the
disc normal, `occluders.disc_quat_wxyz`) and scale (the drawn radius over the spawned maximum, so
the radius stays continuous U(0.03, 0.06) as the spec says) -- into the FABRIC hierarchy (see
`LeafPrims`). IsaacLab's `randomize_rigid_body_scale` refuses to scale a RIGID body while the
simulation runs, which is why the leaf is not one: it is kinematic by construction (placed, never
simulated) and nothing collides with it.

Unused leaves (a caller wanting K < LEAF_K_MAX) are PARKED at `PARK_POS` (50 m below the plate), so
the scene graph is identical across K. `LeafPrims` caches the per-env prim handles once.
"""

from __future__ import annotations

import numpy as np

from . import occluders

PARK_POS = (0.0, 0.0, -50.0)
PRIM_STEM = "Leaf"


def leaf_asset_cfgs(k: int = occluders.LEAF_K_MAX, prim_path_ns: str = "{ENV_REGEX_NS}") -> dict:
    """{name: AssetBaseCfg} for `k` parked leaf prims -- `setattr(scene_cfg, name, cfg)` each."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    r_max = occluders.LEAF_RADIUS_M[1]
    out = {}
    for i in range(int(k)):
        out[f"leaf_{i}"] = AssetBaseCfg(
            prim_path=f"{prim_path_ns}/{PRIM_STEM}_{i}",
            spawn=sim_utils.CylinderCfg(
                radius=r_max, height=occluders.LEAF_THICKNESS_M, axis="Z",
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=occluders.LEAF_COLOR, metallic=0.0, roughness=0.9)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=PARK_POS))
    return out


def install_leaf_assets(scene_cfg, k: int = occluders.LEAF_K_MAX, prim_path_ns: str = "{ENV_REGEX_NS}") -> list[str]:
    """Add `k` leaf prims to an `InteractiveSceneCfg`; returns the attribute names."""
    names = []
    for name, cfg in leaf_asset_cfgs(k, prim_path_ns).items():
        setattr(scene_cfg, name, cfg); names.append(name)
    return names


class LeafPrims:
    """Per-env handles to the `k` leaf prims, and one `place()` that writes their WORLD transforms.

    FABRIC. IsaacLab runs with `use_fabric=True`: the renderer reads transforms from Fabric, and a USD
    xform edit made after the simulation started is NOT seen (the first AP-0 smoke rendered 0 green
    pixels that way). So with `fabric=True` (the default) the leaf's world matrix is written into the
    Fabric hierarchy exactly the way `isaacsim.core.prims.XFormPrim.set_world_poses(usd=False)`
    does it -- translate, rotate, then a scale matrix on the left -- through `usdrt`. With
    `fabric=False` (a sim built with `use_fabric=False`) the USD xform ops are written instead.
    """

    def __init__(self, stage, num_envs: int, k: int = occluders.LEAF_K_MAX, env_path: str = "/World/envs/env_{n}", fabric: bool = True):
        self.k = int(k); self.num_envs = int(num_envs); self.fabric = bool(fabric)
        self.r_max = occluders.LEAF_RADIUS_M[1]
        self._paths = [[f"{env_path.format(n=n)}/{PRIM_STEM}_{i}" for i in range(self.k)] for n in range(self.num_envs)]
        for row in self._paths:
            for path in row:
                if not stage.GetPrimAtPath(path).IsValid():
                    raise RuntimeError(f"leaf prim missing: {path}")
        if self.fabric:
            import usdrt
            from isaacsim.core.utils.stage import get_current_stage
            rt = get_current_stage(fabric=True)
            self._fh = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(rt.GetFabricId(), rt.GetStageIdAsStageId())
            self._rt_paths = [[usdrt.Sdf.Path(pth) for pth in row] for row in self._paths]
        else:
            from pxr import UsdGeom
            self._ops = []
            for row in self._paths:
                ops_row = []
                for path in row:
                    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
                    ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
                    ops_row.append((ops.get("xformOp:translate") or xf.AddTranslateOp(), ops.get("xformOp:orient") or xf.AddOrientOp(), ops.get("xformOp:scale") or xf.AddScaleOp()))
                self._ops.append(ops_row)
        self.park_all()

    def _set(self, n: int, i: int, pos, quat_wxyz, scale_xy: float):
        if self.fabric:
            import usdrt
            m = usdrt.Gf.Matrix4d().SetIdentity()
            m.SetTranslateOnly(usdrt.Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
            m.SetRotateOnly(usdrt.Gf.Quatd(float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])))
            m = usdrt.Gf.Matrix4d().SetIdentity().SetScale(usdrt.Gf.Vec3d(float(scale_xy), float(scale_xy), 1.0)) * m
            self._fh.set_world_xform(self._rt_paths[n][i], m)
        else:
            from pxr import Gf
            t, o, s = self._ops[n][i]
            t.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
            q = Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])))
            o.Set(q if o.GetPrecision() == o.PrecisionDouble else Gf.Quatf(q))
            s.Set(Gf.Vec3d(float(scale_xy), float(scale_xy), 1.0) if s.GetPrecision() == s.PrecisionDouble else Gf.Vec3f(float(scale_xy), float(scale_xy), 1.0))

    def _begin(self):
        if self.fabric:
            self._fh.update_world_xforms()

    def park_all(self):
        self._begin()
        for n in range(self.num_envs):
            for i in range(self.k):
                self._set(n, i, PARK_POS, (1.0, 0.0, 0.0, 0.0), 1.0)

    def place(self, n: int, discs_world) -> None:
        """Leaves of env `n` := the first `k` of `discs_world` (LeafDisc, WORLD frame); the rest parked."""
        self._begin()
        discs = tuple(discs_world)[: self.k]
        for i in range(self.k):
            if i < len(discs):
                d = discs[i]
                self._set(n, i, d.centre, occluders.disc_quat_wxyz(d.normal), float(d.radius_m) / self.r_max)
            else:
                self._set(n, i, PARK_POS, (1.0, 0.0, 0.0, 0.0), 1.0)

    def place_all(self, discs_world_per_env) -> None:
        """All envs in one Fabric pass (one `update_world_xforms`)."""
        self._begin()
        for n, discs in enumerate(discs_world_per_env):
            discs = tuple(discs or ())[: self.k]
            for i in range(self.k):
                if i < len(discs):
                    d = discs[i]
                    self._set(n, i, d.centre, occluders.disc_quat_wxyz(d.normal), float(d.radius_m) / self.r_max)
                else:
                    self._set(n, i, PARK_POS, (1.0, 0.0, 0.0, 0.0), 1.0)
