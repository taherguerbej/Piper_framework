"""Phase C — a picture gallery of the AP RECOVER environment (`APRecoverVecEnv`, PHASE_B_PREREG §4, E0): what the policy
will be trained in, seen from two third-person cameras and through the wrist camera it actually observes.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasec_scene_gallery.py --num-envs 4 --scene-seed 22345 \
      --steps 150 --every 25 --outdir p3_results/phaseC/scene_gallery_seed22345

Diagnostic only: no measurement, no gate, nothing frozen is touched. The env is built exactly as train_ap.py builds it
(same class, same constants); the ONLY addition is two extra TiledCamera sensors per env (`third_cam`, `top_cam`), which
render but are read by nothing in the loop. The scene seed defaults to a VALIDATION seed (PHASE_B §8: the benchmark
scenes are not rendered before the confirmatory run). The drive is the circle heading (phi = 0.3·k·dt, the smoke's D1).
Writes frames/<envNNN>_k<KKKK>_{third,top,wrist,depth}.png, sheet_start.png (every env at k = 0), sheet_timeline.png
(the lowest-start-vf env across the captures), and gallery.json (the numbers printed on the frames).

  --live: the same env, not headless -- the Isaac viewer window on $DISPLAY with the viewport parked on one env, plus a matplotlib
  window with that env's wrist camera and the numbers, paced to real time x --slow (ap1_osc.py --viewer's pattern). ESC stops.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time, traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--scene-seed", type=int, default=22345)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--every", type=int, default=25)
parser.add_argument("--outdir", required=True)
parser.add_argument("--live", action="store_true",
                    help="the Isaac viewer on $DISPLAY (viewport parked on --watch-env) + a matplotlib wrist-camera window, paced to real "
                         "time x --slow; ESC in the wrist window stops; no sheets are written")
parser.add_argument("--slow", type=float, default=2.0, help="--live: real-time slow-down factor")
parser.add_argument("--watch-env", default="lowest", help="--live: 'lowest' = the lowest-start-vf env, or an env id")
parser.add_argument("--hold-s", type=float, default=30.0, help="--live: seconds the windows stay open after the last step, then exit")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(); args.headless = not args.live; args.enable_cameras = True
assert args.scene_seed not in (12345, 12346, 12347), "benchmark scenes are not rendered before the confirmatory run (PHASE_B §8)"
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
import v5s_student_adapter as sa  # noqa: E402
from ap_rl_env import APRecoverVecEnv, START_STRATA  # noqa: E402
import ap_rl_episode as E  # noqa: E402

# ---- the two extra cameras (per env, relative to the env origin); a tighter framing than ap1_osc.py --viewer's (1.15, -1.0, 0.85).
VIEWS = {"third": dict(eye=(0.80, -0.62, 0.55), lookat=(0.20, -0.12, 0.28), focal=18.0),     # ~60 deg HFOV, 0.83 m out
         "top":   dict(eye=(-0.15, -0.12, 1.15), lookat=(0.20, -0.12, 0.30), focal=18.0)}
THIRD_W, THIRD_H = 640, 480


def look_at_quat_world(eye, lookat):
    """(w, x, y, z) for TiledCameraCfg.OffsetCfg(convention="world"): forward +X, up +Z."""
    f = np.asarray(lookat, np.float64) - np.asarray(eye, np.float64); f /= np.linalg.norm(f)
    l = np.cross([0.0, 0.0, 1.0], f); l /= np.linalg.norm(l)                       # left = z_up x forward
    u = np.cross(f, l)
    R = np.stack([f, l, u], axis=1)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s; x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


_OrigRenderEnv = sa.RenderEnv


class GalleryRenderEnv(_OrigRenderEnv):
    """RenderEnv + the two gallery cameras. Nothing in the loop reads them."""

    def __init__(self, cfg, **kw):
        for name, v in VIEWS.items():
            setattr(cfg.scene, f"{name}_cam", TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/" + f"{name}_cam", update_period=0.0, width=THIRD_W, height=THIRD_H, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=v["focal"], horizontal_aperture=20.955, clipping_range=(0.05, 20.0)),
                offset=TiledCameraCfg.OffsetCfg(pos=v["eye"], rot=look_at_quat_world(v["eye"], v["lookat"]), convention="world")))
        super().__init__(cfg, **kw)


sa.RenderEnv = GalleryRenderEnv        # ap_rl_env resolves sa.RenderEnv at call time

FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)


def depth_to_img(d, near=0.10, far=1.50):
    d = np.asarray(d, np.float64); ok = np.isfinite(d) & (d > 0)
    g = np.zeros(d.shape, np.uint8)
    g[ok] = (255 * (1.0 - np.clip((d[ok] - near) / (far - near), 0, 1))).astype(np.uint8)
    return np.stack([g, g, g], -1)


def grab(venv):
    sc = venv.env.scene
    out = {}
    for name in VIEWS:
        out[name] = sc[f"{name}_cam"].data.output["rgb"][..., :3].cpu().numpy().copy()
    out["wrist"] = sc["wrist_cam"].data.output["rgb"][..., :3].cpu().numpy().copy()
    out["depth"] = sc["wrist_cam"].data.output["distance_to_image_plane"].squeeze(-1).cpu().numpy().copy()
    return out


def numbers(venv, k_np):
    a = venv.ada
    p_cam, cos_a, _ = venv._mdp.camera_target_geometry(venv.env, **venv.CAM)
    rng = p_cam.double().norm(dim=-1).cpu().numpy()
    return dict(k=k_np.tolist(), vf_true=venv.vf_prev.cpu().numpy().tolist(), vf_hat=a.last_vf_hat.cpu().numpy().tolist(),
                claim=a.last_claim.cpu().numpy().astype(int).tolist(), c_hat=a.last_c_hat.cpu().numpy().tolist(),
                range_m=rng.tolist(), in_cone=(cos_a > venv.COS_FOV).cpu().numpy().astype(int).tolist(),
                stop_run=venv.run.tolist(), latched=a.latched.cpu().numpy().astype(int).tolist(),
                stratum=venv.want_stratum.tolist(), start_vf=venv.start_vf.cpu().numpy().tolist(),
                dir=venv.dirs.cpu().numpy().tolist())


def label(im, lines, bold_first=True):
    im = im.copy(); dr = ImageDraw.Draw(im)
    y = 4
    for i, s in enumerate(lines):
        f = FONT_B if (i == 0 and bold_first) else FONT
        w = dr.textlength(s, font=f); dr.rectangle([2, y - 1, 6 + w, y + 18], fill=(0, 0, 0))
        dr.text((4, y), s, fill=(255, 255, 255), font=f); y += 20
    return im


def panel(fr, num, n, k, title):
    """One env at one capture: [third | top] over [wrist rgb x2 | depth x2] with the numbers."""
    reg = "CLEAR" if num["vf_true"][n] >= E.CLEAR else "PARTIAL"
    l1 = f"env {n}  k={k}  {reg}  vf_true {num['vf_true'][n]:.2f}  (start {num['start_vf'][n]:.2f}, stratum {num['stratum'][n]})"
    l2 = (f"student: vf_hat {num['vf_hat'][n]:.2f}  c_hat {num['c_hat'][n]:.2f}  claim {num['claim'][n]}  latched {num['latched'][n]}  "
          f"stop_run {num['stop_run'][n]}/10")
    l3 = f"range {num['range_m'][n]*100:.0f} cm  in_cone {num['in_cone'][n]}  dir ({num['dir'][n][0]:+.2f}, {num['dir'][n][1]:+.2f})"
    third = label(Image.fromarray(fr["third"][n]), [title, l1, l2, l3])
    top = label(Image.fromarray(fr["top"][n]), ["top view (same instant)"], bold_first=False)
    W = fr["wrist"].shape[2]; H = fr["wrist"].shape[1]; UP = 2
    wr = label(Image.fromarray(fr["wrist"][n]).resize((W * UP, H * UP), Image.NEAREST), [f"wrist RGB {W}x{H} (what the student sees)"], bold_first=False)
    dp = label(Image.fromarray(depth_to_img(fr["depth"][n])).resize((W * UP, H * UP), Image.NEAREST), ["wrist depth 0.10-1.50 m"], bold_first=False)
    row1 = Image.new("RGB", (THIRD_W * 2 + 4, THIRD_H), (40, 40, 40)); row1.paste(third, (0, 0)); row1.paste(top, (THIRD_W + 4, 0))
    row2 = Image.new("RGB", (THIRD_W * 2 + 4, H * UP), (40, 40, 40)); row2.paste(wr, (0, 0)); row2.paste(dp, (W * UP + 4, 0))
    out = Image.new("RGB", (THIRD_W * 2 + 4, THIRD_H + H * UP + 4), (40, 40, 40)); out.paste(row1, (0, 0)); out.paste(row2, (0, THIRD_H + 4))
    return out


def stack_v(ims, gap=8):
    W = max(i.width for i in ims); H = sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (W, H), (20, 20, 20)); y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height + gap
    return out


def main():
    out = ROOT / args.outdir; (out / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    venv = APRecoverVecEnv(num_envs=args.num_envs, device=args.device, scene_seed=args.scene_seed, w_dense=0.0, w_time=0.0)   # w_dense 0: reward is exactly the A indicator
    N = venv.num_envs; dt = venv.dt
    print(f"[gallery] env built in {time.perf_counter() - t0:.0f} s; N {N}; start vf {np.round(venv.start_vf.cpu().numpy(), 3).tolist()}; "
          f"strata {venv.want_stratum.tolist()}; env origins {np.round(venv.env.scene.env_origins.cpu().numpy(), 2).tolist()}", flush=True)
    # scene facts worth printing once
    rp = venv.robot.data.joint_pos[:, venv.right_dof].cpu().numpy()[0]
    print(f"[gallery] right arm (static, REST) q = {np.round(rp, 3).tolist()}", flush=True)
    for n in range(N):
        discs = venv.env.ap0_discs_w[n]
        print(f"[gallery] env {n}: leaf discs {[(np.round(np.asarray(d.centre) - venv.env.scene.env_origins[n].cpu().numpy(), 3).tolist(), round(float(d.radius_m), 3)) for d in discs]}"
              f"  leaf_ray_ok {venv.env.ap0_leaf_ray_ok[n]}  accepted at vf {venv.env.ap0_leaf_ray_vf[n]:.3f}", flush=True)
    caps = {}; nums = {}
    k_np = venv.k.cpu().numpy()
    caps[0] = grab(venv); nums[0] = numbers(venv, k_np)
    events = []
    view = None
    if args.live:
        import matplotlib; matplotlib.use("TkAgg", force=True)
        import matplotlib.pyplot as plt
        n_w = int(np.argmin(venv.start_vf.cpu().numpy())) if args.watch_env == "lowest" else int(args.watch_env)
        o = venv.env.scene.env_origins[n_w].cpu().numpy()
        eye = np.array([1.05, -0.85, 0.70]); lookat = np.array(VIEWS["third"]["lookat"])
        venv.env.sim.set_camera_view(tuple((eye + o).tolist()), tuple((lookat + o).tolist()))
        plt.ion(); vfig, vax = plt.subplots(figsize=(9.0, 5.6)); vax.axis("off")
        view = {"esc": False, "env": n_w, "im": None, "t_wall": None, "fig": vfig, "ax": vax, "plt": plt}
        vfig.canvas.mpl_connect("key_press_event", lambda e: view.__setitem__("esc", True) if e.key == "escape" else None)
        vfig.canvas.mpl_connect("close_event", lambda e: view.__setitem__("esc", True))
        try: vfig.canvas.manager.set_window_title(f"AP RECOVER env (Phase C) -- wrist camera, env {n_w}   [ESC stops]")
        except Exception: pass
        print(f"[gallery] LIVE on {os.environ.get('DISPLAY')}: viewport parked on env {n_w} (start vf {float(venv.start_vf[n_w]):.2f}); "
              f"real time x {args.slow}; {args.steps} steps = {args.steps * dt:.0f} s sim = {args.steps * dt * args.slow:.0f} s wall; ESC stops.", flush=True)

    def view_update(kk):
        n = view["env"]; fr = grab(venv); num = numbers(venv, venv.k.cpu().numpy())
        W = fr["wrist"].shape[2]; H = fr["wrist"].shape[1]
        im = np.asarray(label(Image.fromarray(fr["wrist"][n]).resize((W * 4, H * 4), Image.NEAREST), [
            f"env {n}  k={int(num['k'][n])}  {'CLEAR' if num['vf_true'][n] >= E.CLEAR else 'PARTIAL'}  vf_true {num['vf_true'][n]:.2f}  (start {num['start_vf'][n]:.2f})",
            f"student: vf_hat {num['vf_hat'][n]:.2f}  c_hat {num['c_hat'][n]:.2f}  claim {num['claim'][n]}  latched {num['latched'][n]}  stop_run {num['stop_run'][n]}/10",
            f"range {num['range_m'][n] * 100:.0f} cm  in_cone {num['in_cone'][n]}  dir ({num['dir'][n][0]:+.2f}, {num['dir'][n][1]:+.2f})   circle drive, real time x {args.slow}"]))
        if view["im"] is None:
            view["im"] = view["ax"].imshow(im)
        else:
            view["im"].set_data(im)
        view["fig"].canvas.draw_idle(); view["fig"].canvas.flush_events()

    if view is not None:
        view_update(0); view["t_wall"] = time.perf_counter()
    for t in range(args.steps):
        k_np = venv.k.cpu().numpy()
        phi = 0.3 * k_np * dt
        act = torch.tensor(np.stack([np.cos(phi), np.sin(phi)], 1), dtype=torch.float32, device=venv.device)
        obs, rew, dones, extras = venv.step(act)
        d = dones.cpu().numpy()
        for n in np.where(d > 0)[0]:
            b = "TIMEOUT" if bool(extras["time_outs"][n]) else ("CORRECT_STOP" if float(rew[n]) >= 1.0 else "FALSE_STOP")
            events.append(dict(t=t + 1, env=int(n), bucket=b)); print(f"[gallery] t={t + 1}: env {n} episode ended {b} -> async reset", flush=True)
        kk = t + 1
        if view is not None:
            view_update(kk)
            if view["esc"]:
                print(f"[gallery] LIVE stopped at step {kk} (ESC)", flush=True); sys.stdout.flush(); os._exit(0)
            lag = view["t_wall"] + kk * dt * args.slow - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
            continue
        if kk % args.every == 0 or kk == args.steps:
            caps[kk] = grab(venv); nums[kk] = numbers(venv, venv.k.cpu().numpy())
    print(f"[gallery] {args.steps} steps in {time.perf_counter() - t0:.0f} s total", flush=True)
    if view is not None:
        print(f"[gallery] LIVE rollout done; windows stay open {args.hold_s:.0f} s (ESC closes sooner)", flush=True)
        t_end = time.perf_counter() + args.hold_s
        while time.perf_counter() < t_end and not view["esc"]:
            view["fig"].canvas.flush_events(); venv.env.sim.render(); time.sleep(0.05)
        venv.close(); return
    # frames + sheets
    for kk, fr in caps.items():
        for n in range(N):
            Image.fromarray(fr["third"][n]).save(out / "frames" / f"env{n:03d}_k{kk:04d}_third.png")
            Image.fromarray(fr["top"][n]).save(out / "frames" / f"env{n:03d}_k{kk:04d}_top.png")
            Image.fromarray(fr["wrist"][n]).save(out / "frames" / f"env{n:03d}_k{kk:04d}_wrist.png")
            Image.fromarray(depth_to_img(fr["depth"][n])).save(out / "frames" / f"env{n:03d}_k{kk:04d}_depth.png")
    title = f"AP RECOVER env (Phase C, E0)  seed {args.scene_seed}  K=1 ray leaf  circle drive"
    stack_v([panel(caps[0], nums[0], n, 0, title if n == 0 else "") for n in range(N)]).save(out / "sheet_start.png")
    n_lo = int(np.argmin(venv.start_vf.cpu().numpy())) if not events else int(np.argmin(nums[0]["start_vf"]))
    ks = sorted(caps)
    stack_v([panel(caps[kk], nums[kk], n_lo, int(nums[kk]["k"][n_lo]), f"{title}  [env {n_lo} @ {kk} steps]") for kk in ks]).save(out / "sheet_timeline.png")
    (out / "gallery.json").write_text(json.dumps(dict(args=vars(args), views=VIEWS, captures={str(k): v for k, v in nums.items()}, events=events,
                                                      right_q=rp.tolist(), start_vf=venv.start_vf.cpu().numpy().tolist()), indent=1, default=str))
    print(f"[gallery] wrote {out}/sheet_start.png, sheet_timeline.png (env {n_lo}), {4 * N * len(caps)} frames, gallery.json", flush=True)
    venv.close()


try:
    main()
except BaseException:
    traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
sys.stdout.flush()
app.close()
os._exit(0)
