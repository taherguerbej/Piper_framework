"""STEP37 demo composer: per condition, one MP4 (row 1 = A reference, row 2 = B student, one column per
env, shared step counter), one contact sheet (A and B at the same event steps), the per-env printout
(print, not gate) and the divergence frames. Pure PIL/numpy/imageio; no Isaac.

    env -u PYTHONPATH .venv/bin/python scripts/rsl_rl/v5s_demo_compose.py --root p3_results/v5s_noise/demo_step37
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 16)
FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 18)
T_NONE, T_RANGE, FRUSTUM = 0.10, 0.90, 52.640
CAM_W, CAM_H, UP, SCENE_W, GAP = 224, 126, 2, 336, 8
TILE_W, TILE_H = CAM_W * UP + 6 + SCENE_W, CAM_H * UP + 46


def load(root, cond, mode):
    d = root / "frames" / f"{cond}_{mode}"
    z = np.load(d / "metrics.npz")
    return d, {k: z[k] for k in z.files}


def events(M, cond):
    """Per env: (label, step) list from B's rollout (caller passes B or A)."""
    T, N = M["theta"].shape
    ev = []
    for n in range(N):
        th, c, infr = M["theta"][:, n], M["c_hat"][:, n], M["in_fr"][:, n] > 0.5
        e = [("step 0", 0)]
        f90 = np.where(c >= T_RANGE)[0]
        e.append(("first c>=0.90", int(f90[0]) if len(f90) else None))
        e.append(("tightest theta", int(np.argmin(th))))
        # student-loss moments (B only has them; A's c_hat is the unfed student's, same meaning)
        pri = np.where(c < T_NONE)[0]
        if len(pri):
            back = np.where(c[pri[0]:] >= T_NONE)[0]
            e += [("first PRIOR (c<0.10)", int(pri[0])), ("back to LIVE", int(pri[0] + back[0]) if len(back) else None)]
        else:
            e += [("first PRIOR (c<0.10)", None), ("back to LIVE", None)]
        if cond == "moving":
            acq = np.where(infr)[0]
            exit_t = mid = reacq = None
            if len(acq):
                out = np.where(~infr[acq[0]:])[0]
                if len(out):
                    exit_t = int(acq[0] + out[0])
                    back = np.where(infr[exit_t:])[0]
                    reacq = int(exit_t + back[0]) if len(back) else None
                    mid = int((exit_t + (reacq if reacq is not None else T - 1)) // 2)
            e += [("frustum exit", exit_t), ("mid-gap", mid), ("reacquisition", reacq)]
        ev.append(e)
    return ev


def tile_of(row_img, n):
    x = n * (TILE_W + GAP)
    return row_img.crop((x, 0, x + TILE_W, TILE_H))


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--root", required=True)
    P.add_argument("--fps", type=int, default=15)
    P.add_argument("--divergence-steps", type=int, default=30)
    P.add_argument("--sheets-only", action="store_true")
    P.add_argument("--scale", type=float, default=1.0, help="video frame scale (0.5 -> under the 30 MiB upload limit)")
    P.add_argument("--video-suffix", default="")
    P.add_argument("--video-only", action="store_true")
    a = P.parse_args()
    root = Path(a.root)
    report = {}
    for cond in ("static", "moving"):
        dA, MA = load(root, cond, "A"); dB, MB = load(root, cond, "B")
        T, N = MA["theta"].shape
        # ---------------- video
        first = Image.open(dA / "0000.jpg")
        W = first.width; H = 2 * TILE_H + 36 + 8
        Wp, Hp = ((W + 15) // 16) * 16, ((H + 15) // 16) * 16
        Ws, Hs = (int(Wp * a.scale) // 16) * 16, (int(Hp * a.scale) // 16) * 16
        vid = root / f"demo_{cond}{a.video_suffix}.mp4"
        if a.sheets_only:
            print(f"[video] skipped (sheets-only) {vid}")
        else:
          wr = imageio.get_writer(str(vid), fps=a.fps, codec="libx264", quality=7, macro_block_size=16, ffmpeg_params=["-pix_fmt", "yuv420p"])
          for t in range(T):
            fr = Image.new("RGB", (Wp, Hp), (18, 18, 18))
            d = ImageDraw.Draw(fr)
            d.text((6, 8), f"{cond.upper()}   step {t:4d} / {T}      row 1 = A reference (privileged bearing, student unfed)      row 2 = B student-fed (LIVE / PRIOR)   "
                            f"white + = GT keypoint, gold + = student keypoint, green = command box", fill=(255, 255, 255), font=FONT_B)
            fr.paste(Image.open(dA / f"{t:04d}.jpg"), (0, 36)); fr.paste(Image.open(dB / f"{t:04d}.jpg"), (0, 36 + TILE_H + 8))
            if a.scale != 1.0:
                fr = fr.resize((Ws, Hs), Image.BILINEAR)
            wr.append_data(np.asarray(fr))
          wr.close()
          print(f"[video] {vid}  {T} frames {Ws}x{Hs} @ {a.fps} fps  {vid.stat().st_size/2**20:.1f} MiB")
        if a.video_only:
            continue
        # ---------------- contact sheet (events from B, fallback A)
        evB, evA = events(MB, cond), events(MA, cond)
        cols = [e[0] for e in evB[0]]
        sc = 0.6
        tw, th = int(TILE_W * sc), int(TILE_H * sc)
        sheet = Image.new("RGB", (len(cols) * (tw + 6) + 130, N * 2 * (th + 4) + 40), (18, 18, 18))
        ds = ImageDraw.Draw(sheet)
        for j, cname in enumerate(cols):
            ds.text((130 + j * (tw + 6), 8), cname, fill=(255, 255, 255), font=FONT_B)
        for n in range(N):
            for r, (mode, dd, ev) in enumerate((("A", dA, evA), ("B", dB, evB))):
                y = 40 + (2 * n + r) * (th + 4)
                ds.text((6, y + th // 2 - 10), f"env {n}  {mode}", fill=(255, 200, 0) if mode == "B" else (60, 200, 255), font=FONT_B)
                for j, (cname, t) in enumerate(evB[n]):
                    if t is None and mode == "A":
                        t = evA[n][j][1]
                    x = 130 + j * (tw + 6)
                    if t is None:
                        ds.text((x + 10, y + th // 2), "(no such event)", fill=(150, 150, 150), font=FONT); continue
                    im = tile_of(Image.open(dd / f"{t:04d}.jpg"), n).resize((tw, th), Image.BILINEAR)
                    sheet.paste(im, (x, y)); ds.text((x + 4, y + th - 20), f"t={t}", fill=(255, 255, 255), font=FONT)
        sheet.save(root / f"contact_{cond}.png")
        print(f"[sheet] {root / f'contact_{cond}.png'}  events per env (B): " + "; ".join(
            f"env{n}: " + ", ".join(f"{c}={t}" for c, t in evB[n]) for n in range(N)))
        # ---------------- printout
        rows = []
        print(f"\n[{cond}] per env, A vs B  (steps = 30 Hz policy steps; theta = true bearing error)")
        print(f"  {'env':>3} | {'steps->th<15  A / B':>22} | {'mean th after   A / B':>22} | {'max th after 1st LIVE A / B':>28} | {'B LIVE frac':>11} | {'inter-arm min  A / B':>20}")
        div = []
        for n in range(N):
            def s15(M):
                w = np.where(M["theta"][:, n] < 15.0)[0]; return int(w[0]) if len(w) else None
            def mean_after(M, t):
                return float(M["theta"][t:, n].mean()) if t is not None else float("nan")
            def first_live(M):
                w = np.where(M["c_hat"][:, n] >= T_NONE)[0]; return int(w[0]) if len(w) else None
            def max_after(M, t):
                return float(M["theta"][t:, n].max()) if t is not None else float("nan")
            sA, sB = s15(MA), s15(MB); lA, lB = first_live(MA), first_live(MB)
            r = {"env": n, "steps_to_15_A": sA, "steps_to_15_B": sB, "mean_theta_after_A": mean_after(MA, sA), "mean_theta_after_B": mean_after(MB, sB),
                 "max_theta_after_first_live_A": max_after(MA, lA), "max_theta_after_first_live_B": max_after(MB, lB),
                 "B_live_frac": float((MB["c_hat"][:, n] >= T_NONE).mean()), "B_claim_frac": float((MB["c_hat"][:, n] >= T_RANGE).mean()),
                 "inter_arm_min_A": float(MA["inter_arm"][:, n].min()), "inter_arm_min_B": float(MB["inter_arm"][:, n].min()),
                 "B_adapter_bearing_err_deg_median": float(np.median(MB["b_err"][:, n])), "B_adapter_bearing_err_deg_p95": float(np.percentile(MB["b_err"][:, n], 95)),
                 "first_live_A": lA, "first_live_B": lB}
            rows.append(r)
            f = lambda x: "never" if x is None else f"{x}"
            print(f"  {n:>3} | {f(sA):>9} / {f(sB):<10} | {r['mean_theta_after_A']:9.2f} / {r['mean_theta_after_B']:<10.2f} | "
                  f"{r['max_theta_after_first_live_A']:12.1f} / {r['max_theta_after_first_live_B']:<13.1f} | {r['B_live_frac']:11.3f} | {r['inter_arm_min_A']:8.3f} / {r['inter_arm_min_B']:<9.3f}")
            # divergence rule
            worse = (sB is None and sA is not None) or (sA is not None and sB is not None and sB - sA > a.divergence_steps)
            if worse:
                dth = MB["theta"][:, n] - MA["theta"][:, n]
                w = np.where(dth > 5.0)[0]
                t = int(w[0]) if len(w) else (sA if sA is not None else 0)
                div.append((n, t, sA, sB))
                pair = Image.new("RGB", (2 * TILE_W + 20, TILE_H + 40), (18, 18, 18))
                dp = ImageDraw.Draw(pair)
                dp.text((6, 6), f"{cond} env {n}: B diverges from A at step {t}  (steps-to-15deg: A {f(sA)}, B {f(sB)})   left = A, right = B", fill=(255, 255, 255), font=FONT_B)
                pair.paste(tile_of(Image.open(dA / f"{t:04d}.jpg"), n), (0, 40)); pair.paste(tile_of(Image.open(dB / f"{t:04d}.jpg"), n), (TILE_W + 20, 40))
                pair.save(root / f"divergence_{cond}_env{n}_step{t}.png")
        if div:
            for n, t, sA, sB in div:
                print(f"  DIVERGENCE: env {n} -- B's steps-to-15deg exceeds A's by > {a.divergence_steps} (A {sA}, B {sB}); frame at step {t}: divergence_{cond}_env{n}_step{t}.png")
        else:
            print(f"  no env where B's steps-to-15deg exceeds A's by > {a.divergence_steps} steps")
        print(f"  B adapter bearing error vs true (deg), median per env: {[round(r['B_adapter_bearing_err_deg_median'], 2) for r in rows]}; "
              f"B claim (c>=0.90) frac: {[round(r['B_claim_frac'], 3) for r in rows]}")
        report[cond] = {"rows": rows, "events_B": {str(n): evB[n] for n in range(N)}, "divergence": div, "video": str(vid), "frames": int(T)}
    (root / "compose_report.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
