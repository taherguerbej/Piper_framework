"""D2 amendment 3: the return is a RAMP toward q_best (per joint, <= --d2-ramp-rad per decision), not a step target. Apply after D2-1a."""
import pathlib
p = pathlib.Path("/mnt/data/isaac_so_arm101/scripts/rsl_rl/ap1_osc.py"); s = p.read_text()
old = """parser.add_argument("--d2-verify-steps", type=int, default=60)"""
new = old + """
parser.add_argument("--d2-ramp-rad", type=float, default=0.0,
                    help="D2 amendment 3: if > 0, the return command RAMPS from the pose at the last drive decision toward q_best by at most "
                         "this many rad per joint per decision (a step target saturates the wrist actuator on large moves; the arm falls to "
                         "its physical stop). 0 = the amendment-2 step command.")"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """            store_excluded = torch.zeros(N, dtype=torch.long, device=dev)      # amendment 2: qualifying claim frames refused for being outside the envelope"""
new = old + """
            q_ret_cmd = torch.zeros(N, 6, dtype=torch.float64, device=dev)     # amendment 3: the ramped return command"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """                            q_best = torch.where(returning[:, None], qb, q_best); best_fallback = returning & ~has_claim"""
new = old + """
                            q_ret_cmd = torch.where(returning[:, None], q_meas, q_ret_cmd)   # the ramp starts from where the arm is"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """                if AP2 and D2 and bool(returning.any()):
                    osc.q_cmd = torch.where(returning[:, None], q_best, osc.q_cmd)
                    a = torch.where(returning[:, None], (q_best - osc.c) / osc.s, a)"""
new = """                if AP2 and D2 and bool(returning.any()):
                    if args_cli.d2_ramp_rad > 0.0:
                        step_ = (q_best - q_ret_cmd).clamp(-args_cli.d2_ramp_rad, args_cli.d2_ramp_rad)
                        q_ret_cmd = torch.where(returning[:, None], q_ret_cmd + step_, q_ret_cmd); q_tgt = q_ret_cmd
                    else:
                        q_tgt = q_best
                    osc.q_cmd = torch.where(returning[:, None], q_tgt, osc.q_cmd)
                    a = torch.where(returning[:, None], (q_tgt - osc.c) / osc.s, a)"""
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s); print("amendment 3 ramp applied")
