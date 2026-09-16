"""D2 amendment 2 item 2: the BEST/fallback stores admit only frames inside the action envelope; excluded count logged. Apply AFTER the
as-registered run has finished (single source hash per run)."""
import pathlib
p = pathlib.Path("/mnt/data/isaac_so_arm101/scripts/rsl_rl/ap1_osc.py"); s = p.read_text()
old = """                            cval = ada.last_c_hat.double(); live_m = ~exited & torch.isfinite(cval)
                            _store_insert(bs_c, bs_k, bs_q, live_m & ada.last_claim, cval, k - 1, q_meas)
                            _store_insert(fs_c, fs_k, fs_q, live_m, cval, k - 1, q_meas)"""
new = """                            cval = ada.last_c_hat.double(); live_m = ~exited & torch.isfinite(cval)
                            # amendment 2: only frames whose joint vector is COMMANDABLE through the action envelope may enter a store
                            in_env = (((q_meas - osc.c) / osc.s).abs() <= 1.0).all(dim=1)
                            store_excluded += (live_m & ada.last_claim & ~in_env).long()
                            _store_insert(bs_c, bs_k, bs_q, live_m & ada.last_claim & in_env, cval, k - 1, q_meas)
                            _store_insert(fs_c, fs_k, fs_q, live_m & in_env, cval, k - 1, q_meas)"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """            verify_fire = torch.zeros(N, dtype=torch.bool, device=dev); verify_fire_k = torch.full((N,), -1, dtype=torch.long, device=dev)"""
new = old + """
            store_excluded = torch.zeros(N, dtype=torch.long, device=dev)      # amendment 2: qualifying claim frames refused for being outside the envelope"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """                      d2_return_reached=return_reached.cpu().numpy(), d2_verify_fire_k=verify_fire_k.cpu().numpy(),"""
new = """                      d2_return_reached=return_reached.cpu().numpy(), d2_verify_fire_k=verify_fire_k.cpu().numpy(), d2_store_excluded=store_excluded.cpu().numpy(),"""
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s); print("amendment 2 store filter applied")
