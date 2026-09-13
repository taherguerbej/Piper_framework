"""Phase C: the evaluation path is consistent — the actions the harness's `--driver policy` executed equal the actor applied
OFFLINE to the observations the same cell logged (obs_v1.npz, frame stack 4 filled with o_0), on every driving row. CPU only.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasec_policy_path_check.py <cell run with --driver policy> <model_I.pt>
"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_ap_obs_spec_v1 import FRAME_STACK, OBS_DIM
from ap_rl_action import direction_from_action          # the ONE mapping (PHASE_B §8, 2026-09-13)
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

cell, ck = Path(sys.argv[1]), Path(sys.argv[2])
rc = json.loads((ck.parent / "runner_cfg.json").read_text()); pc = {k: v for k, v in rc["policy"].items() if k != "class_name"}
dummy = TensorDict({"policy": torch.zeros(1, OBS_DIM * FRAME_STACK), "critic": torch.zeros(1, 6)}, batch_size=[1])
net = ActorCritic(dummy, rc["obs_groups"], 2, **pc); net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]); net.eval()
X = np.load(cell / "obs_v1.npz")["X"]; z = np.load(cell / "ap2.npz"); dirs = z["dirs"]; amp = z["amp"]
T1, N, _ = X.shape; T = dirs.shape[0]
stack = np.repeat(X[0][:, None, :], FRAME_STACK, 1); d_prev = torch.zeros(N, 2, dtype=torch.float64); d_prev[:, 0] = 1.0
err = []; n_dead = 0
with torch.inference_mode():
    for k in range(T):
        if k > 0:
            stack = np.roll(stack, -1, 1); stack[:, -1] = X[k]
        a2 = net.act_inference(TensorDict({"policy": torch.as_tensor(stack.reshape(N, -1), dtype=torch.float32)}, batch_size=[N])).double()
        n_dead += int((a2.norm(dim=-1) <= 0.05).sum())
        d_prev = direction_from_action(a2, d_prev); d_off = d_prev.numpy()
        m = amp[k] > 0
        if m.any():
            err.append(np.abs(d_off[m] - dirs[k][m]).max(1))
err = np.concatenate(err)
print(json.dumps({"cell": str(cell), "driving_rows": int(err.size), "max_abs_dir_diff": float(err.max()), "p99": float(np.percentile(err, 99)),
                  "rows_within_1e-5": float(np.mean(err < 1e-5)), "dead_zone_rows": n_dead,
                  "PASS": bool(np.mean(err < 1e-5) > 0.999)}, indent=1))
