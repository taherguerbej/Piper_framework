"""Controlled A/B/C-at-300 check using the real VecEnv.step and async resets.

Inject only the post-physics perception and true visibility for one transition.
The production termination, reward, observation and reset code remains in use.
"""
import numpy as np
import torch
import ap_rl_episode as E


def check_boundary(venv, action_source, w_dense, w_time):
    n = venv.num_envs
    if n < 3:
        raise ValueError('Boundary confirmation requires at least three environments')
    case = np.arange(n) % 3
    expected_bucket = np.array([E.A if c == 0 else E.B if c == 1 else E.C for c in case], dtype=object)
    injected_vf = np.where(case == 0, .95, np.where(case == 1, .85, .75))
    before = venv.vf_prev.detach().cpu().numpy().copy()
    n_res_before = venv.n_resets
    with torch.inference_mode():
        venv.k[:] = 299
    venv.run[:] = np.where(case == 2, 8, 9)
    venv.stop_run[:] = venv.run
    original_step, original_vf, original_reward = venv.env.step, venv._vf_now, E.reward
    captured = {}
    injected = False

    def step_with_perception(actions):
        result = original_step(actions)
        venv.ada.last_vf_hat[:] = .95
        venv.ada.last_claim[:] = True
        return result

    def vf_once(*args, **kwargs):
        nonlocal injected
        if injected:
            return original_vf(*args, **kwargs)
        injected = True
        return torch.as_tensor(injected_vf, dtype=torch.float64, device=venv.device)

    def record_reward(vf_prev, vf_next, wd, wt, terminal_bucket=None):
        captured['bucket'] = np.asarray(terminal_bucket).copy()
        captured['vf_terminal'] = np.asarray(vf_next).copy()
        return original_reward(vf_prev, vf_next, wd, wt, terminal_bucket)

    try:
        venv.env.step, venv._vf_now, E.reward = step_with_perception, vf_once, record_reward
        obs, reward, done, extras = venv.step(action_source(venv.k.cpu().numpy()))
    finally:
        venv.env.step, venv._vf_now, E.reward = original_step, original_vf, original_reward
    expected_reward = (w_dense * (injected_vf - before) - w_time + (case == 0)).astype(np.float32)
    actual_reward = reward.detach().cpu().numpy()
    checks = {
        'boundary exercises nonempty A, B and C groups': all(np.any(case == c) for c in range(3)),
        'nine hot + hot at 300 stops as A/B; eight + hot remains C': np.array_equal(captured['bucket'], expected_bucket),
        'every A/B/C row done at decision 300': bool((done == 1).all()),
        'no bootstrap for any A/B/C row': not bool(extras['time_outs'].any()),
        'terminal rewards match full-precision rule exactly': np.array_equal(actual_reward, expected_reward),
        'terminal true visibility captured before reset': np.array_equal(captured['vf_terminal'], injected_vf),
        'all A/B/C rows asynchronously reset to k=0': bool((venv.k == 0).all()) and venv.n_resets == n_res_before+n,
        'post-terminal frame stacks contain only new o_0': bool(all(torch.equal(venv.stack[:, i], venv.stack[:, 0]) for i in range(venv.stack.shape[1]))),
        'post-terminal actor observations finite': bool(torch.isfinite(obs['policy']).all()),
    }
    return dict(checks={k: bool(v) for k,v in checks.items()},
                cases=expected_bucket.tolist(), buckets=captured['bucket'].tolist(),
                terminal_vf=injected_vf.tolist(), reward=actual_reward.tolist(), expected_reward=expected_reward.tolist(),
                scope='Controlled perception/visibility inputs; real VecEnv.step, reward and resets. Not vision accuracy.')
