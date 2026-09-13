# Phase C environment design audit — 2026-09-13

**Verdict: the architecture is suitable for the registered E0 experiment, but the
implementation is not ready for unconditional confirmation or the full grid.**
Resolve the action mapping, finite-horizon PPO targets and policy-initialization
seed issues below first. These are not reasons to redesign the observation,
reward grid, stop rule or executor.

This is a source-level review of `APRecoverVecEnv`, its episode/observation helpers,
training and policy-evaluation entry points, the adapter reset path and the installed
RSL-RL runner/PPO. No training or Isaac rollout was launched. Main-repo sources were
not edited. The CPU probes execute extracted current source fragments, with hashes
and numerical results in
[probe.json](artifacts/phase_c_design_review_2026-09-13/probe.json).

## The environment we intend to confirm

| Component | Current design | Assessment |
|---|---|---|
| Problem | Direct-start RECOVER, one ray-placed leaf, initial visibility in [0.20, 0.90), fixed execution-feasibility strata | Appropriate restricted first experiment; not SEARCH/HIDDEN or full manipulation |
| Actor input | 17 fields × 4 frames = 68 dimensions: estimated bearing/range/confidence, claim/visibility estimate, latch/source flags, previous direction, wall projection ratio, stop state | Coherent partially observed input. No direct true visibility/target/leaf geometry in the actor row |
| Critic | Actor input plus 6 privileged fields: true visibility, true camera-frame bearing (3), normalized true range, true-CLEAR flag | Appropriate asymmetric actor–critic. Name the last field true-CLEAR; it is not the full claim-and-window stop predicate |
| Action | Two components specify a unit tangent direction; fixed amplitude 0.30 × V_MAX; norm ≤ 0.05 keeps previous direction | Clear comparison with scripted directions. No variable speed, stop action or right-arm policy |
| Executor | Shared `ap_osc.OSC`: wall projection, joint-rate/range constraints, pointing | E0 is intentionally retained. It uses privileged target geometry and has no inter-arm safety term |
| Right arm | REST pose, compensated nominal fixed command | Mechanically mobile under physics; not actively yielding through a coupled filter |
| Clock | 30 Hz, at most 300 transitions; stop at decision 300 is eligible before timeout | Appropriate finite-budget RECOVER task |
| Stop | Claim AND finite vf_hat in [0.90, 1.036], for 10 consecutive decisions | Correct deployable trigger. True visibility only labels the fired stop and supplies reward/critic data |
| Reward | w_dense × visibility improvement − w_time per transition; +1 for correct stop, zero extra terminal reward for false stop/timeout | Matches the frozen grid; no new term recommended |
| Reset | Reset only terminated envs, repeat new o_0 across the four frames, reset command/history references | Correct design; isolation and training-target handling need stronger end-to-end tests |

The 0.15/0.15/0.70 strata are **execution-feasibility strata**, not requested fractions
of HIDDEN/PARTIAL/CLEAR episodes. At N=1, rounding puts the sole env in the last
feasibility stratum. The visibility acceptance band still requires a partial view.

The actor does not observe remaining budget, joint configuration or right-arm state.
This is a deliberately partial-observation policy, not a fully observed finite-horizon
MDP. Four frames and the stop counter provide limited memory. Keep this frozen for
the first comparison; adding time/proprioception would be a separate design change.

## Findings that prevent unconditional confirmation

### 1. High — registered action clipping is not applied

`ap_rl_env.py:343-346` normalizes the raw Gaussian action directly. The runner calls
`env.step(actions)` directly; there is no `RslRlVecEnvWrapper` on this path to apply
the saved `clip_actions=1.0`. The joint-level clamp later in `step` is a different
operation. The evaluation branch in `ap1_osc.py:356-358` also uses the unclipped
actor mean.

CPU probe on the actual preprocessing fragment:

- Raw [2, 1] currently becomes [0.8944, 0.4472], heading 26.565 degrees.
- Clip to [−1, 1] first, then normalize: [0.7071, 0.7071], heading 45 degrees.
- Difference: **18.435 degrees**. Zero action correctly retains the old direction.

Training and evaluation currently agree with each other on this unregistered
mapping. Their path-equivalence test therefore cannot detect the contract mismatch.
Unit directions remain bounded and fixed-speed; the defect concerns the specified
raw action mapping, not an unbounded physical velocity.

**Recommended resolution:** implement one shared finite-input-checked function for
clip → dead-zone → normalize and call it in both training and policy evaluation.
Test saturated, unsaturated, zero, boundary and nonfinite inputs. Keep Gaussian
samples/log-probabilities in PPO as required by its existing action-wrapper convention;
apply the physical mapping at the environment boundary. If unclipped normalization
is preferred, record it explicitly as a contract amendment instead of claiming
`clip_actions` is in effect.

### 2. High — bucket C causes an implicit continuation value in PPO

`ap_rl_env.py:373,397` returns `time_outs=True` for the finite 300-transition
terminal outcome C. Installed `rsl_rl/algorithms/ppo.py:161-164` adds
`gamma * transition.values` to the reward for those rows. `transition.values`
was evaluated **before** the action, not at the terminal observation. The rollout
storage then cuts the GAE trace on `done`.

CPU probe of the actual PPO transition method: raw reward 0, value 10, gamma 0.99
becomes stored reward **9.9** with the timeout flag, and **0** without it.
Thus "terminal C has no extra terminal reward" does not by itself describe the
learning target currently stored. This bootstrap is conventional for an artificial
cutoff of a continuing task; it is not automatically correct for a finite-budget
task whose failure endpoint is decision 300.

**Recommended resolution:** treat A, B and C as true episode terminals for PPO
under the registered finite-budget interpretation. Retain C in statistics but do
not trigger timeout bootstrapping. If continuation bootstrapping is intended,
specify that objective explicitly, preserve pre-reset terminal observations and
justify the value used. Test the stored reward and return through PPO, not only
`ap_rl_episode.reward()` and the offline scorer.

### 3. Medium — the requested training seed does not own actor initialization

`train_ap.py:43` seeds Torch/NumPy with `training_seed` before constructing the
environment. During construction, `ap_rl_env.py:120` calls
`torch.manual_seed(scene_seed)` and subsequent reset draws consume the global RNG.
`train_ap.py:54` then constructs the runner/actor without restoring the training
seed. The installed runner does not reseed from the `seed` value in its config.

The runs still use different streams because their scene seeds differ; this does
not prove that all policy replicates are identical. It means the documented
training-seed/scene-seed separation is not implemented at network initialization.

**Recommended resolution:** after environment construction, seed model/optimizer
randomness immediately before constructing the runner. Keep the per-environment
scene generators independent. Test that a fixed training seed gives identical
initial actor weights when scene seed/reset workload changes, and that distinct
training seeds change weights. Separately audit whether global reset RNG draws
also perturb later policy sampling if stronger stream independence is claimed.

## Other gaps worth closing before a long run

- **Reset isolation evidence is narrower than the claim.** The pure episode rule
  matches 384/384 saved outcomes, but the live training-env vs harness smoke has
  exact stop-time-and-bucket agreement on 110/128, with one bucket flip. Test a
  forced partial reset and compare untouched envs' measured state, command targets,
  adapter history, OSC reference, stop counters, stack and reward baseline. Account
  separately for renderer-dependent perception differences; do not call everything
  bit-equivalent.
- **Retry exhaustion falls through into an episode.** `ap_rl_env.py:287-312` flags
  rejected starts after its retry budget and then initializes and logs them with
  the other starts. The observed F3 count was zero. Define the training behavior
  for this branch and test it; a flag alone does not make an invalid start valid.
  `reset_flagged` also stays set on later successful resets unless explicitly cleared.
- **Wall diagnostics accumulate indefinitely.** `ap_osc.py:84-88` appends seven CPU
  tensors each step; Phase C clears adapter diagnostics but never these lists.
  At N=128 and 48,000 steps, the 12 float64 values/env/step imply about 563 MiB of
  payload plus Python/tensor overhead. Use bounded summaries or streaming logs for
  training while preserving the finite harness trace mode.
- **Finite observations are not asserted on the training path.** Training calls
  `_row` directly, bypassing `ObsV1Online.step`'s all-finite assertion. `_row` handles
  missing vf_hat, but does not sanitize every bearing/range/confidence input. Add
  explicit shape/finite validation at the actor/action boundary and a fault test.
- **Reproducibility:** `train_ap.py` reuses output directories and appends episode
  logs while overwriting config/checkpoint files. A grid launcher must reject a
  nonempty run directory or implement an explicit, verified resume path.
- **Throughput units:** 2,400 vector steps at N=128 are 307,200 transitions. The
  reported 4.53 "env steps/s" is about 580 individual transitions/s. F3's 5.30
  seconds/iteration and approximate 53-hour grid estimate remain valid as measured
  on the current implementation; recheck cost after material fixes.

## Design choices to preserve

Keep E0 for the registered study; do not insert coupled yielding or a new clearance
reward here. Record policy penetration/creep against the comparators using a named,
consistent sphere model. This retains an evaluation experiment, not a claim of
safe deployment. The separate live-yield demo cannot qualify Phase C.

Keep the deployable (p) trigger, false stops terminal, unchanged CLEAR threshold,
fixed amplitude and the registered reward grid. True visibility is allowed in
reward and critic; it must not decide when to fire the stop. Current code respects
that separation. The dense reward telescopes only as an **undiscounted** sum;
with gamma 0.99 it changes preferences over trajectories, as expected for the
registered shaping ablation. Do not call it policy-invariant shaping.

## Confirmation gate

1. Resolve the three ranked findings and record any necessary amendments.
2. Run source-level action, PPO terminal-return and seed-isolation regressions.
3. Run one bounded training-env smoke covering partial resets, forced timeout,
   stop-at-300 and retry exhaustion; keep all outputs and check actor observations.
4. Repeat the policy-evaluation path check and the existing no-op/episode/observation
   checks after fixes. Compare training and harness paths with realistic renderer
   tolerances, while requiring exact control-state isolation.
5. Only then confirm Phase C and schedule the registered grid. Preserve F3 as
   historical timing/path evidence; do not present it as validation of corrected code.

Probe reproduction, CPU only:

```bash
cd /mnt/data/oscbf-piper-fork
env -u PYTHONPATH /mnt/data/isaac_so_arm101/.venv/bin/python \
  artifacts/phase_c_design_review_2026-09-13/probe.py
```
