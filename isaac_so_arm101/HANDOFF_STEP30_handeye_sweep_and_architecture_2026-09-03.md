# STEP 30 — hand-eye sweep on the world hold (**flat to 20°, rescues V9**), the acquisition finding, and a critique of the three-regime architecture

Read-only on the policy. 28 sweep evals + 1 refill + 2 repro/diagnostic evals + 2 acquisition
evals, ~30 min wall-clock total. No retraining, no head change, no adapter code.

---

## 0. TWO THINGS THAT WOULD HAVE SILENTLY BROKEN THE STUDY

**0.1 `quat_mul(q, identity) != q` in IsaacLab, and a 1-ulp perturbation reaches the third
decimal of the gate.** The first sweep draft composed the believed optical orientation as
`quat_mul(optical_quat_w, he_quat)` unconditionally, expecting the identity quaternion at
zero error to be a no-op. IsaacLab's `quat_mul` is the 9-multiply Karatsuba form: for
`q2 = (1,0,0,0)` it computes `w = 0.5*((w1-y1)+(w1+y1))`, which is not bit-exact in float32.
Re-running V7c seed 12345 gave ratio **1.045699 vs 1.046566** on disk, tight 0.377690 vs
0.377380, avail 0.740528 vs 0.740723 — a chaotic amplification of a ~1e-7 observation
perturbation over 1050 steps. The repro check caught it before a single sweep point ran.
Fix: the zero-error path bypasses `quat_mul` entirely. Verified: V7c seed 12345 then
reproduces **bit-identically on all six numbers** (`_verify_V7c_repro3`). The one sweep
point that had completed under the unfixed code (`V9w0_seed12345`) was deleted and re-run.

Consequence worth recording beyond this step: any eval-side edit that touches a tensor on
the observation path — even one that is mathematically the identity — needs a bit-identity
check, and the 3-seed spreads (~0.012 on tight) are ~40x the ulp-chaos floor (~0.0003), so
the non-overlap rule is safe against it.

**0.2 The diagnostics snapshot only ever described the MOVING condition** (fixed in STEP29,
used here for the first time on every run).

## 1. THE SWEEP. Hand-eye ROTATION error, constant per env, drawn once per episode about a random axis, applied ONLY to the world hold's store and re-project (`handeye_err_deg`, `--handeye-err-deg`). Live bearing untouched — a camera-frame measurement does not depend on what the robot believes the camera pose is.

### 1.1 RATE A — hold on ALL no-target (V9's operating point). Comparator: V9 (camera hold).

| row | n | gate ratio | tight<15 STATIC | tight<15 MOVING | held frac | err on HELD steps |
|---|---|---|---|---|---|---|
| baseline (privileged) | 3 | 1.0376/1.0403/1.0453 | 0.3702/0.3868/0.3955 | 0.3750/0.3845/0.3931 | — | — |
| **camera hold (V9)** | 3 | 1.0321/1.0385/1.0463 | 0.3259/0.3417/0.3564 **<b** | 0.3199/0.3252/0.3296 **<b** | — | — |
| world hold, 0° | 3 | 1.0316/1.0390/1.0437 | 0.3622/0.3803/0.3945 | 0.3644/0.3701/0.3745 <b* | 0.281 | 7.86° |
| world hold, 5° | 3 | 1.0338/1.0385/1.0440 | 0.3588/0.3801/0.3963 | 0.3630/0.3695/0.3729 <b* | 0.281 | 7.58° |
| world hold, 10° | 3 | 1.0354/1.0398/1.0442 | 0.3590/0.3804/0.3967 | 0.3614/0.3682/0.3720 <b* | 0.282 | 7.97° |
| world hold, 20° | 3 | 1.0334/1.0393/1.0460 | 0.3575/0.3786/0.3946 | 0.3615/0.3684/0.3724 <b* | 0.282 | 8.66° |
| world hold, 45° | 3 | 1.0324/1.0371/1.0432 | 0.3500/0.3707/0.3866 | 0.3513/0.3595/0.3643 <b | 0.282 | 12.39° |

`<b` = 3-seed span entirely below baseline. `<b*` = below baseline by ≤0.0006 — the same
one-part-in-750 that STEP27 §5.3 already ruled an over-read at three seeds.

**Reading.** The world hold recovers **~90 % of the camera hold's loss** at the hold-all
rate (moving 0.3252 → 0.3701 mean against baseline 0.3845; static fully clean), and it is
**flat from 0° to 20°** of hand-eye rotation error: 0.3701 / 0.3695 / 0.3682 / 0.3684. It
starts to decay only at 45° (0.3595) and even there beats the camera hold by 0.034. The
held-step error tells the mechanism: 7.9° → 8.7° over 0–20°, then 12.4° at 45°, versus the
camera hold's ~11.3° all-step mean. This is what the non-commutator analysis predicted: the
hold error scales with (hand-eye error) × (camera rotation during the hold), so a rotation
error that is small compared with how far the searcher turns during a hold costs nothing.

**Hand-eye accuracy is not the constraint on the world hold.** 20° is worse than the
uncalibrated URDF nominal. `T_base_cam` composed from FK alone meets it. Translation error
was NOT swept (predicted ~1° per 5 mm at 0.3 m; unmeasured).

**Residual vs emitting through occlusion.** World-hold-all at 0° vs V7c (world hold,
out-of-frustum only, bearing emitted through bursts): moving max 0.3745 vs V7c min 0.3774 —
non-overlapping by 0.003, mean gap 0.015. So the ordering at three seeds is
**emit-through-occlusion (V7c) > world-hold-on-everything ≫ camera-hold-on-everything**, with
the first gap small and the second large.

### 1.2 RATE B — hold OUT-OF-FRUSTUM only (V7c's rate). Comparator: V7c-cam.

| row | n | gate ratio | tight<15 STATIC | tight<15 MOVING | held frac | err on HELD steps |
|---|---|---|---|---|---|---|
| camera hold (V7c-cam) | 3 | 1.0254/1.0316/1.0407 | 0.3810/0.3989/0.4142 | 0.3743/0.3814/0.3859 | — | — |
| world hold, 0° (V7c) | 3 | 1.0323/1.0371/1.0466 | 0.3797/0.3991/0.4160 | 0.3774/0.3849/0.3895 | — | — |
| world hold, 5° | 3 | 1.0312/1.0400/1.0447 | 0.3795/0.3987/0.4145 | 0.3759/0.3815/0.3844 | 0.053 | 8.92° |
| world hold, 10° | 3 | 1.0318/1.0399/1.0461 | 0.3793/0.3987/0.4150 | 0.3774/0.3818/0.3842 | 0.052 | 9.54° |
| world hold, 20° | 3 | 1.0327/1.0394/1.0432 | 0.3797/0.3988/0.4146 | 0.3755/0.3814/0.3845 | 0.055 | 11.44° |
| world hold, 45° | 3 | 1.0356/1.0396/1.0425 | 0.3802/0.3987/0.4136 | 0.3750/0.3814/0.3854 | 0.055 | 19.42° |

Everything overlaps everything. The held-step error more than doubles (8.9° → 19.4°) and
the co-primaries do not move, because at this rate a hold fires only when the target has
already left the image and the searcher is sweeping regardless (STEP27 §5.4, now with the
held-step error measured directly). **At V7c's rate the hold frame is irrelevant.**

## 2. THE ACQUISITION FINDING — what "out of frustum" actually is in this sim

`held_frac` at rate B is 0.05 while the unavailable fraction is 0.26. The difference is
steps where the env has **never yet acquired** the target. Measured directly (per-env
`first_avail` step and per-env in-view fraction; pure reads, both evals bit-identical to
their STEP27 twins), seed 12345:

| condition | in_view | per-env in_view q05/q25/q50/q75/q95 | envs <0.1 | envs >0.9 | never acquired | first-acq step med / p90 |
|---|---|---|---|---|---|---|
| STATIC, privileged | 0.7786 | 0.000/0.788/0.905/0.984/1.000 | **10.5 %** | 51.0 % | — | — |
| STATIC, V7c | 0.7777 | 0.000/0.778/0.898/0.986/1.000 | **11.1 %** | 49.8 % | **9.2 %** | **169 / 311** (5.6 s / 10.4 s) |
| MOVING, privileged | 0.8081 | 0.397/0.735/0.865/0.968/1.000 | 0.8 % | 41.0 % | — | — |
| MOVING, V7c | 0.8140 | 0.425/0.722/0.863/0.967/1.000 | 0.4 % | 41.0 % | 0.4 % | 198 / 395 |

**Static in-view 0.78 is not "78 % tracking quality". It is bimodal.** Half the envs track
>90 % of the time; **~10 % never get the target into the frustum in 35 s — with the TRUE
bearing in the observation the entire time.** A policy that knows exactly where the target
is and still does not point there is kinematically or envelope-limited from that anchor
(the standing `left_joint2` saturation and near-contact items), not searching. When the
right arm moves, the target wanders into a pointable place and the never-acquired fraction
collapses to 0.4 % — which is also a large part of why the gate ratio sits above 1.

Two more consequences: the median **first acquisition takes 5.6 s** (169 steps, well past
the 90-step settle), so a large share of the in-view deficit is the initial swing, which no
hold or search policy touches; and once acquired, the target leaves the frustum only ~5 % of
the time — **the searcher rarely LOSES a target; it fails to FIND some.** One seed, stated.

## 3. WHAT OCCLUSION IS IN THE DATA — the fact that gates Phase 2

From the 5k pilot manifest: **PARTIAL = 680/680 frames with a manufactured occluder,
0/680 edge-clipped.** The occluder is a sphere planted ON the target's ray by rejection
sampling until the rendered `visible_fraction` lands in the wanted band, and "wanted" is
drawn from the 60/15/25 regime mix (`p3_isaac_replication._plan_occluder`). HIDDEN
in-frustum: 665/715 the same. The only occlusion that is a function of viewpoint is
self-occlusion by the robot: 50 in-frustum HIDDEN frames with no planted occluder (vf = 0,
median `frac_structure_px` 0.68) plus the 22 LD-1 frames — **72/5000 = 1.4 %**. The v5-S
training env has no occluders at all (`BurstDropout` is an independent process by design).

**So in the current sim, d(visible_fraction)/d(camera pose) is identically zero except on
1.4 % of frames.** A left-arm policy rewarded on Δvf has nothing to learn and a noise
process to exploit.

## 4. CRITIQUE OF THE THREE-REGIME ARCHITECTURE (the questions A–H)

**A. Sound as a perception taxonomy and as the reacher's release gate; not sound as a
left-arm controller partition.** The control-relevant split is not CLEAR/PARTIAL/HIDDEN but
**"a bearing exists" vs "it does not"** — and it is measured: v5-S tracks PARTIAL-quality
(V2) and HIDDEN-in-frustum-quality (V3, 5.95° applied) bearing with no cost, and V7c is
clean end to end. TRACK already covers CLEAR + PARTIAL + HIDDEN-in-frustum. A separate
RECOVER controller for PARTIAL replaces a controller that demonstrably works. Worse, the
switch the design leans on is placed on the signal that resolves (c_hat separates CLEAR
from the rest at 0.999) while the boundary that actually matters for the left arm —
in-frustum vs out — is the one no output resolves (STEP28 C, 0.687). Recommended shape: two
left-arm modes (bearing → v5-S; no bearing → world hold with TTL, then prior), plus one
orthogonal release gate on c_hat ≥ 0.90. That is V7c + today's sweep, and every piece of it
has a number.

**B. Blocked by the environment, not the reward.** §3: occlusion in the pilot is not
viewpoint-dependent, and the training env has none. Before any RECOVER policy: (1) an
occluder whose occlusion is a function of camera pose — the real one is almost certainly the
right arm/gripper carrying the target, in which case the fix is on the RIGHT arm's posture,
not the camera; (2) a measured deployment rate of viewpoint-clearable occlusion. If both
exist: reward on privileged vf at a fixed range band (asymmetric actor-critic is confirmed),
observe only c_hat-shaped inputs, penalise |Δrange| explicitly so "move closer" is not the
solution, and expect the clipped-dim noise runaway on any saturating joint.

**C. Drop teacher-trajectory replay; two measured reasons.** (1) P0.2: v3's left arm parks
joints 2–6 on their hard stops, 0.09–0.17 rad OUTSIDE the 0.9 deployment envelope; state
overlap with v5-S 0.007–0.038. Replaying it pins on the OSCBF filter (the traj_v5
oscillation) and hands v5-S an OOD state at exactly the HIDDEN→PARTIAL moment. (2) §2:
HIDDEN in this sim is 10 % unreachable-from-anchor plus a 5.6 s first swing, neither of
which a search prior fixes; and the searcher already re-sweeps on the workspace-centre prior
(V5c clean). If a coarse search is ever needed, express it as a sequence of PRIOR bearings
("look here") fed to v5-S inside the envelope, terminated on c_hat > T_none for k frames —
zero training, no second controller.

**D. With two modes there is no left-arm chatter to manage.** The release gate needs
asymmetric hysteresis: release after N consecutive frames c_hat ≥ 0.90 with a stable range
(N ≈ 10 at 30 Hz), abort on a 2–3-frame debounce below T_bearing. The hold needs a TTL
(fall to the prior after T_hold s) so a stale point cannot pin the searcher.

**E. Keep the world hold, scoped.** It is the measured best response to c_hat < T_none: it
recovers 90 % of the camera-hold loss, is flat to 20° hand-eye error, and costs 0.015 vs
emit-through-occlusion. Role: bearing bridge, TTL-bounded. Not a recovery strategy.

**F. Ordering.** Phase 0 (new): regenerate the pilot with the LD-1-fixed generator and
re-validate OC-1's release-gate precision — the 0.98/zero-leak claim currently rests on
labels with a 0.44 % error of the exact kind the gate exists to catch. Phase 1 as proposed,
with the REAL student checkpoint in the loop (every result to date used the injector, a
marginal-matched model whose errors are not correlated with pose). Gates: ratio + tight<15
per condition overlap V7c's spans; false-release 0. Phase 2 (replaces 2+3): the no-bearing
path (world hold + TTL + prior) under regime R (target fixed per episode); primary metrics
time-to-first-acquisition, never-acquired fraction split reachable/unreachable,
reacquisition time after a gap. Phase 3 only if deployment measurement shows frequent
viewpoint-clearable occlusion; then build the occluder first.

**G. Metrics.** Keep the standing rule (ratio + tight<15, per condition, 3 seeds,
non-overlap). Add first-acquisition med/p90, never-acquired fraction, reacquisition time,
false-release rate with a stated N, reach success given release. "Trajectory length" and
"time to CLEAR" as diagnostics only — the first rewards standing still, the second is
undefined until occlusion is viewpoint-dependent.

**H. Agreed — and the data say what retraining would be FOR, if ever:** acquisition (10 %
never, 5.6 s median) under a perfect bearing, not occlusion.

## 5. ARTEFACTS

- `scripts/rsl_rl/v5s_student_noise.py` — `handeye_err_deg`, held-step error, acquisition
  diagnostics (`never_acquired_frac`, `first_acq_step_*`). Zero-error path bypasses `quat_mul`.
- `scripts/rsl_rl/eval_v5s.py` — `--handeye-err-deg`; per-env in-view quantiles.
- `scripts/rsl_rl/run_v5s_handeye_sweep.sh`, `aggregate_v5s_handeye.py`.
- `p3_results/v5s_noise/{V9w*,V7cw*}_seed*`, `_verify_V7c_repro3`, `_diag_acq_{V7c,none}`,
  `phase5.log`, `aggregate_handeye.json`.
