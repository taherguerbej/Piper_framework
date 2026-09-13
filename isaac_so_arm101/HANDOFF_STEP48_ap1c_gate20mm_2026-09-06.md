# STEP 48 — AP-1c part A: the 20 mm gate PASSES at every K with the mask-aware reduction, so **D1d is adopted** and no retrain is called for. Part B did not run: the GPU is still wedged from STEP47 and needs one root command. B's code is built, switched to K = 3, and unrun.

Branch `dev/hw-mainset`. Frozen as before. The STEP46 retrained checkpoint is used for `c_hat` in AP work
from here (adopted for AP only, recorded); the release gate stays on the frozen student.

---

## 0. Verdict

| item | answer |
|---|---|
| A1 gate at 20 mm, mask-aware, retrained | **PASS at every K**: sphere 1.0000, K3 0.9961, K6 0.9953, K10 1.0000, pilot 1.0000. Two false claims survive in 1,603 frames |
| → pre-registered consequence | **D1d ADOPTED. The gate bar becomes 20 mm with 10 mm as the diagnostic. No `claim_hat` retrain is called for.** |
| A2 heatmap signal | it exists and it is dominated. Entropy AUROC 0.62–0.83 for "keypoint error > 1 px"; **`c_hat` already scores 0.82–0.97 on the same question**. Peak is weak (0.52–0.76) |
| B3/B4/B5 | **NOT RUN — GPU fault.** Code is written, switched to K = 3, range barrier implemented, full envelope default, ×4 raster with the memory budget already fixed |
| blocker | CUDA context creation fails process-wide since the STEP47 crash. `nvidia-smi` sees the card; `torch.cuda.is_available()` is False. **Fix in §4, one command, needs root** |

---

## 1. A1 — the gate at the spec's 20 mm budget

`scripts/vision/ap0c_route_attribution.py --err-bar-mm 20`, retrained checkpoint
(`phasec_seed20260901`), mask-aware reduction (D1d), five sets, 16 s on CPU. `u`, `v` and `c_hat` are
bit-identical between the two routes by construction (asserted): the mask changes only the range.

| set | claims | precision @20 mm, baseline route | **@20 mm, mask-aware** | @10 mm, mask-aware (diagnostic) | false @20 mm | recall on true CLEAR |
|---|---|---|---|---|---|---|
| sphere | 191 | 0.9948 | **1.0000** | 0.9843 | 0 | 0.9892 |
| K3 | 254 | 0.9921 | **0.9961** | 0.9685 | 1 | 0.9957 |
| K6 | 215 | 0.9860 | **0.9953** | 0.9349 | 1 | 0.9516 |
| K10 | 154 | 0.9870 | **1.0000** | 0.9091 | 0 | 0.9030 |
| pilot test < 1 m | 263 | 0.9924 | **1.0000** | 0.9962 | 0 | 0.9922 |

The mask improves precision at 20 mm in every retrained cell, not just at 10 mm. The frozen student for
comparison: 1.0000 / 0.9954 / 0.9917 / 1.0000 / 1.0000 at 20 mm, with recall 0.98 / 0.88 / 0.59 / 0.28 / 0.98
— it also passes the 20 mm bar, and buys that by withholding two thirds of the K10 claims.

**Attribution of the two survivors**, with the keypoint bar expressed in millimetres at each frame's own
range (`px × z/fx`, the range-aware bar replacing STEP47's fixed 2 px): K3's single false claim is
lateral-at-range, K6's is ROUTE. Two frames in 1,603. There is no population left to attribute.

**Pre-registered rule applied**: precision ≥ 0.98 at every K → **D1d adopted, the gate bar becomes 20 mm with
10 mm as the diagnostic, no retrain.** Recall is unchanged by the mask in all ten cells, so nothing was
traded for it.

## 2. A2 — the heatmap as a free uncertainty signal (report only)

Spatial-softmax peak probability and entropy from the same `logit` the keypoint is read from, against the
binary "keypoint error > 1 px". AUROC by rank, ties at 0.5.

| checkpoint | set | n | frac > 1 px | peak med | entropy med | AUROC peak | AUROC entropy | **AUROC `c_hat`** |
|---|---|---|---|---|---|---|---|---|
| retrained | sphere | 292 | 0.325 | 0.592 | 1.022 | 0.7221 | 0.8317 | **0.9568** |
| retrained | K3 | 300 | 0.260 | 0.619 | 0.993 | 0.5206 | 0.6150 | **0.8246** |
| retrained | K6 | 300 | 0.390 | 0.615 | 1.008 | 0.5361 | 0.6600 | **0.8441** |
| retrained | K10 | 300 | 0.543 | 0.594 | 1.056 | 0.5697 | 0.7076 | **0.8470** |
| retrained | pilot | 393 | 0.308 | 0.555 | 1.038 | 0.7644 | 0.8291 | **0.9709** |
| frozen | sphere | 292 | 0.301 | 0.052 | 3.855 | 0.7049 | 0.9423 | **0.9802** |
| frozen | K3 | 300 | 0.313 | 0.045 | 3.935 | 0.6472 | 0.7578 | **0.8538** |
| frozen | K6 | 300 | 0.547 | 0.039 | 4.069 | 0.5836 | 0.6949 | 0.7818 |
| frozen | K10 | 300 | 0.723 | 0.039 | 4.155 | 0.4787 | 0.6701 | 0.7690 |
| frozen | pilot | 393 | 0.277 | 0.053 | 3.844 | 0.7981 | 0.9795 | **0.9904** |

Entropy is a real signal (0.62–0.83 retrained, 0.67–0.98 frozen) and **`c_hat` beats it on every set of both
checkpoints**. There is no free uncertainty to add: the confidence output already carries it. Peak
probability is near chance on the leaf sets and should not be used.

A side finding worth keeping: **the retrained student's heatmap is an order of magnitude sharper** — peak
0.55–0.62 against the frozen student's 0.039–0.053, entropy 1.0 against 3.9. Training on leaf frames
concentrated the spatial softmax. That is consistent with STEP47's picture in which the retrained student
claims far more and pays in keypoint precision rather than in confidence.

## 3. B — built, switched to K = 3, NOT RUN

Changes made to `scripts/rsl_rl/ap1_osc.py`, all compiled and none exercised:

- **Range as a CBF barrier, not a gain.** `h = frac·r0 − |r − r0| ≥ 0` with `frac = 0.05`. Since
  `ṙ = −f̂·(Jv q̇)`, the condition `ḣ ≥ −α h` is linear in `q̇`: `a·q̇ ≥ −α h` with
  `a = sign(r − r0)·(f̂ᵀ Jv)`. Enforced by the minimum-norm correction after the task solve and **re-checked
  after the joint-rate active set has clamped**, so both constraints hold on the command actually issued.
  `--range-barrier 0` restores STEP47's proportional pull. Barrier activity is logged.
- **Limits default to the full 0.9 command envelope** (`--realised-env` is now opt-in). STEP47 §4 measured
  why: intersecting with v5-S's realised range leaves j2 at 1.2 mrad and j4 at 38 mrad, and the same
  controller scores tight 0.93 in the full envelope against 0.75 in the sliver.
- **`--leaf-k` default is now 3**, per your instruction to work at the simple difficulty. K = 1 is available
  by the same flag.
- **Raster memory fixed before any run**: `ELEM_BUDGET` is 700,000 elements, sized for the ~700 MB of VRAM
  Isaac leaves free rather than for the card, and the fixed 768 px window assert is replaced by a recorded
  maximum. With the range barrier in place the camera cannot reach the 8 cm that produced the 800 px windows,
  so ×4 on every cell should now be affordable — that is a prediction, not a measurement.
- New reported fields: `frac_barrier_active`, `min_range_over_r0`, `min_range_m`, `max_range_m` — the 8 cm
  tail check the task asks for.

Not built: B4's latch-under-OSC harness (it needs `v5s_phase1b`'s latch term wired to the OSC rather than to
v5-S) and amendment (n). Both wait on B3 passing, and B3 waits on the GPU.

## 4. The blocker, and the one command that fixes it

Since the GPU crash at the end of STEP47:

```
torch.cuda.is_available()  ->  False
CUDA error 999: cudaErrorUnknown; "No device could be created"   (Isaac)
nvidia-smi                 ->  card present, 1080 MiB used, 11 % utilisation, NO compute apps
/dev/nvidia{0,ctl,uvm,uvm-tools,modeset} all present; driver 580.173.02 loaded
no process holds /dev/nvidia-uvm  (checked every /proc/*/fd)
```

That signature is the UVM module left in a bad state by the crash. The minimal fix, which does **not**
disturb the display (`nvidia_modeset` and `nvidia` stay loaded):

```
sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm
```

Then `python -c "import torch; print(torch.cuda.is_available())"` should print True. If `rmmod` reports the
module is busy, something has re-opened the device since I checked; `sudo fuser -k /dev/nvidia-uvm` first.
Failing that, `sudo nvidia-smi --gpu-reset` or a reboot. I did not attempt any of these: they need root, and
`DISPLAY=:0` is in use by the demo path.

Once CUDA is back, B is one command:

```
cd /mnt/data/isaac_so_arm101
CK=logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
REST="-0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077"
for A in 0.20 0.30 0.45; do for S in 12345 12346 12347; do
  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap1_osc.py \
    --outdir p3_results/ap1c/j6free_A${A}_seed${S} --checkpoint $CK --num-envs 128 \
    --right-anchor-q $REST --kp 1.0 --wmax 0.12 --mode sweep --j6 free --leaf-k 3 \
    --supersample 4 --range-barrier 0.05 --amplitude $A --seed $S
done; done
# the one clean free/locked control, same raster
for S in 12345 12346 12347; do
  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap1_osc.py \
    --outdir p3_results/ap1c/j6locked_A0.30_seed${S} --checkpoint $CK --num-envs 128 \
    --right-anchor-q $REST --kp 1.0 --wmax 0.12 --mode sweep --j6 locked --leaf-k 3 \
    --supersample 4 --range-barrier 0.05 --amplitude 0.30 --seed $S
done
```

Twelve rollouts, about 17 minutes.

## 5. Files

Modified: `scripts/vision/ap0c_route_attribution.py` (`--err-bar-mm`, `--heatmap`, the range-aware keypoint
bar, precision at both bars), `scripts/rsl_rl/ap1_osc.py` (range barrier, full-envelope default, K = 3,
range-tail reporting), `scripts/rsl_rl/ap1_common.py` (raster budget).
Results: `p3_results/ap0/gate20mm/attribution.json`.
Nothing committed. Nothing in B ran.

---

## 6. Addendum (same day, second attempt) — B is BUILT END TO END and still cannot run

The reload reported as done did not take: `/dev/nvidia-uvm` still returns `Errno 5` on open (checked
before every launch attempt; `/dev/nvidia0` and `/dev/nvidiactl` open fine, majors match, refcount 0, no
holder). `torch.cuda.is_available()` is False in every fresh process and Isaac fails at
"Failed to create primary CUDA context". Nothing GPU-side ran this attempt.

What was built in the meantime, all compiled, the perception suite still 201 pass / 3 xfail:

- **D1d in the live path.** `ap1_common.red_mask_t` is `detect_red_blob(strict=False).mask` batched in
  torch — the same elementwise rule, not an approximation — asserted pixel-exact by `check_red_mask`.
  `v5s_student_adapter.student_predict(..., mask_aware=False)` gains the option; with it the `valid` mask
  handed to the depth reduction is intersected with the red mask, the network input is untouched, so
  `u`, `v`, `c_hat` are bit-identical either way. **Default False = the sim-v1 path, byte for byte.**
- **The adoption, recorded.** `STUDENT_CKPT_RETRAINED` and two new specs: `student-gate-base-r`
  (retrained, no mask) and `student-gate-base-rd1d` (retrained + D1d) on the Phase 1b gate with the
  base-frame latch. Every existing spec and `STUDENT_CKPT` are unchanged.
- **B4's harness, controller as the only axis.** `ap1_osc.py --mode latch --controller {osc,v5s}`:
  v5-S settles and converges for 150 steps, the adapter's latch state is reset at take-over in BOTH rows,
  then either v5-S keeps the arm or the OSC holds it at A = 0 in the full envelope with the range barrier,
  for 200 steps. Reported: latched k/N, fraction within 40 steps, latch step med/p90/max, latched-point
  error vs the true target med/p95/max, claim fraction, `c_hat`.
- **The chain**, `scripts/rsl_rl/run_ap1c_step48.sh`: refuses to start unless CUDA works, then B3's
  twelve rollouts (K = 3, ×4 everywhere, barrier 5 %), the three J6-locked controls at A = 0.30, three
  A = 0 cells as the recovery comparator, and B4's six latch rows. 24 rollouts, ~35 min, unattended.

Once `python3 -c "import os; os.close(os.open('/dev/nvidia-uvm', os.O_RDWR))"` succeeds:

```
nohup scripts/rsl_rl/run_ap1c_step48.sh > p3_results/ap1c_chain.log 2>&1 &
```

(n) is not written: it is conditional on B3 and B4 passing, and neither has run.
