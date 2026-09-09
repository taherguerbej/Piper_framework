TASK — the main-set dataset track: power cap, batched-generator gate,
then the 150k main set. Branch dev/hw-mainset. freeze/sim-v1 untouched.

SEQUENCING: independent of AP and of Stage-1 in EXECUTION — it is the
GPU track and may run concurrently with PROMPT_A, which is CPU-only.
It is NOT independent in the dependency graph: Stage-1's launch
precondition consumes this track's output, so the Stage-1 launch is
scheduled off THIS task, not off PROMPT_A.

0. POWER FIRST. Report nvidia-smi -q -d POWER: current limit and max.
   The 50 W cap has been in force since STEP32 and made renders 2.2x
   slower than STEP16. If it is still 50 W, STOP and report — every cost
   number below would be wrong by more than 2x, and the operator has the
   root command (sudo nvidia-smi -pl 115).

1. SMOKE, 8 envs, 160 frames, pilot design, nominal K, ~2 min:
   p3_isaac_batched.py --num-envs 8 --frames 160 --range-envelope pilot
   --principal-point nominal. Functional only: the npz schema matches the
   pilot's, every manifest column is present, the contract tests pass, no
   env sat out. Report, do not gate on quality.
   Also assert and report the LABEL VERSION in the manifest: the gate
   compares against pilot_5k_ld1, so the generator must be emitting
   LD-1 labels. Assert it, do not infer it from the output path.

2. THE GATE, 64 envs, 5,000 frames, PILOT DESIGN (--range-envelope pilot
   --principal-point nominal, seed 20260904): the STEP15 bands assume the
   pilot's design, so the gate cannot run on the deploy envelope.
   Against /mnt/data/datasets/p4/pilot_5k_ld1/report.json:
   - regime census within the mix tolerance;
   - the 8 gates vs the STEP15 bands with the fixed verdict rule (in band
     AND under bar = PASS; under bar but outside band = INVESTIGATE, a
     defect to explain, NOT a new baseline; over bar = FAIL);
   - G6; the per-frame cost split settle / plan / render+readback / label;
     the extrapolation to 150k.
   Pre-registered: all gates PASS; labelling dominates the cost; 150k
   under 2 h at full power.
   If INVESTIGATE fires on any gate: the per-env seed policy (one RNG
   stream per env) is the one thing that differs BY DESIGN — report that
   gate's per-env distribution before calling it a defect. Do NOT proceed
   to the main set on an unexplained INVESTIGATE.
   If FAIL fires on any gate: STOP and report. A FAIL is not an
   INVESTIGATE with a longer explanation and must not be argued past.
   Spot-check: 12 frames, every regime x roll quadrant, as STEP16.

3. THE RANGE ENVELOPE — SETTLE THIS BEFORE GENERATING.
   Verified 2026-09-09 (STEP66 section 6) over the 9 mixed-pool AP cells,
   1,152 envs, which is the distribution Stage-1 will train on:

     AP START range   p1 0.157  p10 0.213  p50 0.340  p90 0.468  max 0.649
     all AP frames    p1 0.160  p10 0.215  p50 0.337  p90 0.464  max 0.695
     below 0.30 m: 0.349 of driving frames (0.359 of starts)
     below 0.25 m: 0.186
     above 1.00 m: 0.0000

   The proposed envelope is dense [0.30, 1.00] m with a sparse tail to
   1.20 m at ~10 %. So ~36 % of AP frames fall BELOW the dense band and
   NOT ONE AP frame exceeds 1.00 m — the sparse tail serves nothing AP
   does, and the set would be thin exactly where AP lives.
   CHOOSE ONE, and record it:
   (a) extend the dense band down to 0.20 m, keeping the upper end for
       the reacher / general deployment; or
   (b) keep [0.30, 1.00] and RECORD that sub-0.30 m AP frames are
       out-of-distribution for the main-set student, with the consequence
       MEASURED (the student's range and bearing error below 0.30 m)
       before Stage-1 launches.
   Raise, do not answer here: if the 0.30 m floor is really the ZED's
   near limit, then the SIM AP task is operating below what the real
   sensor can see. That is a larger problem than dataset coverage and
   belongs to HW-0 — flag it, do not silently absorb it into the
   envelope.

4. THE MAIN SET, only after the gate passes and item 3 is settled:
   p3_isaac_batched.py --num-envs 128 --frames 150000
   --range-envelope deploy --principal-point zed --seed 20260905
   --out /mnt/data/datasets/p4/main_150k
   Deploy envelope as settled in item 3. 0.30 m was a DEFAULT with a
   citation — the pilot's realised minimum (0.288 m) and the ZED's near
   limit coincide there; HW-0 measures the true near limit and may
   override it.
   Requirement (m): the real ZED intrinsics scaled, principal point
   included (--principal-point zed renders 224x130 and crops rows
   [0:126]; report the cropped K and its residual against the ZED's
   scaled (112.42, 65.05)).
   Requirement (k): the set MUST contain edge-clipped and
   inside-cone-outside-image frames with correct labels — the pilot has
   none, and their absence is what made the student hallucinate an
   inward keypoint at c_hat 1.000 (STEP39). Report their realised
   fraction; if the generator cannot produce them, STOP and report,
   because that is the defect (k) exists to fix.
   Also report: LD-1 self-occlusion frames' realised fraction (the pilot
   had 22 in 5,000 and it was not enough to teach withholding); the
   regime census; the range histogram against the pinned envelope AND
   against the AP operating range of item 3; the splits with the
   roll-band OOD holdout; wall-clock and the achieved frames/s against
   the gate's extrapolation.

5. DO NOT retrain the student in this task. Generation and its report
   only. The retrain, its acceptance against the pilot's Gc1/Gc2/Gc3,
   and the observation-distribution comparison against the MIXED-POOL
   reference table (PROMPT_A item 9 — not STEP64's unstratified one)
   are the NEXT task, and the Stage-1 launch precondition is written
   from them.

NOT IN SCOPE: any AP work, Stage-1, the student retrain, hardware, any
change to the label contract beyond (k) and (m) as already recorded.

HAND BACK: the power limit; the smoke result with its asserted label
version; the gate table with cost split and extrapolation; the
spot-check paths; the item-3 envelope decision with its reason; then the
main set's census, range histogram (against both the envelope and the AP
band), (k) and LD-1 fractions, cropped K, splits, and wall-clock. STOP.
