Task: P4 overfit smoke — first model ever trained on the pilot data. Answers ONE
question: does labels -> network -> loss behave sanely? It is NOT a performance run.
Secondarily it produces the head-to-head evidence for the direct-MSE vs frozen-
geometric-head decision (STAGE0 §4.3/§4.4), which remains a decision for ME to make
afterward — this task MEASURES, it does not adopt.

This is a BUILD task, not a run task: no supervised trainer exists in this repo
(rgbd_actor_critic.py is the RL encoder, not this). Dataset loader + CNN + two heads
+ train/eval loop is new code. torch 2.7.0+cu128 with CUDA is available. The compute
is minutes; the writing is not. Budget accordingly.

Read first: HANDOFF_STEP16 (pilot, gates, artefact paths), HANDOFF_STEP15 §2-3
(bands, splits, OOD axis), STAGE0_MODULAR_SPEC_2026-08-24.md §4.1 (input spec) + §4.3
(head) + §4.4 (loss) + §4.6 (OOD trigger), P3_DATASET_CONTRACT_2026-08-30.md.

Data: p3_results/p4_pilot_5k/ (a symlink to /mnt/data/datasets/p4/pilot_5k; both
resolve). Splits come from the npz `split` array — do NOT re-split. Write outputs to
p3_results/p4_smoke/ (small, stays in the repo); any bulk DATA goes under
/mnt/data/datasets/.

LOCKED CONFIGURATION (decisions, not defaults)

- backbone: small scratch CNN (<= ~2M params). NOT DINOv2 — this smoke tests
  plumbing, not representation. Same backbone config for both heads.

- INPUT, pinned to STAGE0 §4.1 rather than left implicit: 5-channel stack
  [R,G,B,d_norm,mask] at 224x126, RGB = uint8/255 (RGB order, not BGR),
  d_norm = (clip(d,0.10,2.00)-0.10)/1.90, mask = 1 where depth is finite and valid
  else 0, with d_norm forced to 0 wherever mask = 0. Any deviation must be reported,
  not silent.

- heads, BOTH trained:
    (a) direct-MSE-XYZ (supervisor's suggested direction)
    (b) the STAGE0 §4.3 geometric head WITH its §4.4 loss terms 1-4:
        L_pos  = Huber(point_cam - point_cam*, delta = 0.02 m), weight 1.0
        L_z    = Huber(z - z*, delta = 0.02 m),                 weight 1.0
        L_kp   = L1((u,v) - (u*,v*)) in pixels, divided by W,   weight 1.0
        L_heat = per-pixel BCE of the logit map against a Gaussian at (u*,v*),
                 sigma = 1.5 px,                                weight 0.1
        L_conf (§4.4 term 5) is EXCLUDED — there is no confidence head in this smoke.
        If any part of §4.3/§4.4 is ambiguous or unimplementable as written, STOP and
        hand back the ambiguity; do not improvise a variant.

- WHAT IS HELD IDENTICAL, stated precisely because "architecture only" is NOT
  achievable here: optimizer, LR, schedule, weight-init seed, batch size, batch
  composition, step budget, data order and input pipeline are byte-identical between
  the two heads. THE LOSS IS NOT AND CANNOT BE: §4.4 is a package with §4.3 — the
  spatial softmax is trained THROUGH L_kp/L_heat, and stripping them to match head
  (a)'s single MSE term would test a lobotomised variant and wrongly attribute the
  result to the design. So the comparison is explicitly

      "geometric head + §4.4 as designed"   vs   "direct-MSE-XYZ as proposed"

  which is the decision actually on the table. Report it in those terms.

- TARGET SCALING, pinned because it would otherwise bias the comparison: range spans
  0.29-2.30 m while x and y are far smaller, so raw-metre MSE is z-dominated and head
  (a) would look worse for a fixable reason rather than a real one. Normalise head
  (a)'s XYZ targets — state the scheme and the exact constants used (e.g. per-axis
  mean/std computed on the TRAIN split only, never on val/test/ood). Head (b) is
  unaffected: it predicts u,v in pixels and z separately. Report the scheme so the
  comparison is auditable.

- BACK-PROJECTION REUSE: head (b)'s (u,v,z) -> XYZ conversion for evaluation MUST call
  the same function the label generator uses (perception/geometry.py::backproject, via
  the labels.py path) — do NOT reimplement it. Two implementations of one geometry
  silently disagreeing is a repeated failure mode here: four silent-default bugs in
  the last week (HANDOFF_STEP11 §3).

- BATCHING: shuffle across episodes when forming batches — frames cluster 10-per-
  episode on ONE settled posture, so an unshuffled batch is near-duplicate views of a
  single pose. State the shuffle granularity in the report.

- loss consumes: CLEAR at weight 1.0, PARTIAL at position_weight = visible_fraction
  (from the npz), HIDDEN excluded from position loss entirely. Position-only.

- eval metric: 3-D error in mm, median + p95 (the same statistics as G2/G1, so the
  numbers sit next to the gate tables), computed on CLEAR frames only.

- seeds fixed and reported; EVERY launch gets its OWN log path (STEP15 §5 lesson — an
  output-path collision has already cost a log twice this week).

- keep the trained weights (~8 MB each). They are NOT a deliverable and must not be
  reused as "the" model, but discarding them forces a retrain to re-examine anything.

PHASE A — pure plumbing (pass/fail, pre-registered)

1. Overfit 64 CLEAR training frames. PASS = train 3-D median on those 64 frames drops
   below 2 mm (the pipeline's own label-noise scale; G2 is ~1.1 mm) within a bounded
   budget of <= 2000 steps or ~10 minutes. BOTH heads must pass.

   FAIL on either head = STOP, hand back loss curves + a 4-frame prediction overlay
   for diagnosis. Do not proceed to Phase B on a Phase A failure.

   DIAGNOSING A PHASE A FAILURE — distinguish two cases, because the shared LR across
   two different loss functions at different magnitudes makes one of them likely and
   it is NOT a plumbing fault:
     (i)  PLUMBING: loss does not decrease at all, or predictions degenerate (collapse
          to a constant, NaN, or ignore the input). This is the real failure this
          phase exists to catch. STOP and report.
     (ii) LR / LOSS-SCALE MISMATCH: loss decreases cleanly but too slowly to reach
          2 mm within budget. ONE reported LR retry is permitted for the affected head
          — nothing else may be touched, and both the original and retry LR must be
          reported. If it passes on the retry, say so explicitly; the heads then no
          longer share an LR and every later comparison must carry that caveat.

PHASE B — does it generalise better than trivial? (report, not gate)

2. Train both heads on the full train split, ONE fixed budget, no tuning, no sweeps.
   NOTE the real scale: train is 3,590 frames but only 2,640 carry position loss
   (2,155 CLEAR + 485 weighted PARTIAL; HIDDEN excluded). That is small for a ~2M-param
   CNN trained from scratch.

3. Evaluate on val, test and OOD. Compare against THREE baselines, all reported:
     (i)   predict the train-set mean XYZ
     (ii)  predict along the camera axis at the train-set median range
     (iii) the NON-LEARNED baseline_estimate already measured on this exact data:
           median 1.10 mm / p95 2.16 mm on the pilot's CLEAR frames.

   HOW TO READ BASELINE (iii) — pre-registered, so the headline cannot be misread:
   baseline (iii) is CONTEXT, NOT A BAR. A scratch CNN on 2.6k effective frames is
   NOT expected to beat 1.10 mm and failing to do so is not a finding. The learned
   student's justification is occlusion robustness and detector-independence, not
   beating clean-frame geometry at pilot scale — baseline (iii) uses the red-colour
   shortcut the network is meant to outgrow. The quantity to watch is the GAP TREND,
   which only becomes meaningful at main-set scale.

4. PRE-REGISTERED INTERPRETATION, fixed now so it cannot be rationalised later:
   Phase A passing + Phase B weak = a DATA-SCALE result at 2.6k effective frames,
   NOT a verdict on either head. Phase A is what isolates plumbing. Do not read a weak
   Phase B as "the design is wrong".

5. Report test-vs-OOD error ratio per head against STAGE0 §4.6's ">2x = memorised
   viewpoints" trigger — REPORT ONLY, not pass/fail. State the claim accurately: this
   OOD split is ROLL-DEFINED (episodes whose settled horizon_roll_deg lies in
   [+120, +156) deg, STEP15 §3), so a high ratio indicates ROLL-generalisation failure
   specifically, not §4.6's general viewpoint memorisation. With ~328 OOD CLEAR frames
   the ratio is noisy.

6. Head-to-head summary table: per head x per split, median + p95 mm, plus parameter
   count, step time and wall-clock. No recommendation — the numbers are the
   deliverable; the §4.3-deviation decision is mine, next turn, on this evidence.

7. Spot-check: prediction-vs-GT overlays, 4 CLEAR + 4 PARTIAL frames, BOTH heads on
   the SAME frames, saved under p3_results/p4_smoke/spotcheck/.

NOT IN SCOPE: any architecture or hyperparameter search (the single permitted LR retry
above is a diagnostic, not a search); DINOv2 or any pretrained backbone; confidence
heads (L_conf excluded); main-set-scale training; multi-env batching; adopting either
head as "the" head.

HAND BACK: Phase A verdicts + curves (and, if an LR retry fired, both LRs and the
caveat it creates), the Phase B table, all three baselines, OOD ratios, spot-check
paths, wall-clock per phase, and any §4.3/§4.4 ambiguity that forced a judgement call.
Then STOP.
