# LITERATURE_AP — what the record says about the four pre-registration decisions

**2026-09-12, `dev/hw-mainset`.** CPU only. No code, no cells, no training. This document is consumed by
the AP pre-registration; it does not write it.

**Retrieval record.** The sandbox had network access. Eight PDFs were fetched and converted with
`pdftotext`; every quoted string below was read from the PDF text, not from an abstract or from
memory. Two items (P9, P10) were resolved to canonical citations through Crossref and are listed in
§5 as NOT RETRIEVED (citation only). The two optional papers were resolved to DOIs and NOT retrieved.
Raw texts and per-paper notes are in the session scratchpad (`lit/`), not in the repo.

**Honesty notes that travel with this document.**
- **P5 (See2Act, arXiv 2606.23625, 22 Jun 2026) post-dates the assistant's training data.** Its
  reception and quality are unverified. It is an unreviewed preprint with no venue stated. Nothing
  in it is treated as established.
- **P2's venue is unverified.** The task brief calls it "ICLR 2026". The retrieved PDF (v6, 11 May
  2026) is headed "Preprint" and the arXiv abstract page carries no comments field. It is cited as an
  arXiv preprint.
- **P2 is a TACTILE paper.** It is the closest match on baseline *convention* only. Its agent moves a
  simulated GelSight sensor in 2-D; there is no arm, no camera, no manipulation handoff.
- "Not reported in the papers retrieved" is the strongest novelty phrasing used anywhere here. The
  search covered ten named papers and two optional ones; it is not a survey.

---

## 1. Per-paper extraction

Fields left EMPTY were not found in the retrieved text. "(inferred)" marks a reading that the paper
does not state outright.

### P1 — AAWR (Hu, Wang, Yuan, Luo, Li, Lambrechts, Rybkin, Jayaraman)

1. **Citation.** "Real-World Reinforcement Learning of Active Perception Behaviors". NeurIPS 2025
   (PDF: "39th Conference on Neural Information Processing Systems (NeurIPS 2025)"). arXiv 2512.01188
   v1, 1 Dec 2025. DOI: none in PDF.
2. **Problem.** A target toy (pineapple or duck) hidden on shelves / in a cabinet; static scene;
   wrist camera; search, then hand off to a generalist policy (π0) to grasp.
3. **Observation space.** Partial (policy, deployment): "wrist RGB 84×84 image, end effector position
   of last 6 timesteps, occupancy grid feature". Privileged (critic/value only, training):
   "Segmentation mask and bounding box of the target object". Sim AP-Koch task: partial = "Frame-stacked
   (past 3) grayscale wrist camera images of size 84 × 84"; privileged = "object positions using
   simulator state".
4. **Action space.** "Cartesian and angular velocities of end effector frame,
   a_t = [v_x, v_y, v_z, ω_roll, ω_pitch, ω_yaw]. We use action chunks of length 5." Executor: DROID
   Franka setup; how a Cartesian velocity reaches the joints is NOT REPORTED. Koch tasks: "Cartesian
   position controller ... forward and inverse kinematic computations is computed in a MuJoCo
   simulation model synchronized with real robot's joint positions".
5. **Learning method.** Asymmetric advantage-weighted regression: AWR with a privileged critic and
   value function trained by IQL expectile regression; offline-to-online. Policy: frozen DINOv2
   ViT-S14 features (PCA to 256×16) + conv occupancy-grid encoder + 6-step EE history → MLP. Real
   tasks are offline only (Table 1: 0 online steps). Chunk length 5. Ensembling: none stated.
6. **Reward (verbatim).** "R_t = 0.5 r_dist + 0.3 r_area + 10 r_overlap" with
   r_dist = 1 − tanh(10·D(c,c*)/1000) (L1 pixel distance between the bounding-box centroid and a target
   region), r_area = clip(mask_area, 1000, 50000)/50000, r_overlap = 1[mask_overlap > 0.10] (IoU with
   a 128×128 region). Labels come from DINO-X + GroundedSAM. Rationale: "the grippers occupy the
   bottom half of the wrist image, and find that this particular viewpoint optimizes for grasping
   success of π0."
7. **Success criterion (verbatim).** Two criteria, both reported. Image appearance: "Search %: a
   3-point rubric ... 1. Policy spots the target object anywhere in the image [33%]. 2. Policy moves
   until target object falls into the target region of viewpoint [66%]. 3. Policy fixates on the
   target object inside the target region [100%]." Downstream: "Completion: the grasping success rate
   of π0 (100 timestep limit), after switching from the active perception policy." Plus "Steps ...
   Episodes that fail to reach the first two stages count as a timeout (T_max = 300 steps)."
   Handoff gate: "Every 5 timesteps, we query an object detector ... If the target object detected in
   the previous query from 5 timesteps ago and the current query, then we handoff to π0."
8. **Baselines.** AWR (symmetric), BC (filtered), Exhaustive ("Hard-coded baseline that goes over every
   possible hiding location in a fixed order"), π0, VLM+π0 (Gemini-2.5-Flash). Sim: Distillation,
   VIB. **No random or blind baseline.** Table 4, Bookshelf-P (Search / Completion / Steps):
   AAWR 92.4±5.0 / 44.4±16.6 / 36.6±4.7; Exhaustive 64.2±1.8 / 44.0±11.7 / 105.4±9.0. Bookshelf-D:
   Exhaustive Search 96.0 > AAWR 81.3, but 106.7 vs 26.9 steps.
9. **Evaluation protocol.** Real: "We report the mean and standard error over 18 trials for all
   metrics." Sim: "over 10 seeds per method", "average success over 100 trials". Blind Pick: 40
   trials/method. Objects and distractors randomised per episode; held-out not stated. No CI, no
   significance test, no paired analysis.
10. **Sim-to-real.** None; real tasks trained on real data. Motivation given: "Sim2real transfer ... is
    not easily applicable to active perception tasks."
11. **Feasibility.** One statement, in Related Work: "many assume the ability to freely query views of a
    scene, without regard to task constraints [17, 19]. In our manipulation settings with clutter,
    there are many informative viewpoints that are difficult to reach due to physical constraints."
    Executed-vs-commanded, joint-limit blocking, constraint activity: **NOT REPORTED.**
12. **Limitations (their words).** "Instead of switching between policies to execute active
    perception behaviors, AAWR could be used to directly fine-tune generalist foundation policies."
    "it would be worth exploring the scalability of AAWR to tasks with longer horizons where
    information-gathering challenges compound." Table 7 records 68.8 % reward mislabelling on
    Bookshelf-D ("Noisy reward").
13. **For us.** Settles: an asymmetric privileged-critic / deployable-actor design is published
    precedent, with named terminology (§3E). Settles: reporting an image-appearance metric AND a
    downstream handoff metric side by side is precedent for our correct-stop + localisation-error
    pair. Leaves open: no random comparator, no paired statistics, no feasibility reporting.

### P2 — APPLE (Schneider, de Farias, Calandra, Chen, Peters)

1. **Citation.** "APPLE: Toward General Active Perception via Reinforcement Learning". arXiv
   2505.06182, v1 9 May 2025, v6 11 May 2026. PDF header: "Preprint". Venue unverified (see notes).
2. **Problem.** Tactile property inference: classify a 3-D MNIST digit, estimate its volume, or the
   2-D pose of a wrench, by touching it with a simulated GelSight Mini; object static, randomly placed;
   no location prior. Explicitly not a downstream task: "we purely aim to evaluate the agent's ability
   to actively perceive ... and leave the evaluation of problems that involve active perception for
   another downstream task to future work."
3. **Observation space.** Tactile image (32×32; 5×5 glimpse for CircleSquare) + scalar sensor
   position; the full sequence o_{0:t} through a ViT + transformer. No privileged/deployable split:
   the ground-truth label enters only the differentiable loss, never the actor.
4. **Action space.** "a_t ∈ [−1, 1]^2", continuous 2-D sensor displacement; "maximum motion of 1.5cm
   per axis"; CircleSquare "a_t · 5.6 px (20% of the image width)". Executor: kinematic sensor
   placement with fixed 2 mm indentation. No arm, no IK.
5. **Learning method.** APPLE-SAC and APPLE-CrossQ (off-policy) with a shared transformer backbone
   for policy, Q and prediction head. Horizon 16 (CircleSquare) to 64 (Toolbox); 5–10 M steps.
6. **Reward (verbatim).** r̃ = r(h_t, a_t) − ℓ(y*_t, y_t). "We apply a regularizing reward penalty on
   the magnitude of each action: r(h_t, a_t) = 10^−3 ‖a_t‖²." Loss = cross-entropy or Euclidean.
7. **Success criterion.** Neither image appearance nor downstream: "average class prediction accuracy
   ... final class prediction accuracy"; "average error and final error" for regression.
8. **Baselines (verbatim).** "(i) APPLE-RND: a random policy baseline sharing the same configuration as
   APPLE-SAC, but not optimizing an action policy. Instead, actions are sampled uniformly at random
   throughout training. Importantly, while the policy remains random, the perception module is still
   trained, enabling the model to learn how to interpret tactile observations even without control
   over the spatial allocation of its haptic glances." (ii) HAM (Fleer et al. 2020). Numbers:
   CircleSquare final accuracy SAC 97 %, CrossQ 96 %, RND 68 %; TactileMNIST SAC 87 %, CrossQ 89 %,
   RND ≈74 %; Volume final error SAC 0.99 cm³, RND 1.07, CrossQ 1.05; Toolbox CrossQ 1.9 cm / 13°,
   SAC and RND "stagnate at much lower accuracies". On MHSB the random baseline also reaches ≈100 %
   and the authors use that to call the task degenerate. Their reading of the random row: "The poor
   performance of the APPLE-RND baseline across our tasks confirms the necessity of structured
   exploration and confirms that our methods learned policies that go beyond random exploration."
9. **Evaluation protocol.** "All experiments described in this section are run with 5 random seeds per
   method, with all models trained from scratch for each seed." "Shaded areas represent one standard
   deviation. Metrics are computed on evaluation tasks with unseen objects"; "Evaluation is performed
   on held-out shape configurations". Hyper-parameters tuned with HEBO on one task. Number of
   evaluation episodes: EMPTY. No CI, no test, no pairing.
10. **Sim-to-real.** None. "deploying APPLE on a real robotic system ... sample efficiency poses a
    practical challenge."
11. **Feasibility.** **NOT REPORTED.** Actions are free displacements "constrained by the platform
    boundaries"; no executed-vs-commanded metric.
12. **Limitations (their words).** "One of the primary drawbacks is its reliance on large amounts of
    training data, requiring up to 5M steps for the tactile perception tasks." "our current
    experiments use a single tactile sensor".
13. **For us.** Settles the random-comparator construction: a per-step uniform random ACTION policy,
    same architecture and training, perception still trained. Settles the seed convention at 5
    training seeds from scratch with std shading. Contradicts nothing. Domain is not ours.

### P3 — Li & Kasaei

1. **Citation.** Lun Li, Hamidreza Kasaei (University of Groningen). "Enhanced View Planning for
   Robotic Harvesting: Tackling Occlusions with Imitation Learning". arXiv 2503.10334 v1, 13 Mar 2025.
   Venue: none stated. DOI: none.
2. **Problem.** A pepper (and eight other fruits) occluded by leaves; static scene; the robot has
   "already approximately localized and approached the target using object detection".
3. **Observation space.** "a four-channel RGB-D image i and a camera's six-degree-of-freedom (6-DoF)
   pose change ∆p ... o = (i, ∆p)". No privileged split (BC from human demonstrations; the human sees
   the camera image through RViz).
4. **Action space (verbatim).** "The camera motion action a has six dimensions, comprising three
   translational and three rotational components along the camera's local coordinate axes."
   Executor (verbatim): "These commands were then translated into joint movements for the robotic arm
   via the MoveIt interface". UR5e in Gazebo; real: a 6-DoF cobot with a RealSense D435.
5. **Learning method.** ACT (CVAE transformer, ResNet-18); behaviour cloning; "k = 5"; temporal
   ensemble with decay "m ... set to 0.01"; β = 10; 50 demonstrations of "up to 50 time steps";
   "our continuous closed-loop planner operated at 10Hz".
6. **Loss.** L_total = L_reconstruction + β × L_KL.
7. **Success criterion (verbatim).** "success defined as capturing the target fruit fully and
   unobstructed in the image" — **image appearance**. Who judges it: EMPTY (human-judged, inferred).
   A downstream detector is shown anecdotally (YOLOv8 confidence 0.30 → 0.62; undetected → 0.87), not
   as a metric.
8. **Baselines.** RVP (Zaenker et al. 2021, P10) only. Table I: RVP "Success Rate (%) –"
   (not reported numerically), "Average Time (s) 53.7"; ours 3.1 s, 86.7 % (13/15) in sim, 66.7 %
   (10/15) real. **No random baseline.**
9. **Evaluation protocol.** "15 occluded scenes that did not appear in the training data" (held-out),
   "up to 50 planning steps"; real: 15 trials. Seeds: none. CI: none. Test: none.
10. **Sim-to-real.** 86.7 % → 66.7 %. "attributed to the more complex and cluttered backgrounds in the
    real environment, which made it difficult for the robot to reliably distinguish between target
    fruits and background objects. ... variations in lighting conditions".
11. **Feasibility — the key quote, verbatim.** "In comparison, RVP almost always found an ideal
    viewpoint but did so without considering robotic workspace constraints, requiring exaggerated arm
    movements that are impractical for real-world applications. In contrast, our method achieves the
    same goal through small and refined spatial pose adjustments, similar to human behavior." Also:
    "Moreover, the robot arm required only minimal movement to achieve these adjustments, making our
    method practical for real-world constraints." and, as a contribution: "Unlike most viewpoint
    planning methods that produce discrete control commands (e.g., moving up or down by 5 cm), our
    approach models the viewpoint planning policy in a continuous action space." Executed-vs-commanded,
    MoveIt failures, IK infeasibility: **NOT REPORTED.** "Minimal movement" is asserted, not measured.
12. **Limitations (their words).** "the lower success rate in real-world tests (66.7%) compared to
    simulations (86.7%)"; future work: "expanding the expert dataset", "Interactive imitation
    learning", "handle background clutter and varying lighting conditions".
13. **For us.** Closest domain. It names the feasibility gap as the reason its baseline is impractical,
    then never measures it. Success is image appearance judged on 15 scenes with no seeds. Chunk
    configuration for a future ViA start point: k = 5, 10 Hz, exponential temporal ensemble m = 0.01.

### P4 — Burusa, van Henten, Kootstra

1. **Citation.** "Gradient-based Local Next-best-view Planning for Improved Perception of Targeted
   Plant Nodes". ICRA 2024 (PDF header: "2024 International Conference on Robotics and Automation
   (ICRA 2024) May 13-17, 2024. Yokohama, Japan"). arXiv 2311.16759 v2, 29 Apr 2024. DOI: none in PDF.
2. **Problem.** A single tomato-plant node occluded by leaves; static; a 0.06 m ROI cube around the
   expected node is given ("We assume that the location of ROI within V^T is given").
3. **Observation space.** RGB-D 960×540; Mask R-CNN instance masks; 4-channel voxel grid (occupancy,
   class label, semantic probability, ROI); Kalman-filtered node positions. A planner, not a learner;
   nothing privileged at run time beyond the ROI prior. Ground-truth mesh used only for scoring.
4. **Action space.** "p_c and p_t defined a 5 degrees-of-freedom (DoF) viewpoint"; roll uncontrolled;
   gradient ascent "ξ_{k+1} = ξ_k + α ∂I_s(ξ_k)/∂ξ_k", α = 0.065. Executor: "6-DoF manipulator (ABB IRB
   1200)"; how a viewpoint becomes joint motion: **NOT REPORTED.** Constraint: "s.t. p_c ∈ V^C,
   p_t ∈ V^T_ROI" (spatial only).
5. **Learning method.** None. Differentiable ray sampling of expected semantic information gain with
   PyTorch autodiff.
6. **Objective (verbatim).** "I_s(r) = Σ T(i) I_s(i)", "I_s(i) = −p_s(i) log₂(p_s(i)) − (1 − p_s(i))
   log₂(1 − p_s(i))", T(i) the accumulated transmittance.
7. **Success criterion.** Information/perception metrics, not image appearance and not downstream:
   ROI coverage %, F1 of 3-D reconstruction, "Recall of occluded node detection ... A node was
   considered as accurately detected when its position was within 0.02m from the ground-truth and its
   detected class label matched", σ of the position estimate, ray-tracing calls, trajectory distance.
8. **Baselines (verbatim).** "Sampling-based random planner: The random planner picked a viewpoint at
   random from the set of candidates. This planner was used as a baseline to verify that our method
   worked better than random selection." Candidates: "uniformly sampled two sets of N_c points within a
   radius of 0.1m from p_c and p_t of the current viewpoint". Table II (5 viewpoints, 288 trials):
   ROI coverage Gradient 84.8 / Sampling 86.1 / Random 76.0; F1 87.3 / 88.5 / 83.7; recall of occluded
   node detection 41.8 / 29.4 / 20.5; trajectory distance 0.31 / 0.43 / 0.44 m. Table I (16 trials,
   20 views): coverage 93.8 / 95.1 / 70.4.
9. **Evaluation protocol.** "average performance across 16 experiments"; "288 trials per planner" =
   8 plants × 3 nodes × 12 rotations, "In 165 trials, the nodes were occluded and undetected in the
   starting view". Means only. Seeds: none (deterministic planner). CI: none. Test: none ("There was no
   significant difference" is used informally).
10. **Sim-to-real.** None; simulation only.
11. **Feasibility.** Trajectory distance is reported as an efficiency metric. Executed-vs-commanded,
    joint limits, constraint activity: **NOT REPORTED.**
12. **Limitations (their words).** "In future work, we can extend the method for global planning in
    larger scenarios."
13. **For us.** Closest problem: local gradient following around a single occluded target. Its random
    comparator is a random viewpoint from a local candidate ball each step, i.e. undirected local
    motion. The random-to-gradient gap on the metric closest to ours (recall of an initially occluded
    node) is 20.5 → 41.8 at five views.

### P5 — See2Act (Wang, Saxena, Cheng, Koga, Xu) — unverified 2026 preprint

1. **Citation.** "Learning to See While Learning to Act: Diffusion Models for Active Perception in Robot
   Imitation". arXiv 2606.23625 v1, 22 Jun 2026. Venue: none stated. DOI: none. **Post-dates the
   assistant's training data; reception unverified.**
2. **Problem.** Pick-and-place where the target or the placement site is hidden from the initial
   overhead / front view (bins, shelves); static scene; wrist camera.
3. **Observation space.** A single image O_t rendered at camera pose C_t (depth at deployment on the
   real robot). Training assumes "access to a dataset D = {(s^(i), a_0^(i))}" of initial object STATES
   and keyframe actions, plus "an online renderer" (a digital twin) — privileged simulator state at
   training; images only at deployment.
4. **Action space.** Keyframe end-effector pose a_0 ∈ R^6; the camera pose is derived from the current
   action estimate, "p_{c,0} = p_{a,0} + d(R(θ_{a,0}) z), θ_{c,0} = θ_{a,0}", interpolated toward a fixed
   global pose. Executor (real): "We assume a near-perfect motion planner and report only trials in
   which the planned trajectory is successful."
5. **Learning method.** DDPM over keyframe actions with the viewpoint coupled to the denoising step
   ("Active Viewpoint Inference"); ResNet-18 + FiLM + MLP; 100 sim / 50 real demonstrations;
   n_rollout variance selection (default 1).
6. **Loss.** MSE noise prediction (Eq. 5).
7. **Success criterion.** Downstream task success; shelf-kitting demands "1–2 mm positional and 1–2°
   rotational tolerance; success is defined by releasing the base within this tolerance."
8. **Baselines.** Ravens, Table 1, "averaged over 50 trials per task" (place-red-in-green / bin-picking
   / put-within-shelf / bin-search): Conv-MLP 0/0/0/0; Conv-MLP-MV 0/2/0/0; Diff-MV 0/0/0/0;
   Diff-MV-Entropy 54/22/2/64; C3DM 88/8/0/0; See2Act 96/96/72/100. Real, Table 3 (shelf-kitting /
   clean-up): Diff-MV 25/50; Diff-MV-Entropy 50/50; See2Act 95/95. **No random baseline**;
   Diff-MV-Entropy "trains on randomly sampled views, and at test-time selects, among ten preset
   sampled views" — passive selection, not a random control.
9. **Evaluation protocol.** Ravens: 50 trials per task. RLBench: "We evaluate See2Act four times on
   each task, aligning with RLBench convention" (± on some rows, inferred std over the four). Real:
   trials per task EMPTY. Training seeds: EMPTY. No CI, no test.
10. **Sim-to-real.** Zero-shot, 95 % real. Explanation: depth observations, a digital twin, and
    "See2Act is less affected by calibration error because the camera moves close to the target during
    denoising, so small angular offsets produce only small positional errors."
11. **Feasibility.** **NOT REPORTED** as a metric, and planner-infeasible trials are dropped from the
    denominator ("report only trials in which the planned trajectory is successful"). Latency is
    named: "Requiring a new observation at every denoising step comes with a latency cost".
12. **Limitations (their words).** "Requiring a new observation at every denoising step comes with a
    latency cost, making execution dependent on camera latency and slower than fixed-view methods."
13. **For us.** Fixed-view and multi-fixed-view baselines score 0 % under occlusion, which supports the
    premise that a static camera does not solve the problem. Its denominator excludes what our
    executor contract reports. Unverified preprint; cite as such or not at all.

### P6 — Privileged Sensing Scaffolds RL (Hu, Springer, Rybkin, Jayaraman)

1. **Citation.** "Privileged Sensing Scaffolds Reinforcement Learning". ICLR 2024 (PDF: "Published as a
   conference paper at ICLR 2024"). arXiv 2405.14853 v1, 23 May 2024. OpenReview EpVe8jAjdx (from P1's
   reference list). DOI: none in PDF.
2. **Problem.** Ten simulated tasks (the "S3" suite) where the deployed policy has fewer sensors than
   the training apparatus. The relevant one is "Occluded Pick-and-Place": the target policy "must use
   an RGB camera from an occluded viewpoint alongside proprioception and touch sensing to pick up a
   block behind a shelf and place it into a bin"; "During training time, the robot gets access to a
   privileged wrist mounted camera, enabling it to perform active visual perception to locate the
   block during training". Active perception is privileged at training, absent at test.
3. **Observation space (verbatim, the formal split).** "a robot policy must use only target
   observations o⁻_t = {proprioception, touch} ... the training process has access to additional
   privileged camera observations o^p_t: thus, the policy π⁻(a_t | o⁻_t) effectively trains in a
   different, 'scaffolded' POMDP with observations o⁺_t = [o⁻_t, o^p_t]. These scaffolded observations
   o⁺_t may still only be partial". Occluded Pick-and-Place: o^p = "Two low-resolution RGB cameras: one
   static, unoccluded camera facing the workspace from the side and one active-perception camera
   located in the wrist of the robot"; o⁻ = "One occluded low-resolution RGB camera."
4. **Action space.** Occluded Pick-and-Place: "Gripper velocity and force." Executor: EMPTY.
5. **Learning method.** Scaffolder: DreamerV3 with a privileged ("scaffolded") world model, critic,
   reward estimator, and exploration policy; a "transdecoder" maps scaffolded latents to target latents.
6. **Reward.** Occluded Pick-and-Place: "Sparse task reward for placing the block in the bin and
   auxiliary rewards computed using distances between the gripper, block, and bin positions."
7. **Success criterion.** Task returns / success rates per task ("success rate for pen and cube
   rotation ... returns computed from dense rewards for the other tasks"). Downstream.
8. **Baselines.** Privileged-RL methods grouped by the component they scaffold: privileged critics
   (asymmetric actor-critic, AAC), policy distillation (RMA+), Informed Dreamer, Guided Observability,
   plus unprivileged DreamerV3. No random baseline. Numbers are curves; not extracted.
9. **Evaluation protocol (verbatim).** "For each method, we report median score and standard error, and
   each method is run with 4-10 seeds aside from AAC (100M) and RMA+ (100M)." "We launch 4-10 seeds for
   each method, and report median and standard error of the evaluation scores in the learning curves
   over the seeds." No CI, no test.
10. **Sim-to-real.** None; "our task suite focuses on simulated robotic tasks".
11. **Feasibility.** **NOT REPORTED.**
12. **Limitations (their words).** "Empirically, our task suite focuses on simulated robotic tasks, but
    other domains like real-world robotics and video games, each with their own forms of privileged
    sensing, warrant study." Extended limitations are in its Appendix B (not extracted).
13. **For us.** The general framework and the vocabulary: "sensory scaffolding", "target
    observations o⁻", "privileged observations o^p", "scaffolded observations o⁺", with Vapnik &
    Vashist (2009) cited for "privileged information". 4–10 training seeds with median ± SE.

### P7 — Cheng, Agarwal, Fragkiadaki (CoRL 2018)

1. **Citation.** "Reinforcement Learning of Active Vision for Manipulating Objects under Occlusions".
   Proceedings of the 2nd Conference on Robot Learning, PMLR 87:422–431, 2018. DOI: none.
2. **Problem.** Push a cube to a goal (modified FetchPush-v0, Baxter) with 0–3 random distractors
   between camera and object; the camera pans on a plane; the object moves (dynamic through pushing).
3. **Observation space.** RGB 64×64 → CNN embedding f_t; object 3-D centroid ô_t from an RCNN detector
   (bounding-box ray intersected with the table plane using "ground-truth camera intrinsic and
   extrinsic parameters"); gripper location h_t "assumed known"; object-centric [f_t; h_t − ô_t],
   g − ô_t. At training the real detector is replaced by a simulated one: "The simulated RCNN detects
   the object with probability p = 1 − √occ where occ is the proportion of the object mask which is
   occluded" — the occlusion fraction is simulator-side (privileged at training, inferred). The real
   RCNN is used only at test.
4. **Action space.** Gripper dx, dy on a plane via "An inverse kinematics solver"; camera: "move the
   camera along the horizontal plane, within a rectangular region. The camera can move up to 3 cm per
   time step and not more than 20 cm from the origin. We experimented with camera rotation in addition
   to just panning, but found that it did not help and was not used."
5. **Learning method.** DDPG + HER; modular actor-critic; best variant "cam-active-abstr" (the gripper
   actor sees only the detected object location, not the image embedding).
6. **Reward (verbatim).** "The agent receives a −1 reward for every step it has not achieved the goal.
   When the object is within a tolerance radius 2 cm from the goal location, the episode ends with
   success." Auxiliary variant: "an auxiliary visibility reward being 0.25 in value for every step that
   the object detector detects the object successfully".
7. **Success criterion.** Downstream: the push succeeds within 2 cm.
8. **Baselines.** cam-static, cam-static-image, cam-active-full, cam-active-abstr, the visibility-reward
   variant, and from-scratch. **No random baseline.** Table 1 (verbatim rows, active / abstr / vis
   reward / success): "yes yes no 0.663 ± 0.038", "yes yes yes 0.574 ± 0.019", "yes no no
   0.523 ± 0.030", "no – no 0.618 ± 0.008".
9. **Evaluation protocol (verbatim).** "In all our results, we report the fraction of successful
   completions in 100 episodes in 3 training runs starting from different random seeds." Figure 3:
   "Shaded area shows 1 standard error on the mean". No CI, no test, no pairing.
10. **Sim-to-real.** None.
11. **Feasibility.** The camera is box-constrained (20 cm, 3 cm/step). Executed-vs-commanded, IK
    failures: **NOT REPORTED.**
12. **Limitations (their words).** "Limitations of the current framework is that state estimation is
    memoryless, in other words, our object detectors operate independently at every frame."
13. **For us — the four claims in our record, verified against the PDF.**
    - Auxiliary visibility reward hurt, 0.663 → 0.574: **VERIFIED** (Table 1). Their explanation: "We
      found such visibility reward did not help ... This agrees with the observation from [2] that HER
      does not work well with dense rewards." The mechanism is HER-specific; it does not transfer to
      PPO with dense shaping without argument.
    - Curriculum was necessary: **VERIFIED**. "we were unable to learn a successful manipulation policy
      in the environments with distractor objects under any architecture, starting from random weights
      ... Therefore, all our experiments in environments with distractors use pretraining in
      environments without distractors."
    - Camera rotation did not help: **VERIFIED** (quote in field 4).
    - Memorylessness named as the limitation: **VERIFIED** (field 12).
    Three training seeds with 100 evaluation episodes each is CoRL precedent.

### P8 — Fujita et al. (Preferred Networks)

1. **Citation.** Yasuhiro Fujita, Kota Uenishi, Avinash Ummadisingu, Prabhat Nagarajan, Shimpei
   Masuda, Mario Ynocente Castro. "Distributed Reinforcement Learning of Targeted Grasping with Active
   Vision for Mobile Manipulators". arXiv 2007.08082 v2, 14 Oct 2020. Venue: none stated in PDF.
   DOI: none.
2. **Problem.** Grasp a goal-image-specified object from a cluttered tray (4–10 objects); wrist camera on
   an HSR mobile manipulator; clutter occludes; objects move under interaction.
3. **Observation space (verbatim).** "the RGB image from the wrist camera of the robot, a binary
   open/close state of the gripper, the z-position of the gripper, and the number of timesteps remaining
   in the episode" plus the goal image; "# stacked frames 4". No privileged split.
4. **Action space (verbatim).** "a gripper pose change (3D position displacement and rotation along
   z-axis) and an open/close toggle command of the gripper. The gripper pose changes are done with
   respect to the camera's reference frame". The camera moves with the gripper; no separate camera
   action. Executor: EMPTY.
5. **Learning method.** Goal-conditioned QT-Opt + HER + mirroring + frame stacking + target
   lower-bounding; distributed synchronous SGD to 128 GPUs; episode length 20.
6. **Reward (verbatim).** "A reward of 1 is given at the end of an episode if the robot successfully
   grasps the target object. A small negative reward −p is also given at each timestep to encourage
   faster task completion." p = 0.05.
7. **Success criterion.** Downstream: the target object is grasped.
8. **Baselines.** Ablations (+H, +M, +F, +L) and untargeted QT-Opt. **No random baseline.**
9. **Evaluation protocol.** "# evaluation episodes during training 100"; Table III "re-evaluated for
   1000 test episodes"; objects split "into a training set (90%) and a test set (10%). The test set is
   used exclusively to evaluate the agent." Seeds: EMPTY (single run per configuration, inferred).
   No CI, no test.
10. **Sim-to-real (verbatim).** "Out of the 40 trials, our system succeeds in targeted grasping 25
    times." (62.5 % real vs 66.3 % sim.) "The most common failure scenario is a grasp of a distractor
    object instead of the desired target object, which constitutes 11 of the 15 failures."
11. **Feasibility.** **NOT REPORTED.**
12. **Limitations (their words).** "simulation-to-real (sim2real) transfer of a vision-based
    manipulation system is a difficult challenge in itself."
13. **For us.** A per-step time penalty (p = 0.05) in the reward, adopted without ablation. Frame
    stacking (N = 4) ablated: "Data augmentation with mirroring and frame stacking do not make a
    noticeable difference in success rates in this setting."

### P9, P10 — citation only (NOT RETRIEVED, see §5)

- **P9.** C. Lehnert, D. Tsai, A. Eriksson, C. McCool. "3D Move to See: Multi-perspective visual
  servoing towards the next best view within unstructured and occluded environments." IROS 2019,
  pp. 3890–3897. DOI 10.1109/IROS40897.2019.8967918. Cited by P3 (its [17]) and P4 (its [14]). P4's
  description of it: "computing the gradient based on the surface area of a target object and servoing
  the camera along the gradient improved the target perception. However, they used a special
  multi-camera setup to compute the gradients".
- **P10.** T. Zaenker, C. Smitt, C. McCool, M. Bennewitz. "Viewpoint Planning for Fruit Size and
  Position Estimation." IROS 2021, pp. 3271–3277. DOI 10.1109/IROS51168.2021.9636701. P3's baseline
  (its [25]); P3's description: "an open-source, traditional search-based method that determines the
  next viewpoint based on expected information gain to construct an octree map of fruit regions."

---

## 2. Comparison table

"Priv." = available at training only. "Depl." = available at deployment. Our row is filled from
`PERCEPTION_SPEC_V1.md` (§2, §5), `PERCEPTION_CONTROL_STRATEGY_V3` amendments (o) and (n),
`AP_EPISODE_CONTRACT_first_stop_v1.md`, and HANDOFF_STEP71.

| paper | observation: priv. / depl. | action space | executor handling | success criterion | baselines | seeds | statistics |
|---|---|---|---|---|---|---|---|
| P1 AAWR | priv.: target mask + bbox (critic). depl.: wrist RGB 84², 6-step EE history, occupancy grid | 6-D EE Cartesian + angular velocity, chunk 5 | DROID Franka; joint mapping NOT REPORTED | Search rubric (image) AND π0 Completion (downstream); Steps, T_max 300 | AWR, BC, Exhaustive (scripted), π0, VLM+π0; no random | sim 10; real 18 trials | mean ± SE; no CI/test |
| P2 APPLE | none priv. (label in loss only); depl.: tactile image + sensor pos, full history | 2-D displacement in [−1,1]² | kinematic sensor placement; no arm | prediction accuracy / error | APPLE-RND (uniform random actions, perception trained), HAM | 5 training | mean ± std; held-out objects; no CI/test |
| P3 Li & Kasaei | none priv.; depl.: RGB-D + 6-DoF pose delta | 6-D camera twist (local frame), ACT chunk 5, 10 Hz | MoveIt | image appearance: "fully and unobstructed" | RVP (success not reported numerically); no random | none | 13/15, 10/15; no CI/test |
| P4 Burusa | ROI prior given; depl.: RGB-D, masks, voxel map | 5-DoF viewpoint, gradient step α = 0.065 | ABB IRB 1200; joint mapping NOT REPORTED | perception metrics (coverage, F1, recall within 2 cm, σ) | SamplingNBV, Random (random local candidate) | none (deterministic) | means over 16 / 288 trials; no CI/test |
| P5 See2Act | priv.: object states + renderer (digital twin). depl.: single image / depth | keyframe EE pose; camera pose derived from action | "near-perfect motion planner"; failed plans excluded | downstream task success (1–2 mm insertion) | fixed-view, multi-view, entropy view selection, C3DM; no random | EMPTY | 50 trials/task; RLBench 4 evals; no CI/test |
| P6 Scaffolder | priv.: side cam + wrist cam. depl.: occluded RGB + proprio + touch | gripper velocity + force | EMPTY | task return / success | AAC, RMA+, Informed Dreamer, Guided Obs., DreamerV3; no random | 4–10 training | median ± SE; no CI/test |
| P7 Cheng | priv. (training): simulated detector on occlusion fraction. depl.: RGB + detected centroid + gripper pos | gripper dx,dy + camera dx,dy (≤ 3 cm/step, 20 cm box) | IK solver (gripper); camera kinematic | downstream: push within 2 cm | static-camera variants, aux-reward variant; no random | 3 training | fraction over 100 episodes, ± SE; no CI/test |
| P8 Fujita | none priv.; depl.: wrist RGB ×4 stack + gripper state + goal image | camera-frame gripper pose delta + toggle | EMPTY | downstream: target grasped | ablations; no random | EMPTY | 1000 test episodes; no CI/test |
| **ours (AP, sim-v1 / dev/hw-mainset)** | priv. (training/critic and all current scripted drivers): analytic `visible_fraction`, true target point. depl.: `u,v`, `c_hat`, `point_cam`, `border`, `live`, `claim`, `vf_hat`, executed/commanded ratio (`PERCEPTION_SPEC_V1` §2) | 2-D tangential unit direction on the viewing sphere, `A_max = 0.30`; no radial (§5) | analytic roll-free OSC pointing on 6 joints in the 0.9 envelope; range-band barrier; wall-aware joint-bound projection; joint-rate CBF; **returns executed tangential velocity; the policy observes executed vs commanded** (§5) | **correct-stop@300 under `first_stop_v1`**: the deployable (p) stop (`vf_hat ∈ [0.90, 1.036]` AND claim, 10 consecutive decisions) scored against true `vf ≥ 0.90` at s_(k−1); planned secondary: localisation error at handover vs a 20 mm bar | blind circle 149/384; D4 memory 178/384; oracle 170/384 (all drive on privileged vf) | 3 evaluation scene seeds × 128 = 384 paired scenes; **0 training seeds so far** (3 proposed) | paired per-scene Tango score interval + Nam NI test; A/A control band ±2.9 pp (STEP71) |

---

## 3. Cross-paper synthesis

### A. Baseline convention

Who uses a random or blind comparator, and how it is built:

| paper | random/blind row | construction | score |
|---|---|---|---|
| P2 | APPLE-RND | uniform random ACTION each step; same net, perception still trained | CircleSquare 68 % vs 97 %; TactileMNIST ≈74 % vs 89 % |
| P4 | Random | random VIEWPOINT from a local candidate ball (0.1 m) each step | occluded-node recall 20.5 vs 41.8 (5 views); coverage 70.4 vs 93.8 (20 views) |
| P1 | Exhaustive | scripted fixed-order sweep of all hiding spots — undirected but persistent, not random | Search 64.2 vs 92.4 (Bookshelf-P); Search 96.0 vs 81.3 (Bookshelf-D) |
| P3, P5, P6, P7, P8 | none | — | — |

Two of eight papers use a random control; both build it as a **per-step resample** (random action, or
random local viewpoint), with the rest of the pipeline held fixed. None uses a deterministic blind
trajectory. P1's Exhaustive is the only persistent undirected comparator, and it beats the learned
policy on one task's search score while losing on time.

**Our blind circle is a persistent, deterministic sweep. It is P1's Exhaustive analogue, not P2's or
P4's random analogue.** The literature's random comparator is a RANDOM-DIRECTION driver: resample the
2-D tangent each step, same executor, same stop, same perception.

**Recommendation.** Keep the circle as the primary comparator: it is already measured on all 384
scenes, it is persistent (so it is the harder of the two undirected bars, inferred, not measured), and
its gap to D4 is resolvable at this sample size. **Add a pre-registered RANDOM-DIRECTION driver as the
convention row**, reported beside it. If random-direction scores above the circle, the pre-registration
must say in advance which one gates the claim; the safe rule is "the higher of the two undirected
rows". Cost: three cells, no training. Without the random row a reviewer from the P2/P4 lineage will
ask why the conventional control is missing.

### B. Seed and statistics convention

| paper | training seeds | evaluation | dispersion | CI / test / pairing |
|---|---|---|---|---|
| P1 | 10 (sim); real = 1 policy | 100 trials (sim); 18 trials (real) | ± SE | none |
| P2 | 5, from scratch | held-out objects | ± 1 std | none |
| P3 | none | 15 / 15 | none | none |
| P4 | none (planner) | 16 / 288 trials | none | none |
| P5 | EMPTY | 50 trials; RLBench ×4 | ± (std, inferred) | none |
| P6 | 4–10 | curves | median ± SE | none |
| P7 | 3 | 100 episodes | ± SE | none |
| P8 | EMPTY | 1000 episodes | none | none |

The visible norm for learned policies is **3–10 training seeds** (P7 = 3, P2 = 5, P6 = 4–10, P1 = 10
in sim). Every paper reports a mean or median with SE or std. **No retrieved paper reports a
confidence interval, a significance test, or a paired per-scene analysis.** Evaluation counts range
from 15 to 1000; nobody separates render replicates from scene samples from training seeds.

**Decisions.**
- Three training seeds sits at the floor of the norm, with CoRL 2018 (P7) as the direct precedent. It is
  defensible if stated as the floor; five (P2) is the safer number if F3 allows.
- The paired Tango/Nam procedure with an A/A control is stricter than anything in the retrieved set.
  The task brief says "paired McNemar"; STEP71 replaced that with the Tango score interval and the Nam
  one-sided test on the same statistic. Either is more rigorous than the convention; cite STEP71's
  procedure, not McNemar.
- P6's median ± SE over 4–10 seeds and P2's "all models trained from scratch for each seed" are the
  phrasings to mirror when reporting policy-level dispersion.

### C. Success-criterion convention

| criterion | papers |
|---|---|
| image appearance (target visible / centred / unobstructed) | P3 (sole criterion); P1 (Search rubric, one of two) |
| information / estimation metric | P2 (accuracy, error); P4 (coverage, F1, recall within 2 cm) |
| downstream task success | P1 (Completion), P5, P6, P7, P8 |

Five of eight score the downstream task; one scores image appearance alone; one scores both. **P1 is
the model for our position**: report the image-appearance endpoint (their Search, our correct-stop)
next to the downstream proxy (their Completion, our localisation error at handover against the 20 mm
bar). P1's handoff gate, two consecutive detections five steps apart, is the closest published analogue
of our ten-frame claim window.

**Decision.** Keep correct-stop@300 as the frozen primary. Present the planned localisation-error
calibration as the downstream proxy and say that correct-stop is an image-appearance criterion at a
deployable stop, the same category as P1's Search rubric and P3's "fully and unobstructed". Do not call
it a manipulation outcome.

### D. The feasibility gap

Every statement found about arm constraints limiting viewpoint planning:

- **P3** (the key one, verbatim): "RVP almost always found an ideal viewpoint but did so without
  considering robotic workspace constraints, requiring exaggerated arm movements that are impractical
  for real-world applications." And: "the robot arm required only minimal movement to achieve these
  adjustments, making our method practical for real-world constraints." Neither is measured.
- **P1**: "there are many informative viewpoints that are difficult to reach due to physical
  constraints." Not measured.
- **P5**: "We assume a near-perfect motion planner and report only trials in which the planned
  trajectory is successful." Infeasible trials are removed from the denominator.
- **P4**: reports trajectory distance as an efficiency metric; nothing on reachability.
- **P7**: the camera is confined to a 20 cm box at 3 cm/step; nothing on blocked commands.
- P2, P6, P8: nothing.

**Executed-versus-commanded motion, joint-limit blocking, or constraint activity is NOT REPORTED in any
of the eight papers retrieved.** Three of them name the problem in prose; one removes it from the
denominator.

**Decision.** "An executor contract that returns executed tangential velocity and exposes the
executed/commanded ratio to the policy" is defensible as a named contribution, phrased as "not
reported in the papers retrieved". The exec-over-cmd rename in Phase A1 should describe exactly what
the ratio is (wall-projected over raw command) so the claim survives scrutiny.

### E. The privileged / deployable split — their words

- **P1**: "asymmetric"; "privileged observations o^p_t"; "augmented observation o⁺_t = (o_t, o^p_t)";
  "partial observation o_t"; section labels "Privileged Training" and "Unprivileged Deployment";
  "asymmetric learning setting in which the state s_t or privileged observations o^p_t from additional
  sensors are available during offline / online training time, but not during policy deployment."
- **P6**: "sensory scaffolding"; "target observations o⁻_t"; "privileged camera observations o^p_t";
  "scaffolded observations o⁺_t = [o⁻_t, o^p_t]"; "privileged information (Vapnik & Vashist, 2009)".
- **P2**: no split.

**Decision.** Adopt "privileged observations" (training only) and "target observations" (deployment),
citing P6 for the setting and Vapnik & Vashist 2009 for "privileged information"; cite P1 for the
asymmetric critic. "Deployable" is our word; keep it as a gloss on "target", not as a term. Do not
re-derive the setting.

### F. Chunking under constraints

P3: ACT with chunk k = 5, closed loop at 10 Hz, exponential temporal ensemble over the k predictions
with decay m = 0.01 (near-uniform weighting), 50 demonstrations, executed through MoveIt. P1: chunks of
length 5 on Cartesian velocities. Neither reports what happens to a chunk when the executor projects
or clips it.

**Decision.** A future ViA escalation starts from k = 5 at the policy rate with near-uniform temporal
ensembling, and must add the invalidation rules the integrated plan already lists (§8 of the plan),
since no retrieved paper handles chunk truncation under a constraint layer.

---

## 4. WHAT WE SHOULD CHANGE

Only changes the retrieved papers justify. Each carries its source.

1. **Add a pre-registered random-direction driver as the convention comparator, beside the circle.**
   P2: "actions are sampled uniformly at random throughout training. Importantly, while the policy
   remains random, the perception module is still trained". P4: "The random planner picked a viewpoint
   at random from the set of candidates. This planner was used as a baseline to verify that our method
   worked better than random selection." No retrieved paper uses a deterministic blind trajectory as
   its random control. Pre-register which undirected row gates the claim before either cell runs.

2. **Report the downstream proxy beside the frozen endpoint, P1-style, and label correct-stop as an
   image-appearance criterion.** P1 reports "Search %" (rubric on the image) and "Completion: the
   grasping success rate of π0 ... after switching". Our correct-stop is in the Search category; the
   localisation-error study is the Completion analogue.

3. **Adopt the published vocabulary.** P6: "target observations o⁻_t", "privileged observations o^p_t",
   "scaffolded observations o⁺_t"; P1: "asymmetric", "Privileged Training / Unprivileged Deployment".
   Cite Vapnik & Vashist 2009 for "privileged information" as both do.

4. **State the seed count against the norm, and prefer five if F3 allows.** P7: "3 training runs
   starting from different random seeds"; P2: "5 random seeds per method, with all models trained from
   scratch for each seed"; P6: "4-10 seeds". Three is the floor of the visible range, not the middle.

5. **Cite STEP71's Tango/Nam procedure, not "paired McNemar", as the yardstick.** No retrieved paper
   reports a CI, a test, or pairing; the thesis can say so with the table in §3B. The task brief's
   phrase should be updated to match what was built.

6. **Keep the executor contract as a named contribution, phrased "not reported in the papers
   retrieved".** P3's critique of RVP is the anchor; P5's "report only trials in which the planned
   trajectory is successful" is the counter-example of what not to do.

Not changed, with the reason:
- **The dense-visibility reward question (D2).** P7's 0.663 → 0.574 was under HER, and the authors
  attribute it to HER: "HER does not work well with dense rewards." It is a caveat for the pre-
  registration, not evidence against dense shaping under PPO. P8's per-step penalty p = 0.05 is
  precedent for a time cost, unablated.
- **Frame stacking.** P8 ablated N = 4 and found it "do[es] not make a noticeable difference"; P1's
  sim task uses a 3-frame stack. Neither supports changing the plan's "frame stacking first" order.
- **The 0.90 threshold and the ten-frame window.** Nothing retrieved bears on the number; P1's
  two-consecutive-detection gate is the only analogue and is a different quantity.

---

## 5. NOT RETRIEVED

| item | reason | what was obtained |
|---|---|---|
| P9 Lehnert et al., 3D Move to See | IEEE Xplore, no open PDF found; arXiv API search returned nothing | canonical citation + DOI via Crossref; secondary descriptions from P3 and P4 |
| P10 Zaenker et al., Viewpoint Planning for Fruit Size and Position Estimation | IEEE Xplore, no open PDF found | canonical citation + DOI via Crossref; P3's description |
| optional: Calli, Caarls, Wisse, Jonker, "Viewpoint optimization for aiding grasp synthesis algorithms using reinforcement learning", Advanced Robotics 2018 | not attempted beyond citation (optional, paywalled) | DOI 10.1080/01691864.2018.1520145 |
| optional: Wang, Li, Zhang, Guo, "Observe Then Act: Asynchronous Active Vision-Action Model for Robotic Manipulation", IEEE RA-L, April 2025 | not attempted beyond citation (optional, paywalled) | DOI 10.1109/LRA.2025.3541334 |

No row in §1 or §2 is filled for these four.

## 6. Search coverage

Ten named papers plus two optional ones, retrieved through arXiv (P1–P6, P8), PMLR (P7) and Crossref
(P9, P10, optional). No forward or backward citation search was run. Papers cited inside the retrieved
set that would bear on the same decisions and were NOT read: Xiong et al. 2025 "Vision in Action" (ViA,
arXiv 2506.15666), Chuang et al. 2025 "Active vision might be all you need", Kerr et al. 2025 "Eye,
Robot", Dass et al. 2025 "Learning to look", Novkovic et al. 2020, Pitcher et al. 2024, Zeng, Zaenker &
Bennewitz 2022 (DRL NBV in agriculture), Yi et al. 2024 (grape harvesting view planning). Any "not
reported in the papers retrieved" statement above is bounded by this list.
