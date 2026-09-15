# D2 BEST / physical return / verify — engineering draft

Separate from first_stop_v1 and V-HALT. No deployment or reaching acceptance is claimed. Prepare during seed 1; freeze fixture IDs, controller, budgets, thresholds and source hashes before any new Isaac return experiment.

Sequence: SEARCH → eligible candidate → bounded settle/HOLD and measurement → update BEST → continue search → physical RETURN → fresh VERIFY → USABLE candidate / PARTIAL / HIDDEN. A BEST score is relative and does not require 0.90. Candidate acceptance must not read true visibility. A ten-frame historical acceptance window does not, by itself, establish the correct BEST-ranking window.

Initial pilot evaluates held-window median vf_hat with LIVE association and finite observations as eligibility. Record confidence and localization stability separately; do not silently invent a weighted score. Candidate triggers, hold duration, hysteresis and outlier policy are to be calibrated on development fixtures and then frozen. A filtered score from a moving trajectory cannot simply be assigned to its final q. Store measured left q, right q/context, optical pose, timestamp, target association/estimate, quality-window samples, source flags, and controller state needed to reproduce the pose.

Return uses a bounded joint-space nominal reference through a qualified runtime executor; never teleport or write q directly. E0 has no inter-arm barrier, so it cannot establish runtime inter-arm safety. Qualify return first on admissible separated fixtures and report contacts, margins and tracking; coupled safety/yielding remains separate. Stop a return on infeasibility or changed scene validity. Right nominal HOLD is not a guarantee that right q is unchanged.

Measure stored-to-returned camera and joint error, vf_hat change, target-estimate shift, validity/association retention, settling/return time, failure count and safety traces. Ground-truth localization/view quality may be used offline to assess ranking and return fidelity, never to pick BEST or accept handover. Repeated views quantify both estimator variability and motion effects. A stored best view is recoverable only within measured tolerances, not guaranteed forever.

Charge search, candidate HOLD, return, verification and refinement to a shared total budget; reserve return time before the search budget expires. Compare SEARCH+BEST+RETURN+VERIFY against the same supervisor with refinement, on a separately frozen SEARCH-best pool. Give both baselines equivalent rollback and time. A best-so-far buffer inside refinement is a new supervisor experiment, not part of Phase D retroactively.

HOLD is a deterministic supervisor mode; VERIFY always uses fresh observations. During later reaching left nominal remains HOLD, right nominal switches to v5-R only at accepted handover, with the qualified safety layer active. Define usable_view_v2 from downstream localization and reach evidence; true range error is an offline label, not an online gate. Measure both bearing and range errors before claiming which limits usability. Historical CLEAR remains unchanged.

Not yet fixed: fixture list, return gains/path limits, settling/quality thresholds, total budget, minimum return-fidelity bar and usable-view contract. Therefore this is a concrete preparation draft, not a ready-to-run return trial.
