# NICO reaching-agent research update — source revision 2.1

This package is an updated source snapshot of the uploaded agent code. It is not a complete Unity project and has not been compiled or simulated in this environment.

## Changes implemented

### 1. Strict action-space validation

- `NicoReach02.OnActionReceived` now requires the received continuous-action count to equal the NN-controlled-joint count exactly.
- It no longer truncates extra actions or silently leaves joints uncontrolled when too few actions arrive.
- Any mismatch logs a fatal error, disables the DecisionRequester and Agent, and invalidates the run. If startup inference validation fails before the CSV logger exists, a standalone failure marker is written to the project-level `NicoEvaluationResults` folder; later failures are recorded by the logger's failure marker.

### 2. Four-parameter stable-hold criterion

- The success predicate is now: position tolerance + optional velocity tolerance + optional acceleration tolerance, all satisfied for N consecutive Unity physics samples.
- The four numeric parameters are position tolerance, velocity tolerance, acceleration tolerance, and N.
- `Require Velocity Condition` and `Require Acceleration Condition` are independent Inspector toggles. When disabled, the relevant measurement is still sampled and reported where valid; it is simply omitted from the success predicate.
- N is counted in `FixedUpdate` physics samples rather than Agent decisions, so its physical duration is not changed by the decision period.
- Relative speed is measured from the nearest parent articulation/rigidbody point velocity where available, with synchronized finite-difference position fallback. Relative acceleration is a finite difference of relative velocity over Unity fixed time.
- Successful-sequence maximum speed and acceleration are recorded across all N samples. A maximum is left blank if its measurement was not valid for every sample in the sequence.
- Success remains latched once achieved, while the separate episode-end consecutive-step counter continues tracking the trailing stable streak (which may later return to zero if the robot leaves the tolerance region).
- The successful-sequence distance standard deviation is calculated over exactly the qualifying N samples; unsuccessful candidate windows are discarded.
- First reach, terminal proximity at episode end, and N-step stable hold are separate outputs. The curriculum uses the new stable-hold success result.

### 3. Episode reset isolation and synchronization

- `OnEpisodeBegin` pauses the DecisionRequester while the robot and target are reset.
- Target rigidbody linear/angular velocity is cleared when such a body exists; transforms are synchronized.
- A coroutine waits across a fixed update and the following frame before seeding the episode's metric histories and re-enabling the DecisionRequester.
- Agent actions received before this barrier are ignored.
- Smoothness, stable-hold finite-difference history, physical-joint movement accumulators, per-joint movement state, swivel history, command-profile samples, initial distance baselines, and physics/decision timing counters are reset/reseeded at the new episode origin.
- This is intended to keep a previous episode's final phase and reset teleport from contaminating the next episode. Confirm Unity's actual execution order and articulation synchronization in the target scene.

### 4. Physics-to-decision timing logs

- `JointController` counts physics samples accumulated between Agent decisions.
- Each evaluation row logs average, minimum and maximum physics samples per Agent decision.
- The episode summary includes descriptive statistics for these values.
- The Python analysis validates finite, positive, internally consistent timing records, fixedDeltaTime and timeScale, and requires aligned per-episode timing to match before paired target-level checkpoint deltas are emitted.

### 5. Swivel-angle singularity gaps

- Invalid SEW samples break angular continuity. The next valid sample starts a new unwrapped segment; no inferred angle difference is added across a singular gap.
- Range is the maximum range within a single contiguous valid segment.
- Angular travel is accumulated only between immediately adjacent valid samples.
- Episode CSVs distinguish complete traces from partial observed measurements and record adjacent-valid-pair counts.
- Profile CSVs contain `ContinuitySegmentId`; Python interpolation treats segments independently and does not bridge singularity gaps.
- Complete and partial swivel statistics are summarized separately.

### 6. Fail-closed evaluation logging

- Fixed evaluation requires durable CSV and metadata output. The legacy Inspector `Write Fixed Evaluation CSV` toggle is retained for serialization compatibility but fixed evaluation logs regardless; a disabled toggle produces a warning.
- Episode, joint-command profile, swivel-profile, metadata and summary write failures mark the run invalid, log the failure, write `NicoEvalFailure_*.txt` where possible, and stop the run. Startup validation failures occurring before logger construction also attempt to persist a standalone marker.
- A missing logger at episode completion is now fatal instead of allowing an unlogged episode to count as complete.
- The completed episode count is advanced only after the episode output is written successfully; summary completion verifies the requested count.

### 7. Run metadata and comparison gates

- Each fixed evaluation writes a JSON sidecar with schema version `2.1`.
- The sidecar includes Unity/scene/platform identity; Agent, target and end-effector hierarchy paths; spawn volume transform and box; target scale, box and rigidbody configuration; initial-pose enable/path; configured joint/drive/transform information; continuation-chain relationships and coupling ratios; success/reach/reward/controller parameters; expected action/observation counts; decision requester settings; and fixed-time/physics solver settings.
- Python's target-set check still verifies ordered episode IDs and target coordinates, but it no longer implies protocol equivalence.
- Python separately checks exact comparison-metadata compatibility and observed timing compatibility. Paired per-target deltas are created only when all three checks pass.
- The model identifier is only the ONNX asset's name/type, not a cryptographic file hash. Trainer YAML, ML-Agents/Unity package versions and full build/revision identity are not included because they are not accessible from the uploaded source snapshot.

### 8. Gaussian speed-profile similarity

- A new `GaussianSpeedProfileSimilarity01` metric compares the normalized 101-point episode-start-to-first-reach speed curve to its best-fit unit-peak Gaussian.
- The fit searches centre `mu` from 0.25 to 0.75 and sigma from 0.06 to 0.35 in 0.01 increments, preventing an extremely broad near-flat Gaussian from replacing a bell-shaped speed profile.
- Score: `clamp(1 - RMSE(observed normalized speed, fitted Gaussian), 0, 1)`; higher is closer and 1 is an exact sampled-curve match.
- The fit centre, sigma, RMSE and validity are also logged to CSV/TensorBoard and included in analysis plots/summary.
- This is a custom descriptive fit score, not a probability or a standardized universal movement-quality measure. Its grid/bounds and interpretation require justification or calibration in the paper.

### 9. Start-to-first-reach smoothness profile

- Movement-onset threshold/cropping was removed from the smoothness evaluator.
- Sampling begins at the first post-reset physics-synchronized posture (normalized phase 0) and ends at the first `Reach Distance` crossing (normalized phase 1).
- Cartesian dimensionless squared jerk and the minimum-jerk speed-profile comparison use this entire interval; post-reach settling samples are excluded.
- The normalized rest-to-rest minimum-jerk speed reference is `16*u^2*(1-u)^2`.
- The first observed speed-profile point is anchored at zero on the assumption that the reset clears articulation velocity. The final speed at first reach remains measured and is not forced to zero.
- A smaller reach threshold changes where the segment ends, but does not mathematically guarantee that the robot has stopped. A rest-to-rest observed trajectory would need a different endpoint definition, such as a decelerated/settled endpoint.

## Files changed

- `NicoReach02.cs`
- `Control/JointController.cs`
- `Evaluation/StableHoldEvaluator.cs`
- `Evaluation/ReachingSmoothnessEvaluator.cs`
- `Evaluation/SwivelAngleEvaluator.cs`
- `Evaluation/FixedEvaluationCsvLogger.cs`
- `Evaluation/EvaluationMetricsReporter.cs`
- `analyze_nico_evaluation.py`
- `IMPLEMENTATION_NOTES.md`
- `SEW_SWIVEL_METRIC.md`
- `RESEARCH_UPDATE_CHANGELOG.md`

## Validation performed for this source update

The Python script passed `py_compile`, a synthetic end-to-end two-run analysis, and negative validation cases for incomplete metadata, row/metadata disagreement, timing mismatch, and malformed target-region metadata. The synthetic pass exercised paired target deltas, Gaussian plots, swivel singularity-gap resampling, and the CSV/summary pipeline. C# source was checked statically for stale member names, duplicate Inspector fields, balanced lexical delimiters, and episode CSV header/row field-count consistency. No C# compiler or Unity Editor was available, and the archive lacks the scene, prefabs, ML-Agents package manifest, trainer configuration, and ONNX model. Unity compilation, installed-package reflection compatibility, runtime synchronization, physical measurements, and actual target reachability therefore remain unverified.
