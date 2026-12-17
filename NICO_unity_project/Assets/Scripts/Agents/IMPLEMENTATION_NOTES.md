# NICO reaching updates

## 1. Physical joint-motion reward

`NicoReach02` now has two Inspector fields under **Physical Joint-Motion Penalty**:

- `Joint Motion Penalty Weight` (default `0.5`): scales actual physical joint movement.
- `Apply Joint Motion Penalty Only After Reach` (default `true`): applies this term only after the end effector first enters `Reach Distance`.

This is separate from the existing `movementWeight`. The existing term penalizes the accumulated action command. The new term samples physical articulation coordinates at physics frequency, sums absolute changes between physics samples, normalizes each joint's movement by its full drive range, and averages across NN-controlled joints and their coupled continuation joints. Sampling at physics frequency means a small oscillation that returns to its starting coordinate between Agent decisions is still counted.

The first physics sample after each episode reset establishes the baseline and is not included. Tune the new weight empirically; `0.5` is an initial value, not a universal optimum. Set the post-reach-only toggle to `false` to penalize physical joint movement during reaching too.

## 2. Per-joint fixed-evaluation measurements

Fixed evaluation records every configured right-hand joint with degrees of freedom, plus its associated continuation joints. Start and end angles are valid only when the first and final physics samples themselves are geometrically valid; the reach angle is valid only when the first-reach sample is valid. Invalid endpoint fields remain blank rather than silently substituting a nearby sample. The per-episode CSV adds:

- `JointTravelFractionOfRange__...`: total absolute travel during the complete episode divided by the joint's full drive range.
- `JointTotalAbsTravel__...`: total absolute travel in physical joint units (`deg` for revolute joints, `m` for prismatic joints).
- `JointNetDisplacement__...`: final minus initial physical coordinate.
- `JointRangeOfMotion__...`: maximum minus minimum physical coordinate during the episode.
- `JointPostReachTravelFractionOfRange__...`: absolute travel after first reaching the target, normalized by the full joint range.
- `JointPostReachTotalAbsTravel__...`: post-reach absolute travel in physical units.
- `EffectiveActionChangeMagnitude` and `EffectiveMaxAccumulatedChange`: the effective controller parameters in force for that episode.

The first synchronized physics sample is used as the movement baseline, so episode-reset teleports are excluded. Post-reach fields are blank for episodes that never reach the target.

## 3. Python analysis outputs

Run the updated script as before:

```bash
python analyze_nico_evaluation.py /path/to/NicoEvaluationResults
```

In addition to the existing analyses, it creates per-run joint movement boxplots and episode-by-episode line plots for both complete-episode and post-reach travel, plus `joint_movement_summary.csv`. It also plots the effective action-change magnitude and maximum accumulated change by evaluation episode.

Older CSV files remain loadable; they simply do not contain the new joint movement columns.

## 4. Validation boundary

The Python script was syntax-checked and exercised against a synthetic episode CSV, including the new joint columns and post-reach plots. Unity C# compilation and physics behavior still need to be verified in the target Unity project because the uploaded archive does not include the Unity scene, prefabs, package manifest, or ML-Agents project configuration.

# Additional evaluation and reset updates

## 4. Whole-episode accumulated-command profiles

Fixed evaluation now writes a second time-series file alongside the existing per-episode CSV:

`NicoEvalJointCommandProfiles_<run>_seed<seed>_<timestamp>.csv`

A sample is recorded at episode start (decision 0) and after every Agent decision. It records the current `CurrentJointChanges` accumulator for every tracked joint. Primary NN-controlled joints use their own accumulator; coupled continuation joints are shown using the same thumb/non-thumb ratio used by `JointController`; fixed joints are zero because they have no NN action accumulator.

The file contains both the command in drive units and the command divided by `EffectiveMaxAccumulatedChange`, so the normalized command lies in [-1, 1] when the maximum is positive. It is an accumulated **controller command**, not a physical angle or measured joint velocity.

For successful episodes the logger maps each reaching segment to phase 0..1, where 0 is the first physics-synchronized episode sample and 1 is the first decision where `distance <= Reach Distance`. The post-reach segment maps to (1, 2], with 2 at the end of the configured post-reach decisions. Python interpolates these profiles onto a shared phase grid and plots each joint's mean ± one sample standard deviation across successful evaluation episodes. Failed episodes are retained in the raw time-series CSV, but are excluded from this reach-anchored aggregation because they have no first-reach event to define phase 1.

The Python output is `joint_accumulated_command_profiles_<run>.png` plus `joint_accumulated_command_profile_mean_std.csv`.

## 5. Optional JSON initial joint pose

`NicoReach02` now has **Load Initial Joint Pose From File** and **Initial Joint Pose File Name** settings. When enabled, it reads a JSON file from `Assets/StreamingAssets` once during Agent initialization. The default example is `StreamingAssets/NicoInitialJointPose.json` in this source bundle; in a Unity project it belongs at `Assets/StreamingAssets/NicoInitialJointPose.json`.

Example format:

```json
{
  "joints": [
    { "jointName": "r_example_joint", "targetValue": 12.0, "unit": "deg" },
    { "jointName": "r_example_prismatic", "targetValue": 0.015, "unit": "m" }
  ]
}
```

Replace the example names with exact `ArticulationBody` GameObject names from the NICO hierarchy. Revolute targets are degrees; prismatic targets are meters. The optional `unit` field is validated when supplied. Values are clamped to each joint's drive limits. JSON entries override the initial drive targets for primary fixed or NN-controlled joints. An explicitly listed continuation joint overrides its usual inherited reset ratio; an omitted continuation joint continues to inherit that ratio. Missing, unknown, duplicate, or ambiguous names are reported, and omitted joints retain their previous Inspector/scene defaults. Disable the toggle to use the previous reset behavior.

The file is loaded once per Unity Agent initialization and reused on every episode reset. To use a different starting configuration, edit the JSON or point the Inspector field to another JSON file in StreamingAssets and restart the scene/Agent.

## 6. Reaching speed-profile alignment

The 101-point normalized speed curve is now generated from the complete physics-synchronized reaching trajectory: u=0 is the first synchronized episode-start sample; u=1 is the first reach-distance event. The initial speed sample is anchored at zero because the episode reset explicitly zeroes joint velocities. The end speed is the estimated speed at first target entry and is not forced to zero. The curve is not sampled during the post-reach stabilization phase.

The per-episode CSV now names the field `EpisodeStartToReachNormalizedSpeedProfile101`. The Python script intentionally skips legacy `NormalizedSpeedProfile101` profiles because those were cropped around detected movement onset and cannot be shifted back to episode start without the original raw samples. Re-run fixed evaluation to generate the corrected profile.

## 7. Validation boundary

The updated Python file is syntax-checked and exercised using synthetic episode and per-decision command-profile CSVs. The Unity C# source still requires compilation and physics validation in the target Unity project; the source archive does not contain the actual project scene, model prefab, or package manifest.


# 8. SEW swivel-angle evaluation (right arm)

Fixed evaluation now includes a physics-frequency SEW (shoulder-elbow-wrist) swivel-angle evaluator. It does not change observations, actions, rewards, target generation, or episode termination.

## Landmark resolution

The evaluator resolves exact, case-insensitive GameObject names under the NICO root:

- Shoulder: `r_shoulder`
- Elbow: `r_lower_arm`
- Wrist: `r_palm`
- Reference frame: `nico`

The NICO root is resolved from the Agent's ancestor hierarchy first; if it is not an ancestor, a unique descendant named `nico` under the Agent's scene root is required. Each landmark name must be unique below that root. Ambiguous or missing names disable only the swivel measurement and produce a Console warning; the reaching Agent and other evaluation metrics continue.

When a landmark has an `ArticulationBody`, the point used is `ArticulationBody.transform.TransformPoint(ArticulationBody.anchorPosition)`, i.e. the joint anchor in world coordinates. If no ArticulationBody is on the named landmark object, `Transform.position` is used as a fallback. The reference axis is the `nico` Transform's local +Y axis in world coordinates (`nico.transform.up`).

## Signed SEW angle definition

Let S, E and W be the world positions of the shoulder, elbow and wrist pivots. The swivel axis is the normalized shoulder-to-wrist vector `u = (W - S) / |W - S|`. The elbow vector and NICO base-up vector are both projected into the plane perpendicular to `u`. The measured angle is the signed `atan2` angle from the projected base-up reference to the projected elbow direction, around `u`:

`psi = atan2(dot(u, cross(referenceProjection, elbowProjection)), dot(referenceProjection, elbowProjection))`.

The sign follows the right-hand rule about the S-to-W axis. Raw samples are in [-180, 180] degrees; an unwrapped sample series is also stored so crossing from +179 to -179 degrees is interpreted as a +2-degree change rather than -358 degrees.

The angle is undefined at SEW singular configurations: (1) the shoulder-wrist axis is too short, (2) the elbow lies almost on the shoulder-wrist axis, or (3) the shoulder-wrist axis is almost parallel to NICO's +Y reference axis. Such samples are explicitly marked invalid, not replaced with zero. The shoulder-wrist distance and both projection magnitudes are included in the raw profile CSV, together with an `InvalidReason` code (`ShoulderWristAxisTooShort`, `ElbowNearShoulderWristAxis`, or `BaseUpNearShoulderWristAxis`), to help diagnose invalid regions. Angular travel is accumulated only between adjacent valid physics samples; movement through singular intervals is not observable from this coordinate and is not counted.

## Timing and outputs

The evaluator samples in `FixedUpdate`. The first physics-synchronized sample is phase 0. The first Agent decision satisfying the existing `distance <= reachDistance` condition marks phase 1. Sampling continues through post-reach stabilization; the final physics sample maps to phase 2. Episodes that do not reach the target retain raw samples and episode-level start/end values where available, but are excluded from the reach-aligned mean profile.

Start and end angles are valid only when the first and final physics samples themselves are geometrically valid; the reach angle is valid only when the first-reach sample is valid. Invalid endpoint fields remain blank rather than silently substituting a nearby sample. The per-episode CSV adds:

- `SwivelConfigurationValid`
- `SwivelStartAngleDeg`, `SwivelAngleAtReachDeg`, `SwivelEndAngleDeg`
- `SwivelMaxContiguousRangeDeg`: maximum angular range within any one contiguous valid segment; ranges are not combined across singularity gaps
- `SwivelObservedAngularTravelDeg`: accumulated absolute angular change between immediately adjacent valid physics samples only
- `SwivelRangeComplete` / `SwivelTravelComplete` and adjacent-valid-pair count, distinguishing complete observations from partial observed data
- valid/invalid sample counts and valid-sample fraction

The additional raw time-series file is `NicoEvalSwivelProfiles_<run>_seed<seed>_<timestamp>.csv`. It contains timestamps, normalized phase, validity and invalid reason, raw and unwrapped angle, shoulder-wrist distance, elbow projection magnitude, and reference projection magnitude.

Run the Python analysis as usual. It creates:

- `swivel_angle_profiles_<run>.png`: per-run mean ± one sample SD and individual episode curves on phase [0,2]
- `swivel_angle_profile_mean_std.csv`: phase-wise mean, sample SD and episode count
- `swivel_angle_range_boxplot.png`
- `swivel_total_angular_travel_boxplot.png`
- `swivel_angle_at_reach_boxplot.png`
- `swivel_angle_metrics_summary.csv`
- `swivel_invalid_sample_reasons.csv`: counts of samples rejected for each geometric singularity reason
- `swivel_angle_mean_checkpoint_comparison.png` when one or more run profiles are available

The Python plot aligns unwrapped-angle branches across episodes using the circular mean of their initial directions. It resamples each continuity segment independently and never bridges invalid singularity gaps. Only episodes that reached the target and have valid phase timing contribute to the mean profile. Large within-segment gaps are also left uninterpolated.

## Interpretation

A nearly flat profile indicates a relatively constant elbow swivel posture. A gradual change during phase 0..1 indicates that the arm changes its redundant elbow configuration while reaching. A stable plateau during phase 1..2 indicates that the arm maintains its swivel posture during post-reach stabilization. The width of the mean ± SD band measures episode-to-episode variability at the same normalized phase; it is not sensor noise or within-episode oscillation. The per-episode range and total angular travel capture within-episode variation.

Neither a larger nor a smaller swivel angle is universally better. The angle is posture-dependent, and the most suitable range depends on NICO's kinematic limits, collision clearance, and task requirements. Compare checkpoints or target sets under the same geometry and reset pose. The valid-sample fraction should be inspected before interpreting profiles: a low value means the arm is often near a SEW singularity, so portions of the curve are not measurable.

The Unity scene/prefab and package manifest were not included in the source archive, so this code still requires Unity compilation and confirmation that the named ArticulationBody anchors are indeed the intended anatomical pivots.


# Research-evaluation update (metadata schema 2.1)

This section supersedes earlier notes where they describe legacy reach/hold success, onset-cropped smoothness profiles, or swivel-angle continuity across invalid samples.

## Success definition

The independent stable-hold success measure now requires all of the following at each of **N consecutive Unity physics samples (`FixedUpdate`)**:

1. End-effector-to-target distance is at or below `Evaluation Position Tolerance` (metres / Unity world units).
2. Relative end-effector/target speed is at or below `Evaluation Velocity Tolerance` when `Require Velocity Condition` is enabled.
3. Relative end-effector/target acceleration magnitude is at or below `Evaluation Acceleration Tolerance` when `Require Acceleration Condition` is enabled.

`Evaluation Hold Steps` is N physics samples, not Agent decisions. The two toggles independently disable the velocity and acceleration predicates while the measurements remain active where valid. The position predicate is always required. The position threshold is a separate Inspector setting from `Reach Distance`: first reach controls the reaching/post-reach phase transition; stable-hold success has its own N-sample threshold. Do not treat first reach, endpoint proximity, and N-sample stable hold as the same outcome.

Relative velocity is taken from the closest parent `ArticulationBody`/`Rigidbody` point velocity where available; otherwise it is estimated from successive synchronized relative positions. Relative acceleration is a finite difference of relative velocity over elapsed Unity fixed time. The successful-sequence maxima report a value only when that quantity was valid for every sample in the successful N-sample sequence. Distance standard deviation is calculated over that same successful sequence only.

The per-episode CSV now distinguishes `ReachedReachDistance`, `TerminalProximityAtEpisodeEnd`, and `StableHoldSuccess`. It also records `StableHoldCompletionPhysicsStep`, the N-sample requirement, thresholds, enabled toggles, successful-sequence maximum speed/acceleration, the final measured speed/acceleration validity/value, and the trailing consecutive-condition count at the actual episode end. Success remains latched once its first qualifying window occurs; the trailing episode-end count can subsequently grow or reset independently.

## Reset synchronization and episode isolation

At each `OnEpisodeBegin`, the decision requester is temporarily paused. The articulation joints and target are reset, target rigidbody velocity is cleared when present, and physics transforms are synchronized. A coroutine waits across a complete fixed-step/physics cycle and one subsequent frame before it seeds the new episode's metric histories and re-enables the requester. Actions received before this barrier are ignored. The baseline distance, smoothness trajectory, stable-hold finite-difference state, joint movement state, swivel samples, joint-command profile, physical-joint movement accumulators, and physics/decision timing counters are reset per episode.

This is intended to keep the previous episode's final phase and reset teleport out of the next episode's reward baselines and evaluation histories. Unity execution order and articulation synchronization still need to be verified in the target scene.

## Physics/decision timing

`JointController` counts physics samples between Agent decisions. The episode CSV records average, minimum, and maximum samples per Agent decision; the Python comparison tool validates the within-run values and requires aligned timing values to match before it generates paired per-target deltas. `FixedDeltaTime` and `TimeScale` are also recorded per episode; additional physics solver/time settings are stored in the metadata sidecar.

## Swivel-angle singularity gaps

The SEW evaluator unwraps angular travel only between immediately adjacent valid physics samples. An invalid sample starts a new continuity segment; no inferred angle difference is added across that gap. Range is the maximum range within any one contiguous valid segment. `SwivelRangeComplete` and `SwivelTravelComplete` distinguish fully observed traces from partial measurements. The swivel profile CSV includes `ContinuitySegmentId`, and Python resamples each segment independently without bridging singularity gaps. The summary separates complete-trace values from partial observed segments/pairs.

## Start-to-first-reach trajectory metrics

Reaching smoothness sampling begins at the first physics-synchronized post-reset posture, which is the exported phase 0. It is not delayed until a movement-onset threshold or a settling interval. Jerk, path, peak-to-mean speed, SPARC, minimum-jerk speed-profile comparison, and Gaussian speed-profile similarity use the full episode-start-to-first-`Reach Distance` crossing segment; post-reach stabilization samples are not included.

The normalized minimum-jerk speed reference is the normalized derivative of the quintic rest-to-rest minimum-jerk position trajectory:

`v_ref(u) = 16 u^2 (1-u)^2`, for `u` in `[0,1]`.

The initial observed speed-profile sample is set to zero because joint reset explicitly clears articulation velocities. The final observed speed at first reach is retained; first entering a distance threshold does not imply the robot has stopped. Consequently, the rest-to-rest minimum-jerk curve is a reference for comparison, not a claim that the observed reach endpoint is stationary.

## Gaussian bell-curve similarity

`GaussianSpeedProfileSimilarity01` is a bounded shape-fit score. The observed 101-point speed profile is normalized to its peak. A unit-peak Gaussian `g(u; mu, sigma) = exp(-0.5*((u-mu)/sigma)^2)` is fit by grid search over centre `mu` in `[0.25,0.75]` and `sigma` in `[0.06,0.35]`, both at 0.01 increments. The reported score is `clamp(1 - RMSE(observed, bestFit), 0, 1)`. A score of 1 is an exact match to the best-fitting sampled Gaussian; a larger value indicates closer normalized curve shape. The fitting bounds are deliberately finite so a near-flat, very broad Gaussian cannot trivially fit a nearly constant speed profile.

This is a custom descriptive similarity score, **not** a probability, confidence, or established universal human-movement index. The fitting bounds/grid and the interpretation of the score should be justified/calibrated in the research methods before publication. The CSV and TensorBoard also record fit centre, sigma, and RMSE.

## Fail-closed evaluation and output integrity

Fixed evaluation rejects an action-vector length mismatch before applying any action. It also requires an assigned model, `InferenceOnly` behavior, and a verifiable deterministic-inference setting when deterministic mode is required. Fixed evaluation always creates episode/profile/summary CSVs and a JSON metadata sidecar even when the legacy `Write Fixed Evaluation CSV` Inspector toggle is false; that toggle is retained for serialized-scene compatibility but ignored with a warning.

Any required CSV, profile, metadata, or summary write failure marks the run invalid, writes a `NicoEvalFailure_*.txt` marker where possible, logs an error, and disables the Agent/DecisionRequester. The analysis tool requires complete ordered episode IDs and finite target coordinates for target-set validation. Paired per-target deltas are produced only when the ordered target set, metadata schema 2.1 comparison configuration, and measured physics/decision timing all match. Descriptive summaries/plots can still be produced when pairing checks fail, but they must not be interpreted as a controlled paired checkpoint comparison.

The metadata records Unity version, active scene/name/path, runtime platform, Agent/effector/target hierarchy paths, spawn-volume transform/box, target scale/box geometry and rigidbody configuration, initial-pose enable/path, joint settings/transforms/drive values, continuation-chain ratios, success/reach/reward/controller settings, decision requester settings, expected observation/action counts, and physics time/solver settings. The model identifier is its asset name/type, not a cryptographic file hash; Unity package versions, trainer YAML, exact ONNX hash, build revision, complete mesh/collider geometry and all external scene dependencies are not captured by this source-only metadata.

## Validation still required

The source archive does not include the Unity project, scene, prefabs, ML-Agents package manifest, trainer configuration, or ONNX model. This update has only been statically inspected and its Python analysis source can be syntax-checked/tested with synthetic files. It has **not** been compiled in Unity or run in a simulation. Verify the installed ML-Agents API exposes the reflected deterministic-inference properties, verify action dimensions/observation size, inspect the robot's actual articulation topology and SEW landmarks, confirm target reachability/collision clearance, and validate velocity/acceleration thresholds against recorded physical traces before starting large-scale experiments.
