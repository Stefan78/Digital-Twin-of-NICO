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
- `SwivelRangeDeg`: maximum minus minimum unwrapped angle over valid samples
- `SwivelTotalAngularTravelDeg`: sum of absolute angular changes between adjacent valid physics samples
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

The Python plot aligns unwrapped-angle branches across episodes using the circular mean of their initial directions. It does not bridge invalid singularity gaps larger than 0.05 normalized phase units. Only episodes that reached the target and have valid phase timing contribute to the mean profile.

## Interpretation

A nearly flat profile indicates a relatively constant elbow swivel posture. A gradual change during phase 0..1 indicates that the arm changes its redundant elbow configuration while reaching. A stable plateau during phase 1..2 indicates that the arm maintains its swivel posture during post-reach stabilization. The width of the mean ± SD band measures episode-to-episode variability at the same normalized phase; it is not sensor noise or within-episode oscillation. The per-episode range and total angular travel capture within-episode variation.

Neither a larger nor a smaller swivel angle is universally better. The angle is posture-dependent, and the most suitable range depends on NICO's kinematic limits, collision clearance, and task requirements. Compare checkpoints or target sets under the same geometry and reset pose. The valid-sample fraction should be inspected before interpreting profiles: a low value means the arm is often near a SEW singularity, so portions of the curve are not measurable.

The Unity scene/prefab and package manifest were not included in the source archive, so this code still requires Unity compilation and confirmation that the named ArticulationBody anchors are indeed the intended anatomical pivots.
