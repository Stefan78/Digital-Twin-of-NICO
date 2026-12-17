# SEW swivel metric — implementation and interpretation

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

The evaluator samples in `FixedUpdate`. The first physics-synchronized sample is phase 0. The first Agent decision satisfying the existing `distance <= reachDistance` condition marks phase 1. Sampling continues through post-reach continuation; the final physics sample maps to phase 2. Episodes that do not reach the target retain raw samples and episode-level start/end values where available, but are excluded from the reach-aligned mean profile.

Start and end angles are valid only when the first and final physics samples themselves are geometrically valid; the reach angle is valid only when the first-reach sample is valid. Invalid endpoint fields remain blank rather than silently substituting a nearby sample. Invalid samples divide the trace into independent continuity segments. The per-episode CSV adds:

- `SwivelConfigurationValid`
- `SwivelStartAngleDeg`, `SwivelAngleAtReachDeg`, `SwivelEndAngleDeg`
- `SwivelMaxContiguousRangeDeg`: maximum minus minimum unwrapped angle within any single contiguous valid segment; ranges are not combined across a singularity gap
- `SwivelObservedAngularTravelDeg`: sum of absolute angular changes between immediately adjacent valid physics samples; no angular travel is inferred across invalid intervals
- `SwivelRangeComplete` / `SwivelTravelComplete`: true only when at least one adjacent valid pair exists and no invalid samples occurred in the trace; otherwise the reported observed values are partial
- valid/invalid sample counts and valid-sample fraction

The additional raw time-series file is `NicoEvalSwivelProfiles_<run>_seed<seed>_<timestamp>.csv`. It contains timestamps, normalized phase, validity and invalid reason, raw and unwrapped angle, shoulder-wrist distance, elbow projection magnitude, and reference projection magnitude.

Run the Python analysis as usual. It creates:

- `swivel_angle_profiles_<run>.png`: per-run mean ± one sample SD and individual episode curves on phase [0,2]
- `swivel_angle_profile_mean_std.csv`: phase-wise mean, sample SD and episode count
- `swivel_angle_range_boxplot.png` (maximum contiguous-segment range)
- `swivel_total_angular_travel_boxplot.png` (observed travel between adjacent valid samples)
- `swivel_angle_at_reach_boxplot.png`
- `swivel_angle_metrics_summary.csv`
- `swivel_invalid_sample_reasons.csv`: counts of samples rejected for each geometric singularity reason
- `swivel_angle_mean_checkpoint_comparison.png` when one or more run profiles are available

The raw swivel profile now includes `ContinuitySegmentId`. The Python plot aligns unwrapped-angle branches across episodes using the circular mean of their initial directions and resamples each continuity segment independently. It never bridges invalid singularity gaps; it also avoids interpolation across unusually large gaps inside a valid segment. Only episodes that reached the target and have valid phase timing contribute to the mean profile.

## Interpretation

A nearly flat profile indicates a relatively constant elbow swivel posture. A gradual change during phase 0..1 indicates that the arm changes its redundant elbow configuration while reaching. A stable plateau during phase 1..2 indicates that the arm maintains its swivel posture during post-reach stabilization. The width of the mean ± SD band measures episode-to-episode variability at the same normalized phase; it is not sensor noise or within-episode oscillation. The per-episode maximum contiguous range and observed angular travel capture within-segment variation. They do not reconstruct motion hidden by singular intervals; inspect completeness and valid-sample coverage before comparing these values.

Neither a larger nor a smaller swivel angle is universally better. The angle is posture-dependent, and the most suitable range depends on NICO's kinematic limits, collision clearance, and task requirements. Compare checkpoints or target sets under the same geometry and reset pose. The valid-sample fraction should be inspected before interpreting profiles: a low value means the arm is often near a SEW singularity, so portions of the curve are not measurable.

The Unity scene/prefab and package manifest were not included in the source archive, so this code still requires Unity compilation and confirmation that the named ArticulationBody anchors are indeed the intended anatomical pivots.


## Update: singularity-gap handling

A singular/invalid sample terminates the current continuity segment. The next valid sample starts a new unwrapped-angle branch, and no shortest-path angular delta is inferred across the gap. Episode-level range is the maximum range within a single contiguous segment; angular travel is accumulated only between adjacent valid samples. The profile CSV contains `ContinuitySegmentId`. The episode CSV contains `SwivelRangeComplete`, `SwivelTravelComplete`, and the adjacent-valid-pair count. Summary output separates complete traces from partial observed segments/pairs; the Python plots resample segments independently.
