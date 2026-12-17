using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using UnityEngine;

/// <summary>
/// Discovers and configures the NICO right-hand articulation joints, manages
/// fixed/NN-controlled joint partitions, and applies/reset articulation targets.
/// This is an ordinary C# helper class, not a MonoBehaviour.
/// </summary>
public sealed class JointController
{
    private readonly List<ArticulationBody> rightHandJoints = new List<ArticulationBody>();
    private readonly List<ArticulationBody> nnControlledJoints = new List<ArticulationBody>();

    private readonly Dictionary<ArticulationBody, float> defaultJointTargets =
        new Dictionary<ArticulationBody, float>();
    private readonly Dictionary<ArticulationBody, float> fixedJointTargets =
        new Dictionary<ArticulationBody, float>();
    // Explicit continuation-joint values loaded from the optional JSON pose file.
    // Unspecified continuation joints continue to inherit their primary-joint ratio.
    private readonly Dictionary<ArticulationBody, float> explicitContinuationPoseOverrides =
        new Dictionary<ArticulationBody, float>();
    private readonly Dictionary<ArticulationBody, float> currentJointChanges =
        new Dictionary<ArticulationBody, float>();
    private readonly Dictionary<ArticulationBody, ArticulationBody[]> continuationChains =
        new Dictionary<ArticulationBody, ArticulationBody[]>();
    private readonly List<ArticulationBody> allTrackedJoints = new List<ArticulationBody>();
    private readonly List<ArticulationBody> nnAffectedJoints = new List<ArticulationBody>();
    private readonly Dictionary<ArticulationBody, float> previousPhysicsJointCoordinates =
        new Dictionary<ArticulationBody, float>();
    private readonly Dictionary<ArticulationBody, float> accumulatedNormalizedMovementByJoint =
        new Dictionary<ArticulationBody, float>();
    private int physicsSamplesSinceLastDecision;

    public List<ArticulationBody> RightHandJoints => rightHandJoints;
    public List<ArticulationBody> NNControlledJoints => nnControlledJoints;
    public List<ArticulationBody> AllTrackedJoints => allTrackedJoints;
    public Dictionary<ArticulationBody, float> CurrentJointChanges => currentJointChanges;
    public int FixedJointCount => fixedJointTargets.Count;

    public bool Initialize(
        Transform agentRoot,
        bool autoDetectRightHandJoints,
        List<ArticulationBody> inspectorJointList,
        List<NicoAgentReach2.JointControlSetting> jointControlSettings,
        out string errorMessage)
    {
        errorMessage = null;

        PrepareRightHandJointList(agentRoot, autoDetectRightHandJoints, inspectorJointList);
        CacheContinuationChains(agentRoot);

        if (!PrepareFixedAndNNJointLists(jointControlSettings, out errorMessage))
            return false;

        BuildNNAffectedJointList();

        if (rightHandJoints.Count == 0)
            return true; // The Agent provides the user-facing no-joints error.

        if (nnControlledJoints.Count == 0)
            return true; // The Agent provides the user-facing all-fixed error.

        foreach (ArticulationBody joint in nnControlledJoints)
        {
            defaultJointTargets[joint] = joint.xDrive.target;
            currentJointChanges[joint] = 0f;
        }

        return true;
    }

    private void PrepareRightHandJointList(
        Transform agentRoot,
        bool autoDetect,
        List<ArticulationBody> inspectorJointList)
    {
        rightHandJoints.Clear();

        if (autoDetect)
        {
            ArticulationBody[] allBodies = agentRoot.GetComponentsInChildren<ArticulationBody>(true);
            foreach (ArticulationBody body in allBodies)
            {
                if (body == null)
                    continue;

                string jointName = body.name.ToLowerInvariant();
                string jointTag = body.tag.ToLowerInvariant();
                if (jointName.StartsWith("r_") && !jointTag.Contains("continuation"))
                    rightHandJoints.Add(body);
            }
        }
        else if (inspectorJointList != null)
        {
            rightHandJoints.AddRange(
                inspectorJointList.Where(joint => joint != null).Distinct());
        }
    }

    private void CacheContinuationChains(Transform agentRoot)
    {
        continuationChains.Clear();
        HashSet<ArticulationBody> primaryJoints = new HashSet<ArticulationBody>(rightHandJoints);

        foreach (ArticulationBody body in agentRoot.GetComponentsInChildren<ArticulationBody>(true))
        {
            if (body == null || !body.tag.ToLowerInvariant().Contains("base"))
                continue;

            ArticulationBody[] descendants = body.GetComponentsInChildren<ArticulationBody>(true)
                .Where(child => child != body &&
                                child.tag.ToLowerInvariant().Contains("continuation") &&
                                !primaryJoints.Contains(child))
                .ToArray();

            if (descendants.Length > 0)
                continuationChains[body] = descendants;
        }

        // The evaluation set includes primary right-hand joints and their
        // continuation joints, so physical movement caused by coupled drives is
        // visible in the per-joint evaluation log as well.
        allTrackedJoints.Clear();
        HashSet<ArticulationBody> tracked = new HashSet<ArticulationBody>();
        foreach (ArticulationBody joint in rightHandJoints)
        {
            if (joint != null && tracked.Add(joint))
                allTrackedJoints.Add(joint);
        }
        foreach (KeyValuePair<ArticulationBody, ArticulationBody[]> chain in continuationChains)
        {
            // Only include continuation chains whose primary body belongs to this
            // Agent's configured right-hand joint set.
            if (!primaryJoints.Contains(chain.Key))
                continue;

            foreach (ArticulationBody continuation in chain.Value)
            {
                if (continuation != null && tracked.Add(continuation))
                    allTrackedJoints.Add(continuation);
            }
        }
    }

    private void BuildNNAffectedJointList()
    {
        nnAffectedJoints.Clear();
        HashSet<ArticulationBody> seen = new HashSet<ArticulationBody>();

        foreach (ArticulationBody joint in nnControlledJoints)
        {
            if (joint == null)
                continue;

            if (seen.Add(joint))
                nnAffectedJoints.Add(joint);

            if (!continuationChains.TryGetValue(joint, out ArticulationBody[] chain))
                continue;

            foreach (ArticulationBody continuation in chain)
            {
                if (continuation != null && seen.Add(continuation))
                    nnAffectedJoints.Add(continuation);
            }
        }
    }

    private bool PrepareFixedAndNNJointLists(
        List<NicoAgentReach2.JointControlSetting> jointControlSettings,
        out string errorMessage)
    {
        errorMessage = null;
        fixedJointTargets.Clear();
        nnControlledJoints.Clear();

        HashSet<ArticulationBody> rightHandSet = new HashSet<ArticulationBody>(rightHandJoints);

        if (jointControlSettings != null)
        {
            foreach (NicoAgentReach2.JointControlSetting setting in jointControlSettings)
            {
                if (setting == null || !setting.isFixed)
                    continue;

                if (setting.joint == null)
                {
                    errorMessage = "NicoAgentReach: a joint-control entry is marked Is Fixed but has no ArticulationBody assigned.";
                    return false;
                }

                if (!rightHandSet.Contains(setting.joint))
                {
                    errorMessage =
                        $"NicoAgentReach: fixed joint '{setting.joint.name}' is not in the Right Hand Joints list. " +
                        "Add it to that list or check auto-detection (name must start with 'r_' and its tag must not contain 'continuation').";
                    return false;
                }

                if (fixedJointTargets.ContainsKey(setting.joint))
                {
                    Debug.LogWarning(
                        $"NicoAgentReach: duplicate fixed-joint setting for '{setting.joint.name}'. The first value is kept.");
                    continue;
                }

                ArticulationDrive drive = setting.joint.xDrive;
                float clampedTarget = Mathf.Clamp(
                    setting.fixedTargetAngle,
                    drive.lowerLimit,
                    drive.upperLimit);

                if (!Mathf.Approximately(clampedTarget, setting.fixedTargetAngle))
                {
                    Debug.LogWarning(
                        $"NicoAgentReach: fixed target for '{setting.joint.name}' was clamped from " +
                        $"{setting.fixedTargetAngle} to {clampedTarget} because of its drive limits.");
                }

                fixedJointTargets.Add(setting.joint, clampedTarget);
            }
        }

        foreach (ArticulationBody joint in rightHandJoints)
        {
            if (joint != null && !fixedJointTargets.ContainsKey(joint))
                nnControlledJoints.Add(joint);
        }

        return true;
    }

    public bool TryGetFixedTarget(ArticulationBody joint, out float target)
    {
        return fixedJointTargets.TryGetValue(joint, out target);
    }

    /// <summary>
    /// Apply file-provided initial drive targets by exact ArticulationBody GameObject name.
    /// Primary NN/fixed joints override their corresponding defaults; explicitly listed
    /// continuation joints override the usual inherited continuation ratio on reset.
    /// Missing entries retain their Inspector/scene defaults.
    /// </summary>
    public bool ApplyInitialJointPoseOverrides(
        IList<InitialJointPoseEntry> entries,
        out int appliedCount,
        out string report)
    {
        appliedCount = 0;
        report = string.Empty;
        explicitContinuationPoseOverrides.Clear();

        if (entries == null || entries.Count == 0)
        {
            report = "Pose file contains no joint entries; existing Inspector/scene defaults are retained.";
            return true;
        }

        Dictionary<string, List<ArticulationBody>> jointsByName =
            new Dictionary<string, List<ArticulationBody>>(StringComparer.OrdinalIgnoreCase);
        foreach (ArticulationBody joint in allTrackedJoints)
        {
            if (joint == null)
                continue;

            if (!jointsByName.TryGetValue(joint.name, out List<ArticulationBody> matches))
            {
                matches = new List<ArticulationBody>();
                jointsByName.Add(joint.name, matches);
            }
            matches.Add(joint);
        }

        HashSet<string> processedNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        List<string> warnings = new List<string>();

        foreach (InitialJointPoseEntry entry in entries)
        {
            if (entry == null || string.IsNullOrWhiteSpace(entry.jointName))
            {
                warnings.Add("Skipped an entry with an empty jointName.");
                continue;
            }

            string requestedName = entry.jointName.Trim();
            if (!processedNames.Add(requestedName))
            {
                warnings.Add($"Skipped duplicate pose entry for '{requestedName}'.");
                continue;
            }

            if (float.IsNaN(entry.targetValue) || float.IsInfinity(entry.targetValue))
            {
                warnings.Add($"Skipped '{requestedName}' because targetValue is not finite.");
                continue;
            }

            if (!jointsByName.TryGetValue(requestedName, out List<ArticulationBody> matches) || matches.Count == 0)
            {
                warnings.Add($"No tracked right-hand joint named '{requestedName}' was found; entry ignored.");
                continue;
            }

            if (matches.Count > 1)
            {
                warnings.Add($"Joint name '{requestedName}' is ambiguous ({matches.Count} matches); use unique GameObject names.");
                continue;
            }

            ArticulationBody joint = matches[0];
            string expectedUnit = joint.jointType == ArticulationJointType.PrismaticJoint ? "m" : "deg";
            if (!string.IsNullOrWhiteSpace(entry.unit) &&
                !string.Equals(entry.unit.Trim(), expectedUnit, StringComparison.OrdinalIgnoreCase))
            {
                warnings.Add(
                    $"Skipped '{requestedName}': file unit '{entry.unit}' does not match expected '{expectedUnit}'.");
                continue;
            }

            ArticulationDrive drive = joint.xDrive;
            float clampedTarget = Mathf.Clamp(entry.targetValue, drive.lowerLimit, drive.upperLimit);
            if (!Mathf.Approximately(clampedTarget, entry.targetValue))
            {
                warnings.Add(
                    $"Clamped '{requestedName}' from {entry.targetValue:G6} to {clampedTarget:G6} " +
                    $"within drive limits [{drive.lowerLimit:G6}, {drive.upperLimit:G6}].");
            }

            if (fixedJointTargets.ContainsKey(joint))
            {
                fixedJointTargets[joint] = clampedTarget;
            }
            else if (defaultJointTargets.ContainsKey(joint))
            {
                defaultJointTargets[joint] = clampedTarget;
            }
            else
            {
                explicitContinuationPoseOverrides[joint] = clampedTarget;
            }

            appliedCount++;
        }

        report = appliedCount + " initial joint pose value(s) applied.";
        if (warnings.Count > 0)
            report += " Warnings: " + string.Join(" | ", warnings);
        return true;
    }


    /// <summary>
    /// Describes every configured primary-to-continuation relationship and the
    /// coupling multiplier used by control/reset. Returned strings are intended
    /// for run metadata, not for control logic.
    /// </summary>
    public List<string> GetContinuationConfigurationDescriptions()
    {
        List<string> descriptions = new List<string>();
        foreach (KeyValuePair<ArticulationBody, ArticulationBody[]> chain in continuationChains)
        {
            if (chain.Key == null || chain.Value == null)
                continue;

            foreach (ArticulationBody continuation in chain.Value)
            {
                if (continuation == null)
                    continue;

                float ratio = GetContinuationRatio(continuation);
                descriptions.Add(
                    chain.Key.name + "->" + continuation.name +
                    "|ratio=" + ratio.ToString("R", CultureInfo.InvariantCulture) +
                    "|path=" + GetTransformPath(continuation.transform));
            }
        }
        descriptions.Sort(StringComparer.Ordinal);
        return descriptions;
    }

    private static string GetTransformPath(Transform value)
    {
        if (value == null)
            return string.Empty;
        string path = value.name;
        while (value.parent != null)
        {
            value = value.parent;
            path = value.name + "/" + path;
        }
        return path;
    }

    /// <summary>
    /// Return the accumulated target-step command represented by a tracked joint.
    /// Primary NN-controlled joints return their internal accumulator; continuation
    /// joints return the primary accumulator multiplied by their coupling ratio;
    /// fixed joints return zero.
    /// </summary>
    public float GetAccumulatedCommandForJoint(ArticulationBody joint)
    {
        if (joint == null)
            return 0f;

        if (currentJointChanges.TryGetValue(joint, out float directCommand))
            return directCommand;

        foreach (KeyValuePair<ArticulationBody, ArticulationBody[]> chain in continuationChains)
        {
            if (chain.Value == null || !chain.Value.Contains(joint))
                continue;

            if (currentJointChanges.TryGetValue(chain.Key, out float primaryCommand))
                return primaryCommand * GetContinuationRatio(joint);
        }

        return 0f;
    }

    /// <summary>
    /// Clear the physical-motion reward baseline and pending movement at an
    /// episode boundary. The first subsequent physics sample establishes a
    /// baseline and is not penalized.
    /// </summary>
    public void ResetPhysicalMovementPenaltyBaseline()
    {
        previousPhysicsJointCoordinates.Clear();
        accumulatedNormalizedMovementByJoint.Clear();
        physicsSamplesSinceLastDecision = 0;
    }

    /// <summary>
    /// Sample actual articulation coordinates at physics frequency. Accumulating
    /// absolute per-physics-step changes catches small oscillations that would be
    /// hidden by comparing only the start/end positions at Agent decision time.
    /// </summary>
    public void SamplePhysicalJointMotionForReward()
    {
        physicsSamplesSinceLastDecision++;
        foreach (ArticulationBody joint in nnAffectedJoints)
        {
            if (joint == null || joint.dofCount <= 0)
                continue;

            float currentCoordinate = GetCurrentJointCoordinate(joint);
            if (float.IsNaN(currentCoordinate) || float.IsInfinity(currentCoordinate))
                continue;

            if (!previousPhysicsJointCoordinates.TryGetValue(joint, out float previousCoordinate))
            {
                previousPhysicsJointCoordinates[joint] = currentCoordinate;
                accumulatedNormalizedMovementByJoint[joint] = 0f;
                continue;
            }

            ArticulationDrive drive = joint.xDrive;
            float fullRange = Mathf.Abs(drive.upperLimit - drive.lowerLimit);
            if (fullRange > 0.000001f)
            {
                float normalizedDelta = Mathf.Abs(currentCoordinate - previousCoordinate) / fullRange;
                accumulatedNormalizedMovementByJoint.TryGetValue(joint, out float accumulated);
                accumulatedNormalizedMovementByJoint[joint] = accumulated + normalizedDelta;
            }

            previousPhysicsJointCoordinates[joint] = currentCoordinate;
        }
    }

    /// <summary>
    /// Consume mean absolute physical movement accumulated since the previous
    /// Agent decision, normalized by each joint's complete drive range.
    /// </summary>
    public float ConsumeNormalizedPhysicalMovementSinceLastDecision(out int physicsSampleCount)
    {
        physicsSampleCount = physicsSamplesSinceLastDecision;
        physicsSamplesSinceLastDecision = 0;
        float normalizedMovementSum = 0f;
        int measuredJointCount = 0;

        foreach (ArticulationBody joint in nnAffectedJoints)
        {
            if (joint == null || joint.dofCount <= 0)
                continue;

            ArticulationDrive drive = joint.xDrive;
            float fullRange = Mathf.Abs(drive.upperLimit - drive.lowerLimit);
            if (fullRange <= 0.000001f)
                continue;

            accumulatedNormalizedMovementByJoint.TryGetValue(joint, out float accumulated);
            normalizedMovementSum += accumulated;
            measuredJointCount++;
            accumulatedNormalizedMovementByJoint[joint] = 0f;
        }

        return measuredJointCount > 0
            ? normalizedMovementSum / measuredJointCount
            : 0f;
    }

    public void ResetEpisodeJoints()
    {
        // Fixed joints are reset first, followed by NN-controlled joints, as before.
        foreach (KeyValuePair<ArticulationBody, float> fixedJoint in fixedJointTargets)
            ResetJointState(fixedJoint.Key, fixedJoint.Value);

        foreach (ArticulationBody joint in nnControlledJoints)
        {
            ResetJointState(joint, defaultJointTargets[joint]);
            currentJointChanges[joint] = 0f;
        }

        // Explicit continuation entries are applied last so a JSON pose can
        // override the default ratio inherited from its primary joint.
        foreach (KeyValuePair<ArticulationBody, float> continuationOverride in explicitContinuationPoseOverrides)
            ResetOneJointState(continuationOverride.Key, continuationOverride.Value);
    }

    public void SetJointTarget(ArticulationBody joint, float targetValue)
    {
        SetDriveTarget(joint, targetValue);

        if (continuationChains.TryGetValue(joint, out ArticulationBody[] chain))
        {
            foreach (ArticulationBody continuation in chain)
            {
                SetDriveTarget(continuation, targetValue * GetContinuationRatio(continuation));
            }
        }
    }

    private void ResetJointState(ArticulationBody joint, float targetValue)
    {
        if (joint == null)
            return;

        ResetOneJointState(joint, targetValue);

        if (continuationChains.TryGetValue(joint, out ArticulationBody[] chain))
        {
            foreach (ArticulationBody continuation in chain)
            {
                ResetOneJointState(continuation, targetValue * GetContinuationRatio(continuation));
            }
        }
    }

    private static float GetContinuationRatio(ArticulationBody continuation)
    {
        return continuation != null && continuation.tag.ToLowerInvariant().Contains("thumb")
            ? 0.25f
            : 1f;
    }

    private static void SetDriveTarget(ArticulationBody joint, float targetValue)
    {
        if (joint == null)
            return;

        ArticulationDrive drive = joint.xDrive;
        drive.target = Mathf.Clamp(targetValue, drive.lowerLimit, drive.upperLimit);
        joint.xDrive = drive;
    }

    private static void ResetOneJointState(ArticulationBody joint, float targetValue)
    {
        if (joint == null)
            return;

        SetDriveTarget(joint, targetValue);

        if (joint.dofCount > 0)
        {
            // ArticulationDrive.target uses degrees for revolute joints,
            // while ArticulationBody.jointPosition uses radians.
            float reducedCoordinate = joint.jointType == ArticulationJointType.PrismaticJoint
                ? targetValue
                : targetValue * Mathf.Deg2Rad;

            joint.jointPosition = new ArticulationReducedSpace(reducedCoordinate);
        }

        joint.jointVelocity = new ArticulationReducedSpace(0f);
        joint.linearVelocity = Vector3.zero;
        joint.angularVelocity = Vector3.zero;
    }

    public float NormalizeJointCoordinate(ArticulationBody joint)
    {
        ArticulationDrive drive = joint.xDrive;
        float range = drive.upperLimit - drive.lowerLimit;
        if (Mathf.Abs(range) < 0.0001f)
            return 0f;

        float coordinate = GetCurrentJointCoordinate(joint);
        return Mathf.Clamp01((coordinate - drive.lowerLimit) / range);
    }

    public static float GetCurrentJointCoordinate(ArticulationBody joint)
    {
        if (joint == null || joint.dofCount == 0)
            return 0f;

        float coordinate = joint.jointPosition[0];
        if (joint.jointType == ArticulationJointType.RevoluteJoint)
            coordinate *= Mathf.Rad2Deg;

        return coordinate;
    }
}
