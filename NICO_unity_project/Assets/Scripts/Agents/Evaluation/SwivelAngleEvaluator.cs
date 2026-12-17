using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Measures the signed shoulder-elbow-wrist (SEW) swivel angle of NICO's right arm.
/// The shoulder-to-wrist vector is the swivel axis. The projected +Y axis of the
/// NICO base is the zero-angle reference, and the projected elbow direction is
/// the measured direction. Angles are unwrapped across +/-180 degrees for travel
/// and profile statistics.
///
/// Landmark pivots use ArticulationBody.anchorPosition when available; otherwise
/// the landmark Transform.position is used. Samples are taken at physics frequency.
/// </summary>
public sealed class SwivelAngleEvaluator
{
    private const float DefaultMinimumAxisLengthMeters = 0.00001f;
    private const float DefaultMinimumElbowProjectionMeters = 0.001f;
    private const float DefaultMinimumReferenceProjection = 0.0001f;
    private const float SameTimestampEpsilon = 0.000001f;

    private sealed class PivotReference
    {
        public Transform Transform;
        public ArticulationBody ArticulationBody;
        public string Name;

        public Vector3 GetWorldPosition()
        {
            if (ArticulationBody != null)
            {
                // ArticulationBody.anchorPosition is expressed in the body's local space.
                // Transforming it gives the actual joint pivot, even when the body origin
                // and the articulation anchor are not coincident.
                return ArticulationBody.transform.TransformPoint(ArticulationBody.anchorPosition);
            }

            return Transform != null ? Transform.position : Vector3.zero;
        }
    }

    private readonly List<SwivelAngleSample> samples = new List<SwivelAngleSample>();
    private PivotReference shoulder;
    private PivotReference elbow;
    private PivotReference wrist;
    private Transform nicoBase;
    private bool configured;
    private bool isSampling;
    private bool hasReachedTarget;
    private bool hasStartTime;
    private bool hasReachTime;
    private bool hasEndTime;
    private float startTimeSeconds;
    private float reachTimeSeconds;
    private float endTimeSeconds;

    private bool hasPreviousValidAngle;
    private bool previousSampleWasValid;
    private float previousRawAngleDegrees;
    private float previousUnwrappedAngleDegrees;
    private float currentSegmentMinimumAngleDegrees;
    private float currentSegmentMaximumAngleDegrees;
    private float maximumContiguousSegmentRangeDegrees;
    private float totalAngularTravelDegrees;
    private int validSampleCount;
    private int invalidSampleCount;
    private int adjacentValidPairCount;
    private int continuitySegmentId;

    public bool IsConfigured => configured;

    public bool Initialize(Transform agentTransform, out string diagnostic)
    {
        configured = false;
        diagnostic = string.Empty;

        if (agentTransform == null)
        {
            diagnostic = "The Agent Transform is null; SEW swivel measurement is disabled.";
            return false;
        }

        nicoBase = FindNicoBase(agentTransform, out diagnostic);
        if (nicoBase == null)
            return false;

        if (!TryFindUniqueChild(nicoBase, "r_shoulder", out shoulder, out diagnostic) ||
            !TryFindUniqueChild(nicoBase, "r_lower_arm", out elbow, out diagnostic) ||
            !TryFindUniqueChild(nicoBase, "r_palm", out wrist, out diagnostic))
        {
            return false;
        }

        configured = true;
        diagnostic =
            "SEW swivel evaluator configured. " +
            "Shoulder='" + DescribePivot(shoulder) + "', " +
            "elbow='" + DescribePivot(elbow) + "', " +
            "wrist='" + DescribePivot(wrist) + "'. " +
            "Zero reference is the local +Y axis of '" + nicoBase.name + "'.";
        return true;
    }

    private static string DescribePivot(PivotReference pivot)
    {
        if (pivot == null)
            return "missing";
        return pivot.Name + (pivot.ArticulationBody != null ? " (ArticulationBody anchor)" : " (Transform.position fallback)");
    }

    private static Transform FindNicoBase(Transform agentTransform, out string diagnostic)
    {
        for (Transform current = agentTransform; current != null; current = current.parent)
        {
            if (string.Equals(current.name, "nico", StringComparison.OrdinalIgnoreCase))
            {
                diagnostic = string.Empty;
                return current;
            }
        }

        Transform sceneRoot = agentTransform.root;
        Transform match = null;
        int matchCount = 0;
        Transform[] descendants = sceneRoot.GetComponentsInChildren<Transform>(true);
        foreach (Transform candidate in descendants)
        {
            if (!string.Equals(candidate.name, "nico", StringComparison.OrdinalIgnoreCase))
                continue;

            match = candidate;
            matchCount++;
        }

        if (matchCount == 1)
        {
            diagnostic = string.Empty;
            return match;
        }

        diagnostic = matchCount == 0
            ? "Could not find a GameObject named 'nico' in the Agent hierarchy; SEW swivel measurement is disabled."
            : "Found multiple GameObjects named 'nico' below the Agent scene root. Place the Agent under the intended NICO root or rename duplicate roots; SEW swivel measurement is disabled.";
        return null;
    }

    private static bool TryFindUniqueChild(
        Transform root,
        string requestedName,
        out PivotReference pivot,
        out string diagnostic)
    {
        pivot = null;
        Transform[] descendants = root.GetComponentsInChildren<Transform>(true);
        Transform match = null;
        int matchCount = 0;

        foreach (Transform candidate in descendants)
        {
            if (!string.Equals(candidate.name, requestedName, StringComparison.OrdinalIgnoreCase))
                continue;

            match = candidate;
            matchCount++;
        }

        if (matchCount != 1)
        {
            diagnostic = matchCount == 0
                ? "Could not find landmark '" + requestedName + "' below '" + root.name + "'. SEW swivel measurement is disabled."
                : "Found " + matchCount + " objects named '" + requestedName + "' below '" + root.name + "'. Names must be unique for SEW swivel measurement.";
            return false;
        }

        pivot = new PivotReference
        {
            Transform = match,
            ArticulationBody = match.GetComponent<ArticulationBody>(),
            Name = match.name
        };

        diagnostic = string.Empty;
        return true;
    }

    /// <summary>Reset the sample history. The first FixedUpdate sample becomes phase zero.</summary>
    public void Begin(float synchronizedStartTimeSeconds)
    {
        samples.Clear();
        isSampling = configured;
        hasReachedTarget = false;
        hasStartTime = false;
        hasReachTime = false;
        hasEndTime = false;
        startTimeSeconds = 0f;
        reachTimeSeconds = 0f;
        endTimeSeconds = 0f;
        hasPreviousValidAngle = false;
        previousSampleWasValid = false;
        previousRawAngleDegrees = 0f;
        previousUnwrappedAngleDegrees = 0f;
        currentSegmentMinimumAngleDegrees = 0f;
        currentSegmentMaximumAngleDegrees = 0f;
        maximumContiguousSegmentRangeDegrees = 0f;
        totalAngularTravelDegrees = 0f;
        validSampleCount = 0;
        invalidSampleCount = 0;
        adjacentValidPairCount = 0;
        continuitySegmentId = 0;

        // Seed the trajectory with the first synchronized post-reset posture.
        if (isSampling)
            AppendSample(synchronizedStartTimeSeconds);
    }

    /// <summary>Call once from FixedUpdate while fixed evaluation is active.</summary>
    public void SamplePhysicsStep(float timeSeconds)
    {
        if (!isSampling)
            return;

        AppendSample(timeSeconds);
    }

    /// <summary>
    /// Capture the first-reach configuration and anchor phase coordinate 1 to this
    /// timestamp. If this timestamp was already sampled by FixedUpdate, the existing
    /// sample is used rather than duplicated.
    /// </summary>
    public void MarkReached(float timeSeconds)
    {
        if (!isSampling || hasReachedTarget)
            return;

        if (samples.Count == 0 || Mathf.Abs(samples[samples.Count - 1].TimeSeconds - timeSeconds) > SameTimestampEpsilon)
            AppendSample(timeSeconds);

        hasReachedTarget = true;
        hasReachTime = true;
        reachTimeSeconds = timeSeconds;
    }

    /// <summary>Capture the final physics pose and stop recording this episode.</summary>
    public void StopSampling(float timeSeconds)
    {
        if (!isSampling)
            return;

        if (samples.Count == 0 || Mathf.Abs(samples[samples.Count - 1].TimeSeconds - timeSeconds) > SameTimestampEpsilon)
            AppendSample(timeSeconds);

        endTimeSeconds = samples.Count > 0 ? samples[samples.Count - 1].TimeSeconds : timeSeconds;
        hasEndTime = true;
        isSampling = false;
    }

    private void AppendSample(float timeSeconds)
    {
        if (!hasStartTime)
        {
            hasStartTime = true;
            startTimeSeconds = timeSeconds;
        }

        bool valid = TryCalculateAngle(
            out float rawAngleDegrees,
            out float shoulderWristDistanceMeters,
            out float elbowProjectionMagnitudeMeters,
            out float referenceProjectionMagnitude,
            out string invalidReason);

        float unwrappedAngleDegrees = float.NaN;
        if (valid)
        {
            if (!hasPreviousValidAngle)
            {
                // A new continuity segment begins here. Its absolute angle is
                // valid, but no angular travel is inferred across a singular gap.
                unwrappedAngleDegrees = rawAngleDegrees;
                currentSegmentMinimumAngleDegrees = unwrappedAngleDegrees;
                currentSegmentMaximumAngleDegrees = unwrappedAngleDegrees;
                hasPreviousValidAngle = true;
            }
            else
            {
                float delta = Mathf.DeltaAngle(previousRawAngleDegrees, rawAngleDegrees);
                unwrappedAngleDegrees = previousUnwrappedAngleDegrees + delta;
                if (previousSampleWasValid)
                {
                    totalAngularTravelDegrees += Mathf.Abs(delta);
                    adjacentValidPairCount++;
                    currentSegmentMinimumAngleDegrees = Mathf.Min(currentSegmentMinimumAngleDegrees, unwrappedAngleDegrees);
                    currentSegmentMaximumAngleDegrees = Mathf.Max(currentSegmentMaximumAngleDegrees, unwrappedAngleDegrees);
                    maximumContiguousSegmentRangeDegrees = Mathf.Max(
                        maximumContiguousSegmentRangeDegrees,
                        currentSegmentMaximumAngleDegrees - currentSegmentMinimumAngleDegrees);
                }
                else
                {
                    // Defensive path: start a new segment instead of carrying the
                    // previous unwrapped branch across a singularity.
                    unwrappedAngleDegrees = rawAngleDegrees;
                    currentSegmentMinimumAngleDegrees = unwrappedAngleDegrees;
                    currentSegmentMaximumAngleDegrees = unwrappedAngleDegrees;
                    continuitySegmentId++;
                }
            }

            previousRawAngleDegrees = rawAngleDegrees;
            previousUnwrappedAngleDegrees = unwrappedAngleDegrees;
            previousSampleWasValid = true;
            validSampleCount++;
        }
        else
        {
            previousSampleWasValid = false;
            hasPreviousValidAngle = false;
            continuitySegmentId++;
            invalidSampleCount++;
        }

        samples.Add(new SwivelAngleSample(
            timeSeconds,
            valid,
            valid ? rawAngleDegrees : float.NaN,
            valid ? unwrappedAngleDegrees : float.NaN,
            shoulderWristDistanceMeters,
            elbowProjectionMagnitudeMeters,
            referenceProjectionMagnitude,
            valid ? string.Empty : invalidReason,
            continuitySegmentId));
    }

    private bool TryCalculateAngle(
        out float angleDegrees,
        out float shoulderWristDistanceMeters,
        out float elbowProjectionMagnitudeMeters,
        out float referenceProjectionMagnitude,
        out string invalidReason)
    {
        angleDegrees = float.NaN;
        shoulderWristDistanceMeters = 0f;
        elbowProjectionMagnitudeMeters = 0f;
        referenceProjectionMagnitude = 0f;
        invalidReason = "LandmarksNotConfigured";

        if (!configured || shoulder == null || elbow == null || wrist == null || nicoBase == null)
            return false;

        Vector3 shoulderPosition = shoulder.GetWorldPosition();
        Vector3 elbowPosition = elbow.GetWorldPosition();
        Vector3 wristPosition = wrist.GetWorldPosition();

        Vector3 shoulderToWrist = wristPosition - shoulderPosition;
        float axisLength = shoulderToWrist.magnitude;
        shoulderWristDistanceMeters = axisLength;
        if (!IsFinite(axisLength) || axisLength <= DefaultMinimumAxisLengthMeters)
        {
            invalidReason = "ShoulderWristAxisTooShort";
            return false;
        }

        Vector3 axis = shoulderToWrist / axisLength;
        Vector3 shoulderToElbow = elbowPosition - shoulderPosition;

        Vector3 elbowProjection = shoulderToElbow - Vector3.Dot(shoulderToElbow, axis) * axis;
        elbowProjectionMagnitudeMeters = elbowProjection.magnitude;
        if (!IsFinite(elbowProjectionMagnitudeMeters) ||
            elbowProjectionMagnitudeMeters <= DefaultMinimumElbowProjectionMeters)
        {
            invalidReason = "ElbowNearShoulderWristAxis";
            return false;
        }

        // The zero-swivel reference is the NICO base's local +Y axis projected
        // into the plane perpendicular to the shoulder-to-wrist axis.
        Vector3 baseUp = nicoBase.up.normalized;
        Vector3 referenceProjection = baseUp - Vector3.Dot(baseUp, axis) * axis;
        referenceProjectionMagnitude = referenceProjection.magnitude;
        if (!IsFinite(referenceProjectionMagnitude) ||
            referenceProjectionMagnitude <= DefaultMinimumReferenceProjection)
        {
            invalidReason = "BaseUpNearShoulderWristAxis";
            return false;
        }

        Vector3 referenceDirection = referenceProjection / referenceProjectionMagnitude;
        Vector3 elbowDirection = elbowProjection / elbowProjectionMagnitudeMeters;

        float sine = Vector3.Dot(axis, Vector3.Cross(referenceDirection, elbowDirection));
        float cosine = Mathf.Clamp(Vector3.Dot(referenceDirection, elbowDirection), -1f, 1f);
        angleDegrees = Mathf.Atan2(sine, cosine) * Mathf.Rad2Deg;
        if (!IsFinite(angleDegrees))
        {
            invalidReason = "NonFiniteAngle";
            return false;
        }

        invalidReason = string.Empty;
        return true;
    }

    public SwivelAngleMetrics GetMetrics()
    {
        SwivelAngleSample firstSample = samples.Count > 0 ? samples[0] : null;
        SwivelAngleSample finalSample = samples.Count > 0 ? samples[samples.Count - 1] : null;
        SwivelAngleSample reachSample = null;

        for (int i = 0; i < samples.Count; i++)
        {
            SwivelAngleSample sample = samples[i];
            if (hasReachTime && Mathf.Abs(sample.TimeSeconds - reachTimeSeconds) <= SameTimestampEpsilon)
            {
                reachSample = sample;
                break;
            }
        }

        bool startValid = firstSample != null && firstSample.Valid;
        bool endValid = finalSample != null && finalSample.Valid;
        bool reachValid = reachSample != null && reachSample.Valid;
        bool rangeValid = adjacentValidPairCount > 0;
        bool rangeComplete = rangeValid && invalidSampleCount == 0;
        bool travelComplete = rangeComplete;
        return new SwivelAngleMetrics(
            configured,
            hasReachedTarget,
            startValid,
            reachValid,
            endValid,
            validSampleCount,
            invalidSampleCount,
            adjacentValidPairCount,
            startValid ? firstSample.UnwrappedAngleDegrees : float.NaN,
            reachValid ? reachSample.UnwrappedAngleDegrees : float.NaN,
            endValid ? finalSample.UnwrappedAngleDegrees : float.NaN,
            rangeValid ? maximumContiguousSegmentRangeDegrees : float.NaN,
            rangeValid ? totalAngularTravelDegrees : float.NaN,
            rangeComplete,
            travelComplete,
            hasStartTime,
            hasReachTime,
            hasEndTime,
            startTimeSeconds,
            reachTimeSeconds,
            endTimeSeconds);
    }

    public List<SwivelAngleSample> GetSamples()
    {
        return new List<SwivelAngleSample>(samples);
    }

    public static bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }
}

/// <summary>One physics-frequency SEW swivel sample. Invalid geometry is represented explicitly.</summary>
public sealed class SwivelAngleSample
{
    public float TimeSeconds { get; private set; }
    public bool Valid { get; private set; }
    public float AngleDegrees { get; private set; }
    public float UnwrappedAngleDegrees { get; private set; }
    public float ShoulderWristDistanceMeters { get; private set; }
    public float ElbowProjectionMagnitudeMeters { get; private set; }
    public float ReferenceProjectionMagnitude { get; private set; }
    public string InvalidReason { get; private set; }
    public int ContinuitySegmentId { get; private set; }

    public SwivelAngleSample(
        float timeSeconds,
        bool valid,
        float angleDegrees,
        float unwrappedAngleDegrees,
        float shoulderWristDistanceMeters,
        float elbowProjectionMagnitudeMeters,
        float referenceProjectionMagnitude,
        string invalidReason,
        int continuitySegmentId)
    {
        TimeSeconds = timeSeconds;
        Valid = valid;
        AngleDegrees = angleDegrees;
        UnwrappedAngleDegrees = unwrappedAngleDegrees;
        ShoulderWristDistanceMeters = shoulderWristDistanceMeters;
        ElbowProjectionMagnitudeMeters = elbowProjectionMagnitudeMeters;
        ReferenceProjectionMagnitude = referenceProjectionMagnitude;
        InvalidReason = invalidReason ?? string.Empty;
        ContinuitySegmentId = continuitySegmentId;
    }
}

/// <summary>Per-episode SEW swivel statistics and the phase-anchor timestamps.</summary>
public sealed class SwivelAngleMetrics
{
    public bool ConfigurationValid { get; private set; }
    public bool ReachedTarget { get; private set; }
    public bool StartAngleValid { get; private set; }
    public bool ReachAngleValid { get; private set; }
    public bool EndAngleValid { get; private set; }
    public int ValidSampleCount { get; private set; }
    public int InvalidSampleCount { get; private set; }
    public int AdjacentValidPairCount { get; private set; }
    public bool RangeComplete { get; private set; }
    public bool TravelComplete { get; private set; }
    public float StartAngleDegrees { get; private set; }
    public float ReachAngleDegrees { get; private set; }
    public float EndAngleDegrees { get; private set; }
    public float RangeDegrees { get; private set; }
    public float TotalAngularTravelDegrees { get; private set; }
    public bool HasStartTime { get; private set; }
    public bool HasReachTime { get; private set; }
    public bool HasEndTime { get; private set; }
    public float StartTimeSeconds { get; private set; }
    public float ReachTimeSeconds { get; private set; }
    public float EndTimeSeconds { get; private set; }

    public SwivelAngleMetrics(
        bool configurationValid,
        bool reachedTarget,
        bool startAngleValid,
        bool reachAngleValid,
        bool endAngleValid,
        int validSampleCount,
        int invalidSampleCount,
        int adjacentValidPairCount,
        float startAngleDegrees,
        float reachAngleDegrees,
        float endAngleDegrees,
        float rangeDegrees,
        float totalAngularTravelDegrees,
        bool rangeComplete,
        bool travelComplete,
        bool hasStartTime,
        bool hasReachTime,
        bool hasEndTime,
        float startTimeSeconds,
        float reachTimeSeconds,
        float endTimeSeconds)
    {
        ConfigurationValid = configurationValid;
        ReachedTarget = reachedTarget;
        StartAngleValid = startAngleValid;
        ReachAngleValid = reachAngleValid;
        EndAngleValid = endAngleValid;
        ValidSampleCount = validSampleCount;
        InvalidSampleCount = invalidSampleCount;
        AdjacentValidPairCount = adjacentValidPairCount;
        RangeComplete = rangeComplete;
        TravelComplete = travelComplete;
        StartAngleDegrees = startAngleDegrees;
        ReachAngleDegrees = reachAngleDegrees;
        EndAngleDegrees = endAngleDegrees;
        RangeDegrees = rangeDegrees;
        TotalAngularTravelDegrees = totalAngularTravelDegrees;
        HasStartTime = hasStartTime;
        HasReachTime = hasReachTime;
        HasEndTime = hasEndTime;
        StartTimeSeconds = startTimeSeconds;
        ReachTimeSeconds = reachTimeSeconds;
        EndTimeSeconds = endTimeSeconds;
    }
}
