using System;
using UnityEngine;

/// <summary>
/// Evaluates a consecutive-step stability condition. A successful interval must
/// satisfy the configured position, velocity and acceleration constraints for N
/// consecutive Unity physics (FixedUpdate) samples. Velocity and acceleration can be measured while
/// independently excluded from the success predicate through Inspector options.
/// </summary>
public sealed class StableHoldEvaluator
{
    private readonly GameObject endEffector;
    private readonly GameObject target;
    private readonly float positionTolerance;
    private readonly float velocityTolerance;
    private readonly float accelerationTolerance;
    private readonly int requiredHoldSteps;
    private readonly bool requireVelocity;
    private readonly bool requireAcceleration;

    private ArticulationBody effectorVelocityArticulation;
    private ArticulationBody targetVelocityArticulation;
    private Rigidbody effectorVelocityRigidbody;
    private Rigidbody targetVelocityRigidbody;

    private Vector3 previousRelativePosition;
    private Vector3 previousRelativeVelocity;
    private float previousSampleTime;
    private bool hasPreviousRelativeVelocity;
    private bool hasPreviousSample;

    private int consecutiveStableSteps;
    private bool success;
    private int completionPhysicsStep;
    private float successfulSequenceMaximumSpeed = float.NaN;
    private float successfulSequenceMaximumAcceleration = float.NaN;
    private float candidateSequenceMaximumSpeed;
    private float candidateSequenceMaximumAcceleration;
    private bool candidateSequenceSpeedComplete;
    private bool candidateSequenceAccelerationComplete;

    // Welford population standard deviation for the successful N-step sequence.
    // Candidate statistics are discarded whenever any condition breaks continuity.
    private int stableConditionDistanceSampleCount;
    private double stableConditionDistanceMean;
    private double stableConditionDistanceM2;

    public StableHoldEvaluator(
        GameObject endEffector,
        GameObject targetObject,
        float positionTolerance,
        float velocityTolerance,
        float accelerationTolerance,
        int requiredHoldSteps,
        bool requireVelocity,
        bool requireAcceleration)
    {
        this.endEffector = endEffector;
        target = targetObject;
        this.positionTolerance = Mathf.Max(0f, positionTolerance);
        this.velocityTolerance = Mathf.Max(0f, velocityTolerance);
        this.accelerationTolerance = Mathf.Max(0f, accelerationTolerance);
        this.requiredHoldSteps = Mathf.Max(1, requiredHoldSteps);
        this.requireVelocity = requireVelocity;
        this.requireAcceleration = requireAcceleration;

        CacheVelocityBodies();
    }

    private void CacheVelocityBodies()
    {
        effectorVelocityArticulation = endEffector.GetComponentInParent<ArticulationBody>();
        targetVelocityArticulation = target.GetComponentInParent<ArticulationBody>();

        if (effectorVelocityArticulation == null)
            effectorVelocityRigidbody = endEffector.GetComponentInParent<Rigidbody>();
        if (targetVelocityArticulation == null)
            targetVelocityRigidbody = target.GetComponentInParent<Rigidbody>();

        if (effectorVelocityArticulation == null && effectorVelocityRigidbody == null)
        {
            Debug.LogWarning(
                "[NicoAgentReach] No physics body was found for the end effector. " +
                "Relative velocity will be estimated from synchronized position samples.");
        }
    }

    /// <summary>
    /// Call once after the reset pose has advanced through a complete physics
    /// cycle. This seeds all finite-difference histories for the new episode.
    /// </summary>
    public void Reset()
    {
        consecutiveStableSteps = 0;
        success = false;
        completionPhysicsStep = 0;
        successfulSequenceMaximumSpeed = float.NaN;
        successfulSequenceMaximumAcceleration = float.NaN;
        ResetCandidateSequenceExtrema();
        stableConditionDistanceSampleCount = 0;
        stableConditionDistanceMean = 0.0;
        stableConditionDistanceM2 = 0.0;

        previousRelativePosition = target.transform.position - endEffector.transform.position;
        previousSampleTime = Time.fixedTime;
        hasPreviousSample = true;

        if (TryGetPhysicsRelativeVelocity(out Vector3 physicsRelativeVelocity))
        {
            previousRelativeVelocity = physicsRelativeVelocity;
            hasPreviousRelativeVelocity = true;
        }
        else
        {
            previousRelativeVelocity = Vector3.zero;
            hasPreviousRelativeVelocity = false;
        }
    }

    /// <summary>Measure relative speed and acceleration since the previous physics sample.</summary>
    public StableHoldKinematics SampleKinematics()
    {
        Vector3 currentRelativePosition = target.transform.position - endEffector.transform.position;
        float currentTime = Time.fixedTime;
        float elapsed = hasPreviousSample ? currentTime - previousSampleTime : 0f;

        Vector3 relativeVelocity;
        bool velocityValid;
        if (TryGetPhysicsRelativeVelocity(out Vector3 physicsVelocity))
        {
            relativeVelocity = physicsVelocity;
            velocityValid = IsFinite(relativeVelocity);
        }
        else if (hasPreviousSample && elapsed > 0.000001f)
        {
            relativeVelocity = (currentRelativePosition - previousRelativePosition) / elapsed;
            velocityValid = IsFinite(relativeVelocity);
        }
        else
        {
            relativeVelocity = Vector3.zero;
            velocityValid = false;
        }

        Vector3 relativeAcceleration = Vector3.zero;
        bool accelerationValid = velocityValid && hasPreviousRelativeVelocity && elapsed > 0.000001f;
        if (accelerationValid)
        {
            relativeAcceleration = (relativeVelocity - previousRelativeVelocity) / elapsed;
            accelerationValid = IsFinite(relativeAcceleration);
        }

        previousRelativePosition = currentRelativePosition;
        previousSampleTime = currentTime;
        hasPreviousSample = true;
        if (velocityValid)
        {
            previousRelativeVelocity = relativeVelocity;
            hasPreviousRelativeVelocity = true;
        }

        return new StableHoldKinematics(
            velocityValid,
            relativeVelocity.magnitude,
            accelerationValid,
            relativeAcceleration.magnitude,
            elapsed);
    }

    private bool TryGetPhysicsRelativeVelocity(out Vector3 relativeVelocity)
    {
        Vector3 effectorVelocity = Vector3.zero;
        Vector3 targetVelocity = Vector3.zero;
        bool hasAnyPhysicsSource =
            effectorVelocityArticulation != null || targetVelocityArticulation != null ||
            effectorVelocityRigidbody != null || targetVelocityRigidbody != null;

        if (!hasAnyPhysicsSource)
        {
            relativeVelocity = Vector3.zero;
            return false;
        }

        if (effectorVelocityArticulation != null)
            effectorVelocity = effectorVelocityArticulation.GetPointVelocity(endEffector.transform.position);
        else if (effectorVelocityRigidbody != null)
            effectorVelocity = effectorVelocityRigidbody.GetPointVelocity(endEffector.transform.position);

        if (targetVelocityArticulation != null)
            targetVelocity = targetVelocityArticulation.GetPointVelocity(target.transform.position);
        else if (targetVelocityRigidbody != null)
            targetVelocity = targetVelocityRigidbody.GetPointVelocity(target.transform.position);

        relativeVelocity = targetVelocity - effectorVelocity;
        return IsFinite(relativeVelocity);
    }

    public void Update(float distance, StableHoldKinematics kinematics, int episodePhysicsStep)
    {
        bool positionSatisfied = IsFinite(distance) && distance <= positionTolerance;
        bool velocitySatisfied = !requireVelocity ||
            (kinematics.VelocityValid && kinematics.RelativeSpeedMetersPerSecond <= velocityTolerance);
        bool accelerationSatisfied = !requireAcceleration ||
            (kinematics.AccelerationValid && kinematics.RelativeAccelerationMetersPerSecondSquared <= accelerationTolerance);
        bool instantaneousConditionSatisfied = positionSatisfied && velocitySatisfied && accelerationSatisfied;

        // The success event is latched at the first qualifying N-sample window,
        // but continue tracking the trailing consecutive-condition count so the
        // episode-end CSV field reflects the actual last sample. The successful
        // window's extrema and distance statistics remain frozen at completion.
        if (success)
        {
            consecutiveStableSteps = instantaneousConditionSatisfied
                ? consecutiveStableSteps + 1
                : 0;
            return;
        }

        if (!instantaneousConditionSatisfied)
        {
            consecutiveStableSteps = 0;
            ResetCandidateSequenceExtrema();
            ResetStableSequenceDistanceStatistics();
            return;
        }

        AddStableConditionDistanceSample(distance);
        consecutiveStableSteps++;
        if (kinematics.VelocityValid)
            candidateSequenceMaximumSpeed = Mathf.Max(candidateSequenceMaximumSpeed, kinematics.RelativeSpeedMetersPerSecond);
        else
            candidateSequenceSpeedComplete = false;
        if (kinematics.AccelerationValid)
            candidateSequenceMaximumAcceleration = Mathf.Max(candidateSequenceMaximumAcceleration, kinematics.RelativeAccelerationMetersPerSecondSquared);
        else
            candidateSequenceAccelerationComplete = false;

        if (consecutiveStableSteps >= requiredHoldSteps)
        {
            success = true;
            completionPhysicsStep = episodePhysicsStep;
            successfulSequenceMaximumSpeed = candidateSequenceSpeedComplete ? candidateSequenceMaximumSpeed : float.NaN;
            successfulSequenceMaximumAcceleration = candidateSequenceAccelerationComplete ? candidateSequenceMaximumAcceleration : float.NaN;

            Debug.Log(
                $"[NicoAgentReach] Stable-hold success at physics step {completionPhysicsStep}. " +
                $"Consecutive physics steps={requiredHoldSteps}, position<={positionTolerance:F4}m, " +
                $"velocity constraint enabled={requireVelocity} (limit={velocityTolerance:F4}m/s), " +
                $"acceleration constraint enabled={requireAcceleration} (limit={accelerationTolerance:F4}m/s^2).");
        }
    }


    private void ResetCandidateSequenceExtrema()
    {
        candidateSequenceMaximumSpeed = 0f;
        candidateSequenceMaximumAcceleration = 0f;
        candidateSequenceSpeedComplete = true;
        candidateSequenceAccelerationComplete = true;
    }


    private void ResetStableSequenceDistanceStatistics()
    {
        stableConditionDistanceSampleCount = 0;
        stableConditionDistanceMean = 0.0;
        stableConditionDistanceM2 = 0.0;
    }

    private void AddStableConditionDistanceSample(float distance)
    {
        stableConditionDistanceSampleCount++;
        double delta = distance - stableConditionDistanceMean;
        stableConditionDistanceMean += delta / stableConditionDistanceSampleCount;
        double deltaAfterMeanUpdate = distance - stableConditionDistanceMean;
        stableConditionDistanceM2 += delta * deltaAfterMeanUpdate;
    }

    public StableHoldMetrics GetMetrics(StableHoldKinematics lastKinematics)
    {
        bool stdDevValid = success && stableConditionDistanceSampleCount >= requiredHoldSteps;
        float standardDeviation = stdDevValid
            ? (float)Math.Sqrt(Math.Max(0.0, stableConditionDistanceM2 / stableConditionDistanceSampleCount))
            : float.NaN;

        return new StableHoldMetrics(
            success,
            completionPhysicsStep,
            consecutiveStableSteps,
            positionTolerance,
            velocityTolerance,
            accelerationTolerance,
            requiredHoldSteps,
            stdDevValid ? stableConditionDistanceSampleCount : 0,
            stdDevValid,
            standardDeviation,
            requireVelocity,
            requireAcceleration,
            successfulSequenceMaximumSpeed,
            successfulSequenceMaximumAcceleration,
            lastKinematics.VelocityValid,
            lastKinematics.RelativeSpeedMetersPerSecond,
            lastKinematics.AccelerationValid,
            lastKinematics.RelativeAccelerationMetersPerSecondSquared);
    }

    private static bool IsFinite(Vector3 value)
    {
        return IsFinite(value.x) && IsFinite(value.y) && IsFinite(value.z);
    }

    private static bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }
}

public struct StableHoldKinematics
{
    public bool VelocityValid { get; }
    public float RelativeSpeedMetersPerSecond { get; }
    public bool AccelerationValid { get; }
    public float RelativeAccelerationMetersPerSecondSquared { get; }
    public float SampleIntervalSeconds { get; }

    public StableHoldKinematics(
        bool velocityValid,
        float relativeSpeedMetersPerSecond,
        bool accelerationValid,
        float relativeAccelerationMetersPerSecondSquared,
        float sampleIntervalSeconds)
    {
        VelocityValid = velocityValid;
        RelativeSpeedMetersPerSecond = relativeSpeedMetersPerSecond;
        AccelerationValid = accelerationValid;
        RelativeAccelerationMetersPerSecondSquared = relativeAccelerationMetersPerSecondSquared;
        SampleIntervalSeconds = sampleIntervalSeconds;
    }
}

public struct StableHoldMetrics
{
    public bool Success { get; }
    public int CompletionPhysicsStep { get; }
    public int ConsecutiveStablePhysicsStepsAtEnd { get; }
    public float PositionToleranceMeters { get; }
    public float VelocityToleranceMetersPerSecond { get; }
    public float AccelerationToleranceMetersPerSecondSquared { get; }
    public int RequiredPhysicsSteps { get; }
    public int HoldDistanceSampleCount { get; }
    public bool HoldDistanceStdDevValid { get; }
    public float HoldDistanceStdDev { get; }
    public bool VelocityConditionEnabled { get; }
    public bool AccelerationConditionEnabled { get; }
    public float SuccessfulSequenceMaximumSpeedMetersPerSecond { get; }
    public float SuccessfulSequenceMaximumAccelerationMetersPerSecondSquared { get; }
    public bool LastVelocityValid { get; }
    public float LastRelativeSpeedMetersPerSecond { get; }
    public bool LastAccelerationValid { get; }
    public float LastRelativeAccelerationMetersPerSecondSquared { get; }

    public StableHoldMetrics(
        bool success,
        int completionPhysicsStep,
        int consecutiveStableStepsAtEnd,
        float positionToleranceMeters,
        float velocityToleranceMetersPerSecond,
        float accelerationToleranceMetersPerSecondSquared,
        int requiredPhysicsSteps,
        int holdDistanceSampleCount,
        bool holdDistanceStdDevValid,
        float holdDistanceStdDev,
        bool velocityConditionEnabled,
        bool accelerationConditionEnabled,
        float successfulSequenceMaximumSpeedMetersPerSecond,
        float successfulSequenceMaximumAccelerationMetersPerSecondSquared,
        bool lastVelocityValid,
        float lastRelativeSpeedMetersPerSecond,
        bool lastAccelerationValid,
        float lastRelativeAccelerationMetersPerSecondSquared)
    {
        Success = success;
        CompletionPhysicsStep = completionPhysicsStep;
        ConsecutiveStablePhysicsStepsAtEnd = consecutiveStableStepsAtEnd;
        PositionToleranceMeters = positionToleranceMeters;
        VelocityToleranceMetersPerSecond = velocityToleranceMetersPerSecond;
        AccelerationToleranceMetersPerSecondSquared = accelerationToleranceMetersPerSecondSquared;
        RequiredPhysicsSteps = requiredPhysicsSteps;
        HoldDistanceSampleCount = holdDistanceSampleCount;
        HoldDistanceStdDevValid = holdDistanceStdDevValid;
        HoldDistanceStdDev = holdDistanceStdDev;
        VelocityConditionEnabled = velocityConditionEnabled;
        AccelerationConditionEnabled = accelerationConditionEnabled;
        SuccessfulSequenceMaximumSpeedMetersPerSecond = successfulSequenceMaximumSpeedMetersPerSecond;
        SuccessfulSequenceMaximumAccelerationMetersPerSecondSquared = successfulSequenceMaximumAccelerationMetersPerSecondSquared;
        LastVelocityValid = lastVelocityValid;
        LastRelativeSpeedMetersPerSecond = lastRelativeSpeedMetersPerSecond;
        LastAccelerationValid = lastAccelerationValid;
        LastRelativeAccelerationMetersPerSecondSquared = lastRelativeAccelerationMetersPerSecondSquared;
    }
}
