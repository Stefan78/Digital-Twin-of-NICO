using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Measures physical joint motion during one episode. Sampling happens at Unity
/// physics frequency, independently of the Agent decision frequency. The first
/// sample is used as the baseline so an episode-reset teleport is not counted.
/// </summary>
public sealed class JointMovementEvaluator
{
    private sealed class JointState
    {
        public ArticulationBody Joint;
        public string JointName;
        public string Unit;
        public float FullRange;
        public bool Initialized;
        public float InitialCoordinate;
        public float PreviousCoordinate;
        public float MinimumCoordinate;
        public float MaximumCoordinate;
        public float TotalAbsoluteMovement;
        public float PostReachAbsoluteMovement;
        public int SampleCount;
        public int PostReachSampleCount;
    }

    private readonly List<JointState> states = new List<JointState>();
    private bool isSampling;
    private bool isPostReachPhase;

    public void Begin(IList<ArticulationBody> joints)
    {
        states.Clear();
        isSampling = true;
        isPostReachPhase = false;

        if (joints == null)
            return;

        HashSet<ArticulationBody> seen = new HashSet<ArticulationBody>();
        foreach (ArticulationBody joint in joints)
        {
            if (joint == null || !seen.Add(joint) || joint.dofCount <= 0)
                continue;

            ArticulationDrive drive = joint.xDrive;
            states.Add(new JointState
            {
                Joint = joint,
                JointName = joint.name,
                Unit = joint.jointType == ArticulationJointType.PrismaticJoint ? "m" : "deg",
                FullRange = Mathf.Abs(drive.upperLimit - drive.lowerLimit),
                Initialized = false,
                InitialCoordinate = 0f,
                PreviousCoordinate = 0f,
                MinimumCoordinate = 0f,
                MaximumCoordinate = 0f,
                TotalAbsoluteMovement = 0f,
                PostReachAbsoluteMovement = 0f,
                SampleCount = 0,
                PostReachSampleCount = 0
            });
        }
    }

    /// <summary>Call once from FixedUpdate while an episode is active.</summary>
    public void SamplePhysicsStep()
    {
        if (!isSampling)
            return;

        foreach (JointState state in states)
        {
            if (state.Joint == null || state.Joint.dofCount <= 0)
                continue;

            float coordinate = JointController.GetCurrentJointCoordinate(state.Joint);
            if (float.IsNaN(coordinate) || float.IsInfinity(coordinate))
                continue;

            if (!state.Initialized)
            {
                // The first physics-synchronized value is the episode baseline.
                // This deliberately excludes the joint reset/teleport.
                state.Initialized = true;
                state.InitialCoordinate = coordinate;
                state.PreviousCoordinate = coordinate;
                state.MinimumCoordinate = coordinate;
                state.MaximumCoordinate = coordinate;
                state.SampleCount = 1;
                continue;
            }

            float absoluteMovement = Mathf.Abs(coordinate - state.PreviousCoordinate);
            state.TotalAbsoluteMovement += absoluteMovement;
            if (isPostReachPhase)
            {
                state.PostReachAbsoluteMovement += absoluteMovement;
                state.PostReachSampleCount++;
            }
            state.PreviousCoordinate = coordinate;
            state.MinimumCoordinate = Mathf.Min(state.MinimumCoordinate, coordinate);
            state.MaximumCoordinate = Mathf.Max(state.MaximumCoordinate, coordinate);
            state.SampleCount++;
        }
    }

    /// <summary>Start a separate movement accumulator when the target is first reached.</summary>
    public void BeginPostReachPhase()
    {
        if (isSampling)
            isPostReachPhase = true;
    }

    public void StopSampling()
    {
        if (!isSampling)
            return;

        // Capture the final physics state in case FinishEpisode runs between
        // regular FixedUpdate callbacks.
        SamplePhysicsStep();
        isSampling = false;
    }

    public List<JointMovementMetric> GetMetrics()
    {
        List<JointMovementMetric> metrics = new List<JointMovementMetric>(states.Count);
        foreach (JointState state in states)
        {
            bool valid = state.Initialized;
            float finalCoordinate = state.PreviousCoordinate;
            float netDisplacement = valid ? finalCoordinate - state.InitialCoordinate : 0f;
            float rangeOfMotion = valid ? state.MaximumCoordinate - state.MinimumCoordinate : 0f;
            float normalizedTravel = valid && state.FullRange > 0.000001f
                ? state.TotalAbsoluteMovement / state.FullRange
                : 0f;
            bool postReachValid = valid && state.PostReachSampleCount > 0;
            float normalizedPostReachTravel = postReachValid && state.FullRange > 0.000001f
                ? state.PostReachAbsoluteMovement / state.FullRange
                : 0f;

            metrics.Add(new JointMovementMetric(
                state.JointName,
                state.Unit,
                valid,
                state.TotalAbsoluteMovement,
                normalizedTravel,
                netDisplacement,
                rangeOfMotion,
                state.SampleCount,
                postReachValid,
                state.PostReachAbsoluteMovement,
                normalizedPostReachTravel,
                state.PostReachSampleCount));
        }

        return metrics;
    }
}

/// <summary>Per-episode physical movement measurements for one articulation joint.</summary>
public sealed class JointMovementMetric
{
    public string JointName { get; private set; }
    public string Unit { get; private set; }
    public bool Valid { get; private set; }
    public float TotalAbsoluteMovement { get; private set; }
    public float TotalAbsoluteMovementAsJointRangeFraction { get; private set; }
    public float NetDisplacement { get; private set; }
    public float RangeOfMotion { get; private set; }
    public int SampleCount { get; private set; }
    public bool PostReachValid { get; private set; }
    public float PostReachTotalAbsoluteMovement { get; private set; }
    public float PostReachTravelAsJointRangeFraction { get; private set; }
    public int PostReachSampleCount { get; private set; }

    public JointMovementMetric(
        string jointName,
        string unit,
        bool valid,
        float totalAbsoluteMovement,
        float totalAbsoluteMovementAsJointRangeFraction,
        float netDisplacement,
        float rangeOfMotion,
        int sampleCount,
        bool postReachValid,
        float postReachTotalAbsoluteMovement,
        float postReachTravelAsJointRangeFraction,
        int postReachSampleCount)
    {
        JointName = jointName;
        Unit = unit;
        Valid = valid;
        TotalAbsoluteMovement = totalAbsoluteMovement;
        TotalAbsoluteMovementAsJointRangeFraction = totalAbsoluteMovementAsJointRangeFraction;
        NetDisplacement = netDisplacement;
        RangeOfMotion = rangeOfMotion;
        SampleCount = sampleCount;
        PostReachValid = postReachValid;
        PostReachTotalAbsoluteMovement = postReachTotalAbsoluteMovement;
        PostReachTravelAsJointRangeFraction = postReachTravelAsJointRangeFraction;
        PostReachSampleCount = postReachSampleCount;
    }
}
