using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;

/// <summary>
/// Writes one raw row per fixed-set inference episode and a distribution summary
/// when the requested evaluation set has completed. This class does not affect
/// rewards, observations, actions, or episode termination.
/// </summary>
public sealed class FixedEvaluationCsvLogger
{
    private readonly string runLabel;
    private readonly int targetSeed;
    private readonly int requestedEpisodes;
    private string episodesCsvPath;
    private string summaryCsvPath;
    private string jointCommandProfilesCsvPath;
    private string swivelProfilesCsvPath;

    private readonly List<double> stableHoldSuccess = new List<double>();
    private readonly List<double> reachEvent = new List<double>();
    private readonly List<double> jerkValid = new List<double>();
    private readonly List<double> sparcValid = new List<double>();
    private readonly List<double> settlingAll = new List<double>();
    private readonly List<double> settlingSuccessfulOnly = new List<double>();
    private readonly List<double> holdDistanceStdDev = new List<double>();
    private readonly List<double> jerk = new List<double>();
    private readonly List<double> sparc = new List<double>();
    private readonly List<double> initialDistance = new List<double>();
    private readonly List<double> episodeSteps = new List<double>();
    private readonly List<double> cumulativeReward = new List<double>();

    private readonly List<double> pathLengthRatioValid = new List<double>();
    private readonly List<double> pathLengthRatio = new List<double>();
    private readonly List<double> actualPathLengthMeters = new List<double>();
    private readonly List<double> straightLineDistanceMeters = new List<double>();
    private readonly List<double> peakToMeanSpeedRatioValid = new List<double>();
    private readonly List<double> peakToMeanSpeedRatio = new List<double>();
    private readonly List<double> peakSpeedMetersPerSecond = new List<double>();
    private readonly List<double> meanSpeedMetersPerSecond = new List<double>();
    private readonly List<double> speedProfileShapeValid = new List<double>();
    private readonly List<double> minimumJerkSpeedProfileRmse = new List<double>();
    private readonly List<double> minimumJerkSpeedProfileCorrelationValid = new List<double>();
    private readonly List<double> minimumJerkSpeedProfileCorrelation = new List<double>();

    private readonly List<double> swivelStartAngle = new List<double>();
    private readonly List<double> swivelReachAngle = new List<double>();
    private readonly List<double> swivelEndAngle = new List<double>();
    private readonly List<double> swivelRange = new List<double>();
    private readonly List<double> swivelTotalAngularTravel = new List<double>();
    private readonly List<double> swivelValidSampleFraction = new List<double>();

    private sealed class JointMovementColumn
    {
        public ArticulationBody Joint;
        public string JointName;
        public string Unit;
        public string HeaderKey;
    }

    private readonly List<JointMovementColumn> jointMovementColumns =
        new List<JointMovementColumn>();

    private sealed class JointCommandSample
    {
        public int DecisionStep;
        public bool HasReachedTargetAtSample;
        public int PostReachDecision;
        public float[] Commands;
        public float EffectiveMaxAccumulatedChange;
    }

    private readonly List<JointCommandSample> currentJointCommandSamples =
        new List<JointCommandSample>();

    private bool completed;

    public string EpisodesCsvPath => episodesCsvPath;
    public string SummaryCsvPath => summaryCsvPath;
    public string JointCommandProfilesCsvPath => jointCommandProfilesCsvPath;
    public string SwivelProfilesCsvPath => swivelProfilesCsvPath;

    public FixedEvaluationCsvLogger(
        string requestedRunLabel,
        int seed,
        int requestedEpisodeCount,
        IList<ArticulationBody> trackedJoints)
    {
        runLabel = string.IsNullOrWhiteSpace(requestedRunLabel)
            ? "NICO_evaluation"
            : requestedRunLabel.Trim();
        targetSeed = seed;
        requestedEpisodes = Mathf.Max(1, requestedEpisodeCount);

        if (trackedJoints != null)
        {
            HashSet<ArticulationBody> seenJoints = new HashSet<ArticulationBody>();
            foreach (ArticulationBody joint in trackedJoints)
            {
                if (joint == null || joint.dofCount <= 0 || !seenJoints.Add(joint))
                    continue;

                int jointIndex = jointMovementColumns.Count;
                string jointName = SanitizeColumnName(joint.name);
                string unit = joint.jointType == ArticulationJointType.PrismaticJoint ? "m" : "deg";
                jointMovementColumns.Add(new JointMovementColumn
                {
                    Joint = joint,
                    JointName = joint.name,
                    Unit = unit,
                    HeaderKey = jointIndex.ToString("D3", CultureInfo.InvariantCulture) + "__" + jointName
                });
            }
        }

        string safeLabel = SanitizeFileName(runLabel);
        string timestamp = DateTime.Now.ToString("yyyyMMdd_HHmmss_fff", CultureInfo.InvariantCulture);
        string outputDirectory = Path.GetFullPath(
            Path.Combine(Application.dataPath, "..", "NicoEvaluationResults"));
        string fileStem = $"{safeLabel}_seed{targetSeed}_{timestamp}";

        episodesCsvPath = Path.Combine(outputDirectory, $"NicoEvalEpisodes_{fileStem}.csv");
        summaryCsvPath = Path.Combine(outputDirectory, $"NicoEvalSummary_{fileStem}.csv");
        jointCommandProfilesCsvPath = Path.Combine(outputDirectory, $"NicoEvalJointCommandProfiles_{fileStem}.csv");
        swivelProfilesCsvPath = Path.Combine(outputDirectory, $"NicoEvalSwivelProfiles_{fileStem}.csv");

        try
        {
            Directory.CreateDirectory(outputDirectory);
            StringBuilder header = new StringBuilder();
            header.Append(
                "RunLabel,Episode,TargetSeed,TargetWorldX,TargetWorldY,TargetWorldZ," +
                "InitialTargetDistanceM,DecisionSteps,LegacyReachAndHoldSuccess,CumulativeReward," +
                "StableHoldSuccess,SettlingTimeSteps,HoldDistanceStdDevValid,HoldDistanceStdDevM,HoldDistanceSampleCount," +
                "ReachedReachDistance,JerkValid,CartesianDimensionlessSquaredJerk,SPARCValid,SPARC," +
                "ReachDurationSeconds,ReachAmplitudeMeters,RawTrajectorySamples,AnalysisSamples,PhysicsSamplingFrequencyHz," +
                "FixedDeltaTime,TimeScale,PositionToleranceM,VelocityToleranceMPerS,RequiredHoldDecisions," +
                "ReachDistanceM,PostReachDecisions,MaxReachDecisions," +
                "PathLengthRatioValid,PathLengthRatio,ActualPathLengthMeters,StraightLineDistanceMeters," +
                "PeakToMeanSpeedRatioValid,PeakToMeanSpeedRatio,PeakSpeedMetersPerSecond,MeanSpeedMetersPerSecond," +
                "SpeedProfileShapeValid,MinimumJerkSpeedProfileRMSE,MinimumJerkSpeedProfileCorrelationValid," +
                "MinimumJerkSpeedProfileCorrelation,EpisodeStartToReachNormalizedSpeedProfile101," +
                "EffectiveActionChangeMagnitude,EffectiveMaxAccumulatedChange," +
                "SwivelConfigurationValid,SwivelStartAngleValid,SwivelStartAngleDeg," +
                "SwivelReachAngleValid,SwivelAngleAtReachDeg,SwivelEndAngleValid,SwivelEndAngleDeg," +
                "SwivelRangeValid,SwivelRangeDeg,SwivelTotalAngularTravelValid,SwivelTotalAngularTravelDeg," +
                "SwivelValidSampleCount,SwivelInvalidSampleCount,SwivelValidSampleFraction");

            foreach (JointMovementColumn column in jointMovementColumns)
            {
                header.Append(",JointMotionValid__").Append(column.HeaderKey);
                header.Append(",JointTravelFractionOfRange__").Append(column.HeaderKey);
                header.Append(",JointTotalAbsTravel__").Append(column.HeaderKey).Append("__").Append(column.Unit);
                header.Append(",JointPostReachMotionValid__").Append(column.HeaderKey);
                header.Append(",JointPostReachTravelFractionOfRange__").Append(column.HeaderKey);
                header.Append(",JointPostReachTotalAbsTravel__").Append(column.HeaderKey).Append("__").Append(column.Unit);
                header.Append(",JointNetDisplacement__").Append(column.HeaderKey).Append("__").Append(column.Unit);
                header.Append(",JointRangeOfMotion__").Append(column.HeaderKey).Append("__").Append(column.Unit);
            }

            header.Append(Environment.NewLine);
            File.WriteAllText(episodesCsvPath, header.ToString(), Encoding.UTF8);

            StringBuilder commandHeader = new StringBuilder();
            commandHeader.Append(
                "RunLabel,Episode,DecisionStep,EpisodeReachedTarget,HasReachedTargetAtSample," +
                "PostReachDecision,PhaseCoordinateValid,NormalizedEpisodePhase,EffectiveMaxAccumulatedChange");
            foreach (JointMovementColumn column in jointMovementColumns)
            {
                commandHeader.Append(",AccumulatedCommand__").Append(column.HeaderKey).Append("__").Append(column.Unit);
                commandHeader.Append(",AccumulatedCommandFractionOfMax__").Append(column.HeaderKey);
            }
            commandHeader.Append(Environment.NewLine);
            File.WriteAllText(jointCommandProfilesCsvPath, commandHeader.ToString(), Encoding.UTF8);

            StringBuilder swivelHeader = new StringBuilder();
            swivelHeader.Append(
                "RunLabel,Episode,SampleIndex,TimeSeconds,RelativeTimeSeconds,EpisodeReachedTarget," +
                "HasReachedTargetAtSample,PhaseCoordinateValid,NormalizedEpisodePhase,SwivelValid,InvalidReason," +
                "SwivelAngleDeg,SwivelUnwrappedAngleDeg,ShoulderWristDistanceM," +
                "ElbowProjectionMagnitudeM,ReferenceProjectionMagnitude");
            swivelHeader.Append(Environment.NewLine);
            File.WriteAllText(swivelProfilesCsvPath, swivelHeader.ToString(), Encoding.UTF8);

            Debug.Log("[NicoEvaluation] Per-episode CSV: " + episodesCsvPath);
            Debug.Log("[NicoEvaluation] Per-decision joint-command profile CSV: " + jointCommandProfilesCsvPath);
            Debug.Log("[NicoEvaluation] Physics-frequency SEW swivel profile CSV: " + swivelProfilesCsvPath);
            Debug.Log("[NicoEvaluation] Summary CSV (written after final episode): " + summaryCsvPath);
            Debug.Log("[NicoEvaluation] Results are saved in the Unity project folder: NicoEvaluationResults.");
        }
        catch (Exception exception)
        {
            Debug.LogError("[NicoEvaluation] Could not create evaluation CSV files: " + exception);
            episodesCsvPath = null;
            summaryCsvPath = null;
            jointCommandProfilesCsvPath = null;
            swivelProfilesCsvPath = null;
        }
    }

    /// <summary>Clear the in-memory accumulated-command samples at episode start.</summary>
    public void BeginJointCommandProfileEpisode()
    {
        currentJointCommandSamples.Clear();
    }

    /// <summary>
    /// Capture the accumulated action-command state for every tracked joint at one
    /// Agent decision. Continuation values are derived using the same coupling ratio
    /// as JointController; fixed joints are represented by zero.
    /// </summary>
    public void RecordJointCommandSample(
        int decisionStep,
        bool hasReachedTargetAtSample,
        int postReachDecision,
        JointController controller,
        float effectiveMaxAccumulatedChange)
    {
        if (completed || controller == null || string.IsNullOrEmpty(jointCommandProfilesCsvPath))
            return;

        float[] commands = new float[jointMovementColumns.Count];
        for (int i = 0; i < jointMovementColumns.Count; i++)
        {
            ArticulationBody joint = jointMovementColumns[i].Joint;
            commands[i] = joint != null ? controller.GetAccumulatedCommandForJoint(joint) : 0f;
        }

        currentJointCommandSamples.Add(new JointCommandSample
        {
            DecisionStep = Mathf.Max(0, decisionStep),
            HasReachedTargetAtSample = hasReachedTargetAtSample,
            PostReachDecision = Mathf.Max(0, postReachDecision),
            Commands = commands,
            EffectiveMaxAccumulatedChange = Mathf.Max(0f, effectiveMaxAccumulatedChange)
        });
    }

    public void WriteEpisode(
        int episodeNumber,
        Vector3 targetWorldPosition,
        float initialTargetDistance,
        int decisionSteps,
        bool legacyReachAndHoldSuccess,
        float episodeCumulativeReward,
        StableHoldMetrics stableHold,
        ReachingSmoothnessMetrics smoothness,
        float fixedDeltaTime,
        float timeScale,
        float positionTolerance,
        float velocityTolerance,
        int requiredHoldDecisions,
        float reachDistance,
        int postReachDecisions,
        int maxReachDecisions,
        float effectiveActionChangeMagnitude,
        float effectiveMaxAccumulatedChange,
        IList<JointMovementMetric> jointMovementMetrics,
        SwivelAngleMetrics swivelMetrics,
        IList<SwivelAngleSample> swivelSamples)
    {
        if (completed)
            return;

        WriteJointCommandProfileEpisode(
            episodeNumber, smoothness.ReachedTarget, postReachDecisions);
        WriteSwivelProfileEpisode(episodeNumber, swivelMetrics, swivelSamples);

        stableHoldSuccess.Add(stableHold.Success ? 1.0 : 0.0);
        reachEvent.Add(smoothness.ReachedTarget ? 1.0 : 0.0);
        jerkValid.Add(smoothness.DimensionlessJerkValid ? 1.0 : 0.0);
        sparcValid.Add(smoothness.SparcValid ? 1.0 : 0.0);
        settlingAll.Add(stableHold.Success ? stableHold.SettlingTimeSteps : 1.0);
        if (stableHold.Success)
            settlingSuccessfulOnly.Add(stableHold.SettlingTimeSteps);
        if (stableHold.HoldDistanceStdDevValid)
            holdDistanceStdDev.Add(stableHold.HoldDistanceStdDev);
        if (smoothness.DimensionlessJerkValid)
            jerk.Add(smoothness.CartesianDimensionlessSquaredJerk);
        if (smoothness.SparcValid)
            sparc.Add(smoothness.Sparc);

        initialDistance.Add(initialTargetDistance);
        episodeSteps.Add(decisionSteps);
        cumulativeReward.Add(episodeCumulativeReward);

        pathLengthRatioValid.Add(smoothness.PathLengthRatioValid ? 1.0 : 0.0);
        if (smoothness.PathLengthRatioValid)
        {
            pathLengthRatio.Add(smoothness.PathLengthRatio);
            actualPathLengthMeters.Add(smoothness.ActualPathLengthMeters);
            straightLineDistanceMeters.Add(smoothness.StraightLineDistanceMeters);
        }

        peakToMeanSpeedRatioValid.Add(smoothness.PeakToMeanSpeedRatioValid ? 1.0 : 0.0);
        if (smoothness.PeakToMeanSpeedRatioValid)
        {
            peakToMeanSpeedRatio.Add(smoothness.PeakToMeanSpeedRatio);
            peakSpeedMetersPerSecond.Add(smoothness.PeakSpeedMetersPerSecond);
            meanSpeedMetersPerSecond.Add(smoothness.MeanSpeedMetersPerSecond);
        }

        speedProfileShapeValid.Add(smoothness.SpeedProfileShapeValid ? 1.0 : 0.0);
        if (smoothness.SpeedProfileShapeValid)
            minimumJerkSpeedProfileRmse.Add(smoothness.MinimumJerkSpeedProfileRmse);

        minimumJerkSpeedProfileCorrelationValid.Add(
            smoothness.MinimumJerkSpeedProfileCorrelationValid ? 1.0 : 0.0);
        if (smoothness.MinimumJerkSpeedProfileCorrelationValid)
            minimumJerkSpeedProfileCorrelation.Add(smoothness.MinimumJerkSpeedProfileCorrelation);

        if (swivelMetrics != null)
        {
            if (swivelMetrics.StartAngleValid)
                swivelStartAngle.Add(swivelMetrics.StartAngleDegrees);
            if (swivelMetrics.ReachAngleValid)
                swivelReachAngle.Add(swivelMetrics.ReachAngleDegrees);
            if (swivelMetrics.EndAngleValid)
                swivelEndAngle.Add(swivelMetrics.EndAngleDegrees);
            if (SwivelAngleEvaluator.IsFinite(swivelMetrics.RangeDegrees))
                swivelRange.Add(swivelMetrics.RangeDegrees);
            if (SwivelAngleEvaluator.IsFinite(swivelMetrics.TotalAngularTravelDegrees))
                swivelTotalAngularTravel.Add(swivelMetrics.TotalAngularTravelDegrees);
            int totalSwivelSamples = swivelMetrics.ValidSampleCount + swivelMetrics.InvalidSampleCount;
            if (totalSwivelSamples > 0)
                swivelValidSampleFraction.Add(swivelMetrics.ValidSampleCount / (double)totalSwivelSamples);
        }

        if (string.IsNullOrEmpty(episodesCsvPath))
            return;

        List<string> fields = new List<string>
        {
            Csv(runLabel),
            I(episodeNumber),
            I(targetSeed),
            F(targetWorldPosition.x),
            F(targetWorldPosition.y),
            F(targetWorldPosition.z),
            F(initialTargetDistance),
            I(decisionSteps),
            B(legacyReachAndHoldSuccess),
            F(episodeCumulativeReward),
            B(stableHold.Success),
            I(stableHold.Success ? stableHold.SettlingTimeSteps : 1),
            B(stableHold.HoldDistanceStdDevValid),
            stableHold.HoldDistanceStdDevValid ? F(stableHold.HoldDistanceStdDev) : string.Empty,
            I(stableHold.HoldDistanceSampleCount),
            B(smoothness.ReachedTarget),
            B(smoothness.DimensionlessJerkValid),
            smoothness.DimensionlessJerkValid ? F(smoothness.CartesianDimensionlessSquaredJerk) : string.Empty,
            B(smoothness.SparcValid),
            smoothness.SparcValid ? F(smoothness.Sparc) : string.Empty,
            (smoothness.DimensionlessJerkValid || smoothness.SparcValid || smoothness.PathLengthRatioValid || smoothness.PeakToMeanSpeedRatioValid || smoothness.SpeedProfileShapeValid) ? F(smoothness.DurationSeconds) : string.Empty,
            (smoothness.DimensionlessJerkValid || smoothness.SparcValid || smoothness.PathLengthRatioValid || smoothness.PeakToMeanSpeedRatioValid || smoothness.SpeedProfileShapeValid) ? F(smoothness.AmplitudeMeters) : string.Empty,
            I(smoothness.RawSampleCount),
            I(smoothness.AnalysisSampleCount),
            F(smoothness.SamplingFrequencyHz),
            F(fixedDeltaTime),
            F(timeScale),
            F(positionTolerance),
            F(velocityTolerance),
            I(requiredHoldDecisions),
            F(reachDistance),
            I(postReachDecisions),
            I(maxReachDecisions),
            B(smoothness.PathLengthRatioValid),
            smoothness.PathLengthRatioValid ? F(smoothness.PathLengthRatio) : string.Empty,
            smoothness.PathLengthRatioValid ? F(smoothness.ActualPathLengthMeters) : string.Empty,
            smoothness.PathLengthRatioValid ? F(smoothness.StraightLineDistanceMeters) : string.Empty,
            B(smoothness.PeakToMeanSpeedRatioValid),
            smoothness.PeakToMeanSpeedRatioValid ? F(smoothness.PeakToMeanSpeedRatio) : string.Empty,
            smoothness.PeakToMeanSpeedRatioValid ? F(smoothness.PeakSpeedMetersPerSecond) : string.Empty,
            smoothness.PeakToMeanSpeedRatioValid ? F(smoothness.MeanSpeedMetersPerSecond) : string.Empty,
            B(smoothness.SpeedProfileShapeValid),
            smoothness.SpeedProfileShapeValid ? F(smoothness.MinimumJerkSpeedProfileRmse) : string.Empty,
            B(smoothness.MinimumJerkSpeedProfileCorrelationValid),
            smoothness.MinimumJerkSpeedProfileCorrelationValid ? F(smoothness.MinimumJerkSpeedProfileCorrelation) : string.Empty,
            smoothness.SpeedProfileShapeValid ? Csv(SerializeSpeedProfile(smoothness.NormalizedSpeedProfile)) : string.Empty
        };

        fields.Add(F(effectiveActionChangeMagnitude));
        fields.Add(F(effectiveMaxAccumulatedChange));

        fields.Add(B(swivelMetrics != null && swivelMetrics.ConfigurationValid));
        fields.Add(B(swivelMetrics != null && swivelMetrics.StartAngleValid));
        fields.Add(swivelMetrics != null && swivelMetrics.StartAngleValid ? F(swivelMetrics.StartAngleDegrees) : string.Empty);
        fields.Add(B(swivelMetrics != null && swivelMetrics.ReachAngleValid));
        fields.Add(swivelMetrics != null && swivelMetrics.ReachAngleValid ? F(swivelMetrics.ReachAngleDegrees) : string.Empty);
        fields.Add(B(swivelMetrics != null && swivelMetrics.EndAngleValid));
        fields.Add(swivelMetrics != null && swivelMetrics.EndAngleValid ? F(swivelMetrics.EndAngleDegrees) : string.Empty);
        bool swivelRangeValid = swivelMetrics != null && SwivelAngleEvaluator.IsFinite(swivelMetrics.RangeDegrees);
        fields.Add(B(swivelRangeValid));
        fields.Add(swivelRangeValid ? F(swivelMetrics.RangeDegrees) : string.Empty);
        bool swivelTravelValid = swivelMetrics != null && SwivelAngleEvaluator.IsFinite(swivelMetrics.TotalAngularTravelDegrees);
        fields.Add(B(swivelTravelValid));
        fields.Add(swivelTravelValid ? F(swivelMetrics.TotalAngularTravelDegrees) : string.Empty);
        fields.Add(swivelMetrics != null ? I(swivelMetrics.ValidSampleCount) : "0");
        fields.Add(swivelMetrics != null ? I(swivelMetrics.InvalidSampleCount) : "0");
        int swivelSampleTotal = swivelMetrics != null ? swivelMetrics.ValidSampleCount + swivelMetrics.InvalidSampleCount : 0;
        fields.Add(swivelSampleTotal > 0 && swivelMetrics != null
            ? F(swivelMetrics.ValidSampleCount / (float)swivelSampleTotal)
            : string.Empty);

        for (int i = 0; i < jointMovementColumns.Count; i++)
        {
            JointMovementMetric metric = jointMovementMetrics != null && i < jointMovementMetrics.Count
                ? jointMovementMetrics[i]
                : null;
            bool valid = metric != null && metric.Valid;
            fields.Add(B(valid));
            fields.Add(valid ? F(metric.TotalAbsoluteMovementAsJointRangeFraction) : string.Empty);
            fields.Add(valid ? F(metric.TotalAbsoluteMovement) : string.Empty);
            fields.Add(B(metric != null && metric.PostReachValid));
            fields.Add(metric != null && metric.PostReachValid
                ? F(metric.PostReachTravelAsJointRangeFraction)
                : string.Empty);
            fields.Add(metric != null && metric.PostReachValid
                ? F(metric.PostReachTotalAbsoluteMovement)
                : string.Empty);
            fields.Add(valid ? F(metric.NetDisplacement) : string.Empty);
            fields.Add(valid ? F(metric.RangeOfMotion) : string.Empty);
        }

        try
        {
            File.AppendAllText(episodesCsvPath, string.Join(",", fields) + Environment.NewLine, Encoding.UTF8);
        }
        catch (Exception exception)
        {
            Debug.LogError("[NicoEvaluation] Failed to append episode CSV row: " + exception.Message);
        }
    }

    private void WriteSwivelProfileEpisode(
        int episodeNumber,
        SwivelAngleMetrics metrics,
        IList<SwivelAngleSample> episodeSamples)
    {
        if (string.IsNullOrEmpty(swivelProfilesCsvPath) || episodeSamples == null || episodeSamples.Count == 0)
            return;

        bool phaseValid = metrics != null && metrics.ConfigurationValid &&
            metrics.ReachedTarget && metrics.HasStartTime && metrics.HasReachTime && metrics.HasEndTime &&
            metrics.ReachTimeSeconds > metrics.StartTimeSeconds;
        float stabilizationDuration = phaseValid
            ? Mathf.Max(0f, metrics.EndTimeSeconds - metrics.ReachTimeSeconds)
            : 0f;

        try
        {
            StringBuilder builder = new StringBuilder();
            for (int i = 0; i < episodeSamples.Count; i++)
            {
                SwivelAngleSample sample = episodeSamples[i];
                float relativeTime = metrics != null && metrics.HasStartTime
                    ? sample.TimeSeconds - metrics.StartTimeSeconds
                    : float.NaN;
                bool samplePhaseValid = phaseValid;
                float normalizedPhase = float.NaN;
                bool isReachSample = false;

                if (samplePhaseValid)
                {
                    isReachSample = Mathf.Abs(sample.TimeSeconds - metrics.ReachTimeSeconds) <= 0.00001f;
                    if (sample.TimeSeconds <= metrics.ReachTimeSeconds)
                    {
                        normalizedPhase = (sample.TimeSeconds - metrics.StartTimeSeconds) /
                            (metrics.ReachTimeSeconds - metrics.StartTimeSeconds);
                    }
                    else if (stabilizationDuration > 0.000001f)
                    {
                        normalizedPhase = 1f +
                            (sample.TimeSeconds - metrics.ReachTimeSeconds) / stabilizationDuration;
                    }
                    else
                    {
                        normalizedPhase = 1f;
                    }

                    normalizedPhase = Mathf.Clamp(normalizedPhase, 0f, 2f);
                }

                List<string> fields = new List<string>
                {
                    Csv(runLabel),
                    I(episodeNumber),
                    I(i),
                    F(sample.TimeSeconds),
                    IsFinite(relativeTime) ? F(relativeTime) : string.Empty,
                    B(metrics != null && metrics.ReachedTarget),
                    B(isReachSample),
                    B(samplePhaseValid),
                    samplePhaseValid ? F(normalizedPhase) : string.Empty,
                    B(sample.Valid),
                    Csv(sample.InvalidReason),
                    sample.Valid ? F(sample.AngleDegrees) : string.Empty,
                    sample.Valid ? F(sample.UnwrappedAngleDegrees) : string.Empty,
                    IsFinite(sample.ShoulderWristDistanceMeters) ? F(sample.ShoulderWristDistanceMeters) : string.Empty,
                    IsFinite(sample.ElbowProjectionMagnitudeMeters) ? F(sample.ElbowProjectionMagnitudeMeters) : string.Empty,
                    IsFinite(sample.ReferenceProjectionMagnitude) ? F(sample.ReferenceProjectionMagnitude) : string.Empty
                };
                builder.Append(string.Join(",", fields)).Append(Environment.NewLine);
            }

            File.AppendAllText(swivelProfilesCsvPath, builder.ToString(), Encoding.UTF8);
        }
        catch (Exception exception)
        {
            Debug.LogError("[NicoEvaluation] Failed to append SEW swivel profile CSV rows: " + exception.Message);
        }
    }

    private static bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }

    private void WriteJointCommandProfileEpisode(
        int episodeNumber,
        bool episodeReachedTarget,
        int configuredPostReachSteps)
    {
        if (string.IsNullOrEmpty(jointCommandProfilesCsvPath) || currentJointCommandSamples.Count == 0)
            return;

        int reachDecisionStep = -1;
        if (episodeReachedTarget)
        {
            for (int i = 0; i < currentJointCommandSamples.Count; i++)
            {
                if (currentJointCommandSamples[i].HasReachedTargetAtSample)
                {
                    reachDecisionStep = currentJointCommandSamples[i].DecisionStep;
                    break;
                }
            }
        }

        if (episodeReachedTarget && reachDecisionStep <= 0)
        {
            Debug.LogWarning(
                $"[NicoEvaluation] Episode {episodeNumber} reached according to smoothness metrics, " +
                "but no valid first-reach decision was recorded in the joint-command profile.");
        }

        try
        {
            StringBuilder builder = new StringBuilder();
            foreach (JointCommandSample sample in currentJointCommandSamples)
            {
                bool phaseValid = episodeReachedTarget && reachDecisionStep > 0;
                double normalizedPhase = double.NaN;
                if (phaseValid)
                {
                    if (sample.DecisionStep <= reachDecisionStep)
                    {
                        normalizedPhase = sample.DecisionStep / (double)reachDecisionStep;
                    }
                    else if (configuredPostReachSteps > 0)
                    {
                        normalizedPhase = 1.0 +
                            Mathf.Clamp(sample.PostReachDecision / (float)configuredPostReachSteps, 0f, 1f);
                    }
                    else
                    {
                        normalizedPhase = 1.0;
                    }
                }

                List<string> fields = new List<string>
                {
                    Csv(runLabel),
                    I(episodeNumber),
                    I(sample.DecisionStep),
                    B(episodeReachedTarget),
                    B(sample.HasReachedTargetAtSample),
                    I(sample.PostReachDecision),
                    B(phaseValid),
                    phaseValid ? D(normalizedPhase) : string.Empty,
                    F(sample.EffectiveMaxAccumulatedChange)
                };

                for (int jointIndex = 0; jointIndex < jointMovementColumns.Count; jointIndex++)
                {
                    float command = sample.Commands != null && jointIndex < sample.Commands.Length
                        ? sample.Commands[jointIndex]
                        : 0f;
                    float normalizedCommand = sample.EffectiveMaxAccumulatedChange > 0.000001f
                        ? command / sample.EffectiveMaxAccumulatedChange
                        : 0f;
                    fields.Add(F(command));
                    fields.Add(F(normalizedCommand));
                }

                builder.Append(string.Join(",", fields)).Append(Environment.NewLine);
            }

            File.AppendAllText(jointCommandProfilesCsvPath, builder.ToString(), Encoding.UTF8);
        }
        catch (Exception exception)
        {
            Debug.LogError(
                "[NicoEvaluation] Failed to append joint-command profile CSV rows: " + exception.Message);
        }
        finally
        {
            currentJointCommandSamples.Clear();
        }
    }

    public void Complete(int completedEpisodes)
    {
        if (completed)
            return;

        completed = true;
        if (string.IsNullOrEmpty(summaryCsvPath))
        {
            Debug.LogWarning("[NicoEvaluation] Evaluation completed, but summary CSV could not be created.");
            return;
        }

        try
        {
            StringBuilder builder = new StringBuilder();
            builder.AppendLine("RunLabel,TargetSeed,CompletedEpisodes,RequestedEpisodes");
            builder.AppendLine(string.Join(",", Csv(runLabel), I(targetSeed), I(completedEpisodes), I(requestedEpisodes)));
            builder.AppendLine();
            builder.AppendLine("Metric,ValidCount,Mean,Median,SampleStdDev,P25,P75,P90");

            AppendSummary(builder, "StableHoldSuccessRate", stableHoldSuccess);
            AppendSummary(builder, "ReachDistanceEventRate", reachEvent);
            AppendSummary(builder, "JerkValidRate", jerkValid);
            AppendSummary(builder, "SPARCValidRate", sparcValid);
            AppendSummary(builder, "SettlingTimeSteps_AllEpisodes_FailureSentinel1", settlingAll);
            AppendSummary(builder, "SettlingTimeSteps_SuccessfulEpisodesOnly", settlingSuccessfulOnly);
            AppendSummary(builder, "HoldDistanceStdDev_M", holdDistanceStdDev);
            AppendSummary(builder, "CartesianDimensionlessSquaredJerk", jerk);
            AppendSummary(builder, "SPARC", sparc);
            AppendSummary(builder, "InitialTargetDistance_M", initialDistance);
            AppendSummary(builder, "EpisodeDecisionSteps", episodeSteps);
            AppendSummary(builder, "EpisodeCumulativeReward_DiagnosticOnly", cumulativeReward);

            AppendSummary(builder, "PathLengthRatio_ValidRate", pathLengthRatioValid);
            AppendSummary(builder, "PathLengthRatio", pathLengthRatio);
            AppendSummary(builder, "ActualPathLength_M", actualPathLengthMeters);
            AppendSummary(builder, "StraightLineDistance_M", straightLineDistanceMeters);
            AppendSummary(builder, "PeakToMeanSpeedRatio_ValidRate", peakToMeanSpeedRatioValid);
            AppendSummary(builder, "PeakToMeanSpeedRatio", peakToMeanSpeedRatio);
            AppendSummary(builder, "PeakSpeed_MPerS", peakSpeedMetersPerSecond);
            AppendSummary(builder, "MeanSpeed_MPerS", meanSpeedMetersPerSecond);
            AppendSummary(builder, "MinimumJerkSpeedProfile_ValidRate", speedProfileShapeValid);
            AppendSummary(builder, "MinimumJerkSpeedProfile_RMSE", minimumJerkSpeedProfileRmse);
            AppendSummary(builder, "MinimumJerkSpeedProfile_CorrelationValidRate", minimumJerkSpeedProfileCorrelationValid);
            AppendSummary(builder, "MinimumJerkSpeedProfile_Correlation", minimumJerkSpeedProfileCorrelation);
            AppendSummary(builder, "SEW_SwivelStartAngle_Deg", swivelStartAngle);
            AppendSummary(builder, "SEW_SwivelAngleAtReach_Deg", swivelReachAngle);
            AppendSummary(builder, "SEW_SwivelEndAngle_Deg", swivelEndAngle);
            AppendSummary(builder, "SEW_SwivelRange_Deg", swivelRange);
            AppendSummary(builder, "SEW_SwivelTotalAngularTravel_Deg", swivelTotalAngularTravel);
            AppendSummary(builder, "SEW_SwivelValidSampleFraction", swivelValidSampleFraction);

            File.WriteAllText(summaryCsvPath, builder.ToString(), Encoding.UTF8);
            Debug.Log("[NicoEvaluation] Evaluation summary written: " + summaryCsvPath);
        }
        catch (Exception exception)
        {
            Debug.LogError("[NicoEvaluation] Failed to write evaluation summary: " + exception);
        }
    }

    private static void AppendSummary(StringBuilder builder, string metricName, List<double> values)
    {
        if (values == null || values.Count == 0)
        {
            builder.AppendLine(string.Join(",", Csv(metricName), "0", "", "", "", "", "", ""));
            return;
        }

        double[] sorted = values.OrderBy(value => value).ToArray();
        double mean = sorted.Average();
        double variance = 0.0;
        if (sorted.Length > 1)
        {
            for (int i = 0; i < sorted.Length; i++)
            {
                double difference = sorted[i] - mean;
                variance += difference * difference;
            }
            variance /= sorted.Length - 1; // Sample variance.
        }

        builder.AppendLine(string.Join(",",
            Csv(metricName),
            I(sorted.Length),
            D(mean),
            D(Percentile(sorted, 0.50)),
            D(Math.Sqrt(variance)),
            D(Percentile(sorted, 0.25)),
            D(Percentile(sorted, 0.75)),
            D(Percentile(sorted, 0.90))));
    }

    private static double Percentile(double[] sortedValues, double percentile)
    {
        if (sortedValues == null || sortedValues.Length == 0)
            return double.NaN;
        if (sortedValues.Length == 1)
            return sortedValues[0];

        double position = Mathf.Clamp01((float)percentile) * (sortedValues.Length - 1);
        int lower = (int)Math.Floor(position);
        int upper = (int)Math.Ceiling(position);
        double interpolation = position - lower;
        return sortedValues[lower] + (sortedValues[upper] - sortedValues[lower]) * interpolation;
    }

    private static string SerializeSpeedProfile(float[] profile)
    {
        if (profile == null || profile.Length == 0)
            return string.Empty;

        string[] values = new string[profile.Length];
        for (int i = 0; i < profile.Length; i++)
            values[i] = F(profile[i]);
        return string.Join(";", values);
    }

    private static string SanitizeColumnName(string value)
    {
        if (string.IsNullOrEmpty(value))
            return "unnamed_joint";

        StringBuilder result = new StringBuilder(value.Length);
        foreach (char character in value)
        {
            if (char.IsLetterOrDigit(character) || character == '_')
                result.Append(character);
            else
                result.Append('_');
        }
        return result.ToString();
    }

    private static string SanitizeFileName(string value)
    {
        char[] invalid = Path.GetInvalidFileNameChars();
        StringBuilder result = new StringBuilder(value.Length);
        foreach (char character in value)
        {
            if (Array.IndexOf(invalid, character) >= 0 || char.IsWhiteSpace(character))
                result.Append('_');
            else
                result.Append(character);
        }
        return result.ToString();
    }

    private static string Csv(string value)
    {
        if (value == null)
            return string.Empty;
        return "\"" + value.Replace("\"", "\"\"") + "\"";
    }

    private static string B(bool value) => value ? "1" : "0";
    private static string I(int value) => value.ToString(CultureInfo.InvariantCulture);
    private static string F(float value) => value.ToString("R", CultureInfo.InvariantCulture);
    private static string D(double value) => value.ToString("R", CultureInfo.InvariantCulture);
}
