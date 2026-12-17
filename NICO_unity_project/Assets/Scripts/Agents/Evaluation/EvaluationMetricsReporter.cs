using Unity.MLAgents;

/// <summary>
/// Centralizes TensorBoard/ML-Agents statistics reporting. Metrics are reported
/// once per episode and never contribute to AddReward().
/// </summary>
public static class EvaluationMetricsReporter
{
    public static void ReportEpisode(
        StableHoldMetrics stableHold,
        ReachingSmoothnessMetrics smoothness,
        bool terminalProximityAtEpisodeEnd,
        float averagePhysicsSamplesPerAgentDecision)
    {
        StatsRecorder recorder = Academy.Instance.StatsRecorder;

        // Reaching smoothness availability diagnostics. The smoothness values
        // themselves are only submitted when their calculations are valid.
        recorder.Add(
            "Smoothness/ReachSegmentReached",
            smoothness.ReachedTarget ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add(
            "Smoothness/CartesianDimensionlessJerkValid",
            smoothness.DimensionlessJerkValid ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add(
            "Smoothness/SPARCValid",
            smoothness.SparcValid ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add(
            "Smoothness/ReachTrajectorySampleCount",
            smoothness.RawSampleCount,
            StatAggregationMethod.Average);

        if (smoothness.SamplingFrequencyHz > 0f)
        {
            recorder.Add(
                "Smoothness/PhysicsSamplingFrequencyHz",
                smoothness.SamplingFrequencyHz,
                StatAggregationMethod.Average);
        }

        if (smoothness.DimensionlessJerkValid)
        {
            recorder.Add(
                "Smoothness/CartesianDimensionlessSquaredJerk",
                smoothness.CartesianDimensionlessSquaredJerk,
                StatAggregationMethod.Average);
        }

        if (smoothness.SparcValid)
        {
            recorder.Add(
                "Smoothness/SPARC",
                smoothness.Sparc,
                StatAggregationMethod.Average);
        }

        // Geometric path efficiency. Ratio = smoothed Cartesian path length /
        // straight-line endpoint displacement; 1 is the geometric lower bound.
        recorder.Add(
            "Trajectory/PathLengthRatioValid",
            smoothness.PathLengthRatioValid ? 1f : 0f,
            StatAggregationMethod.Average);
        if (smoothness.PathLengthRatioValid)
        {
            recorder.Add("Trajectory/PathLengthRatio", smoothness.PathLengthRatio, StatAggregationMethod.Average);
            recorder.Add("Trajectory/ActualPathLengthMeters", smoothness.ActualPathLengthMeters, StatAggregationMethod.Average);
            recorder.Add("Trajectory/StraightLineDistanceMeters", smoothness.StraightLineDistanceMeters, StatAggregationMethod.Average);
        }

        // Peak-to-mean speed ratio: dimensionless, >= 1; a larger value means
        // the speed profile has a higher peak relative to its time-average.
        recorder.Add(
            "Trajectory/PeakToMeanSpeedRatioValid",
            smoothness.PeakToMeanSpeedRatioValid ? 1f : 0f,
            StatAggregationMethod.Average);
        if (smoothness.PeakToMeanSpeedRatioValid)
        {
            recorder.Add("Trajectory/PeakToMeanSpeedRatio", smoothness.PeakToMeanSpeedRatio, StatAggregationMethod.Average);
            recorder.Add("Trajectory/PeakSpeedMetersPerSecond", smoothness.PeakSpeedMetersPerSecond, StatAggregationMethod.Average);
            recorder.Add("Trajectory/MeanSpeedMetersPerSecond", smoothness.MeanSpeedMetersPerSecond, StatAggregationMethod.Average);
        }

        // Speed profile comparison against the normalized minimum-jerk reference
        // v_ref(u) = 16*u^2*(1-u)^2. RMSE is 0 for an exact match; lower is closer.
        recorder.Add(
            "SpeedProfile/MinimumJerkReferenceValid",
            smoothness.SpeedProfileShapeValid ? 1f : 0f,
            StatAggregationMethod.Average);
        if (smoothness.SpeedProfileShapeValid)
        {
            recorder.Add(
                "SpeedProfile/MinimumJerkReferenceRMSE",
                smoothness.MinimumJerkSpeedProfileRmse,
                StatAggregationMethod.Average);
        }

        recorder.Add(
            "SpeedProfile/GaussianSimilarityValid",
            smoothness.GaussianSpeedProfileSimilarityValid ? 1f : 0f,
            StatAggregationMethod.Average);
        if (smoothness.GaussianSpeedProfileSimilarityValid)
        {
            recorder.Add(
                "SpeedProfile/GaussianSimilarity_0to1",
                smoothness.GaussianSpeedProfileSimilarity01,
                StatAggregationMethod.Average);
            recorder.Add(
                "SpeedProfile/GaussianFitCenterNormalizedTime",
                smoothness.GaussianFitCenterNormalizedTime,
                StatAggregationMethod.Average);
            recorder.Add(
                "SpeedProfile/GaussianFitSigmaNormalizedTime",
                smoothness.GaussianFitSigmaNormalizedTime,
                StatAggregationMethod.Average);
        }

        recorder.Add(
            "SpeedProfile/MinimumJerkReferenceCorrelationValid",
            smoothness.MinimumJerkSpeedProfileCorrelationValid ? 1f : 0f,
            StatAggregationMethod.Average);
        if (smoothness.MinimumJerkSpeedProfileCorrelationValid)
        {
            recorder.Add(
                "SpeedProfile/MinimumJerkReferenceCorrelation",
                smoothness.MinimumJerkSpeedProfileCorrelation,
                StatAggregationMethod.Average);
        }

        if (smoothness.DimensionlessJerkValid || smoothness.SparcValid || smoothness.PathLengthRatioValid || smoothness.PeakToMeanSpeedRatioValid || smoothness.SpeedProfileShapeValid)
        {
            recorder.Add(
                "Smoothness/ReachTrajectoryDurationSeconds",
                smoothness.DurationSeconds,
                StatAggregationMethod.Average);
            recorder.Add(
                "Smoothness/ReachTrajectoryAmplitudeMeters",
                smoothness.AmplitudeMeters,
                StatAggregationMethod.Average);
            recorder.Add(
                "Smoothness/ReachTrajectoryAnalysisSampleCount",
                smoothness.AnalysisSampleCount,
                StatAggregationMethod.Average);
        }

        // One 0/1 value per episode; Average produces the stable-hold success rate.
        recorder.Add(
            "Evaluation/FirstReachEventRate",
            smoothness.ReachedTarget ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add(
            "Evaluation/TerminalProximityAtEpisodeEndRate",
            terminalProximityAtEpisodeEnd ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add(
            "Evaluation/StableHoldSuccessRate",
            stableHold.Success ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add(
            "Evaluation/StableHoldVelocityConditionEnabled",
            stableHold.VelocityConditionEnabled ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add(
            "Evaluation/StableHoldAccelerationConditionEnabled",
            stableHold.AccelerationConditionEnabled ? 1f : 0f,
            StatAggregationMethod.Average);
        recorder.Add("Evaluation/StableHoldPositionToleranceM",
            stableHold.PositionToleranceMeters, StatAggregationMethod.Average);
        recorder.Add("Evaluation/StableHoldVelocityToleranceMPerS",
            stableHold.VelocityToleranceMetersPerSecond, StatAggregationMethod.Average);
        recorder.Add("Evaluation/StableHoldAccelerationToleranceMPerS2",
            stableHold.AccelerationToleranceMetersPerSecondSquared, StatAggregationMethod.Average);
        recorder.Add("Evaluation/StableHoldRequiredPhysicsSteps",
            stableHold.RequiredPhysicsSteps, StatAggregationMethod.Average);

        if (stableHold.Success)
        {
            recorder.Add(
                "Evaluation/StableHoldCompletionPhysicsStep",
                stableHold.CompletionPhysicsStep,
                StatAggregationMethod.Average);
            if (!float.IsNaN(stableHold.SuccessfulSequenceMaximumSpeedMetersPerSecond) &&
                !float.IsInfinity(stableHold.SuccessfulSequenceMaximumSpeedMetersPerSecond))
                recorder.Add("Evaluation/StableSequenceMaximumRelativeSpeedMPerS",
                    stableHold.SuccessfulSequenceMaximumSpeedMetersPerSecond, StatAggregationMethod.Average);
            if (!float.IsNaN(stableHold.SuccessfulSequenceMaximumAccelerationMetersPerSecondSquared) &&
                !float.IsInfinity(stableHold.SuccessfulSequenceMaximumAccelerationMetersPerSecondSquared))
                recorder.Add("Evaluation/StableSequenceMaximumRelativeAccelerationMPerS2",
                    stableHold.SuccessfulSequenceMaximumAccelerationMetersPerSecondSquared, StatAggregationMethod.Average);
        }

        if (averagePhysicsSamplesPerAgentDecision >= 0f &&
            !float.IsNaN(averagePhysicsSamplesPerAgentDecision) &&
            !float.IsInfinity(averagePhysicsSamplesPerAgentDecision))
        {
            recorder.Add("Timing/PhysicsSamplesPerAgentDecision", averagePhysicsSamplesPerAgentDecision,
                StatAggregationMethod.Average);
        }

        recorder.Add(
            "Evaluation/HoldDistanceSampleCount",
            stableHold.HoldDistanceSampleCount,
            StatAggregationMethod.Average);

        if (stableHold.HoldDistanceStdDevValid)
        {
            recorder.Add(
                "Evaluation/SuccessfulStableSequenceDistanceStdDev",
                stableHold.HoldDistanceStdDev,
                StatAggregationMethod.Average);
        }
    }
}
