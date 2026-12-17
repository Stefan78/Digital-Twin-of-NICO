using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Collects end-effector positions at physics-step frequency and calculates
/// Cartesian dimensionless squared jerk and SPARC over the reaching segment only.
/// The segment ends at the first reachDistance event; stabilization is excluded.
/// </summary>
public sealed class ReachingSmoothnessEvaluator
{
    private const int SmoothnessPolynomialOrder = 5;
    private const int SparcZeroPaddingLevel = 4;
    private const int NormalizedSpeedProfileSampleCount = 101;

    private readonly int derivativeWindowSamples;
    private readonly float sparcMaxCutoffFrequencyHz;
    private readonly float sparcAmplitudeThreshold;

    private readonly List<Vector3> trajectorySamples = new List<Vector3>();
    private bool samplingActive;
    private bool reachedTarget;
    private float sampleInterval;
    private float lastSampleTime;
    private bool hasLastSampleTime;

    private ReachingSmoothnessMetrics cachedMetrics;
    private bool metricsCalculated;

    public int RawSampleCount => trajectorySamples.Count;

    public ReachingSmoothnessEvaluator(
        int derivativeWindowSamples,
        float sparcMaxCutoffFrequencyHz,
        float sparcAmplitudeThreshold)
    {
        this.derivativeWindowSamples = Mathf.Max(7, derivativeWindowSamples);
        this.sparcMaxCutoffFrequencyHz = sparcMaxCutoffFrequencyHz;
        this.sparcAmplitudeThreshold = sparcAmplitudeThreshold;
    }

    public void Begin(Vector3 initialPosition, float currentTime, float fixedDeltaTime)
    {
        trajectorySamples.Clear();
        samplingActive = true;
        reachedTarget = false;
        sampleInterval = Mathf.Max(fixedDeltaTime, 0.000001f);
        lastSampleTime = currentTime;
        hasLastSampleTime = true;

        // Begin is called by the post-reset synchronization barrier after a
        // complete physics cycle. That point is the episode's synchronized baseline
        // and is included as u=0 in every reaching metric and exported profile.
        trajectorySamples.Add(initialPosition);

        cachedMetrics = ReachingSmoothnessMetrics.Empty;
        metricsCalculated = false;
    }

    /// <summary>Call from the Agent's FixedUpdate, once per physics step.</summary>
    public void SamplePhysicsStep(Vector3 position, float currentTime, float fixedDeltaTime)
    {
        if (!samplingActive)
            return;

        if (sampleInterval <= 0f)
            sampleInterval = Mathf.Max(fixedDeltaTime, 0.000001f);

        float minimumTimeAdvance = Mathf.Max(0.000001f, sampleInterval * 0.25f);
        if (hasLastSampleTime && currentTime - lastSampleTime < minimumTimeAdvance)
            return;

        trajectorySamples.Add(position);
        lastSampleTime = currentTime;
        hasLastSampleTime = true;
    }

    public void StopSampling(bool didReachTarget, Vector3 currentPosition, float currentTime)
    {
        if (!samplingActive)
            return;

        if (didReachTarget)
        {
            float timeSinceLastSample = currentTime - lastSampleTime;
            float minimumTimeAdvance = Mathf.Max(0.000001f, sampleInterval * 0.25f);

            // Capture the reach-event pose if it belongs to a later physics tick;
            // otherwise replace the last sample to avoid a duplicate-time point.
            if (!hasLastSampleTime || timeSinceLastSample >= minimumTimeAdvance)
            {
                trajectorySamples.Add(currentPosition);
                lastSampleTime = currentTime;
                hasLastSampleTime = true;
            }
            else if (trajectorySamples.Count > 0)
            {
                trajectorySamples[trajectorySamples.Count - 1] = currentPosition;
            }

            reachedTarget = true;
        }

        samplingActive = false;
    }

    public ReachingSmoothnessMetrics CalculateMetrics()
    {
        if (metricsCalculated)
            return cachedMetrics;

        metricsCalculated = true;
        cachedMetrics = CalculateMetricsInternal();
        return cachedMetrics;
    }

    private ReachingSmoothnessMetrics CalculateMetricsInternal()
    {
        int analysisSampleCount = 0;
        float durationSeconds = 0f;
        float amplitudeMeters = 0f;

        if (!reachedTarget)
        {
            return new ReachingSmoothnessMetrics(
                false, false, 0f, 0f, trajectorySamples.Count,
                sampleInterval > 0f ? 1f / sampleInterval : 0f,
                0, 0f, 0f);
        }

        int rawSampleCount = trajectorySamples.Count;
        float sampleRateHz = sampleInterval > 0f ? 1f / sampleInterval : 0f;
        if (rawSampleCount < 7)
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] REJECTED: TooFewRawSamples. " +
                $"rawSamples={rawSampleCount}, requiredMinimum=7.");
            return new ReachingSmoothnessMetrics(
                true, false, 0f, 0f, rawSampleCount,
                sampleRateHz, 0, 0f, 0f);
        }

        int windowSize = Mathf.Max(7, derivativeWindowSamples);
        if ((windowSize & 1) == 0)
            windowSize++;
        if (windowSize > rawSampleCount)
        {
            windowSize = rawSampleCount;
            if ((windowSize & 1) == 0)
                windowSize--;
        }
        if (windowSize < 7)
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] REJECTED: InvalidDerivativeWindow. " +
                $"rawSamples={rawSampleCount}, effectiveWindow={windowSize}.");
            return new ReachingSmoothnessMetrics(
                true, false, 0f, 0f, rawSampleCount,
                sampleRateHz, 0, 0f, 0f);
        }

        float dt = Mathf.Max(sampleInterval, 0.000001f);
        Vector3[] smoothedPositions = new Vector3[rawSampleCount];
        Vector3[] velocities = new Vector3[rawSampleCount];
        Vector3[] jerks = new Vector3[rawSampleCount];
        float[] speeds = new float[rawSampleCount];

        // Local fifth-order polynomial fit over a centred odd window.
        // This is a Savitzky-Golay-style position/derivative estimator.
        for (int i = 0; i < rawSampleCount; i++)
        {
            if (!TryEstimatePositionVelocityAndJerk(
                trajectorySamples,
                i,
                windowSize,
                dt,
                out smoothedPositions[i],
                out velocities[i],
                out jerks[i]))
            {
                Debug.LogWarning(
                    $"[SmoothnessDiagnostic] REJECTED: DerivativeEstimationFailed. " +
                    $"failedAtSample={i}, rawSamples={rawSampleCount}, " +
                    $"windowSize={windowSize}, dt={dt:F6}s.");
                return new ReachingSmoothnessMetrics(
                    true, false, 0f, 0f, rawSampleCount,
                    1f / dt, 0, 0f, 0f);
            }

            speeds[i] = velocities[i].magnitude;
        }

        float peakSpeedAllSamples = 0f;
        for (int i = 0; i < speeds.Length; i++)
            peakSpeedAllSamples = Mathf.Max(peakSpeedAllSamples, speeds[i]);

        if (peakSpeedAllSamples <= 0.000001f)
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] REJECTED: PeakSpeedTooLow. " +
                $"rawSamples={rawSampleCount}, peakSpeed={peakSpeedAllSamples:E6} m/s, dt={dt:F6}s.");
            return new ReachingSmoothnessMetrics(
                true, false, 0f, 0f, rawSampleCount,
                1f / dt, 0, 0f, 0f);
        }

        // All reaching metrics use the complete interval from the first
        // synchronized post-reset sample to the FIRST distance-threshold crossing.
        // There is deliberately no movement-onset crop or settling wait: such a
        // crop changes the temporal origin and biases jerk/speed-profile comparisons.
        int startIndex = 0;
        int endIndex = rawSampleCount - 1;
        int segmentSampleCount = rawSampleCount;

        // The polynomial derivative estimate needs a complete local window.
        if (segmentSampleCount < windowSize || segmentSampleCount < 9)
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] REJECTED: FullStartToReachSegmentTooShort. " +
                $"rawSamples={rawSampleCount}, effectiveWindow={windowSize}, " +
                $"requiredAtLeast={Mathf.Max(windowSize, 9)}.");
            return new ReachingSmoothnessMetrics(
                true, false, 0f, 0f, rawSampleCount,
                1f / dt, segmentSampleCount, 0f, 0f);
        }

        float duration = (endIndex - startIndex) * dt;
        float amplitude = Vector3.Distance(
            smoothedPositions[startIndex], smoothedPositions[endIndex]);
        analysisSampleCount = segmentSampleCount;
        durationSeconds = duration;
        amplitudeMeters = amplitude;

        if (duration <= 0.000001f)
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] REJECTED: MovementDurationTooSmall. " +
                $"duration={duration:F8}s, analysisSamples={segmentSampleCount}.");
            return new ReachingSmoothnessMetrics(
                true, false, 0f, 0f, rawSampleCount,
                1f / dt, segmentSampleCount, duration, amplitude);
        }

        float[] segmentSpeeds = new float[segmentSampleCount];
        Array.Copy(speeds, startIndex, segmentSpeeds, 0, segmentSampleCount);

        // 1. Path length ratio over the complete episode-start-to-first-reach interval.
        // The synchronized reset pose is index 0; the first distance-threshold
        // crossing is the final sample. No post-reach settling samples are included.
        double actualPathLength = 0.0;
        for (int i = startIndex + 1; i <= endIndex; i++)
            actualPathLength += Vector3.Distance(smoothedPositions[i - 1], smoothedPositions[i]);

        float actualPathLengthMeters = (float)actualPathLength;
        float pathLengthRatio = 0f;
        bool pathLengthRatioValid = false;
        if (amplitude > 0.00001f && IsFinite(actualPathLengthMeters) && actualPathLengthMeters > 0f)
        {
            pathLengthRatio = Mathf.Max(1f, actualPathLengthMeters / amplitude);
            pathLengthRatioValid = IsFinite(pathLengthRatio);
        }

        // 2. Peak-to-mean speed ratio over the complete start-to-first-reach profile.
        double speedSum = 0.0;
        float peakSegmentSpeed = 0f;
        for (int i = 0; i < segmentSpeeds.Length; i++)
        {
            speedSum += segmentSpeeds[i];
            peakSegmentSpeed = Mathf.Max(peakSegmentSpeed, segmentSpeeds[i]);
        }

        float meanSegmentSpeed = segmentSpeeds.Length > 0
            ? (float)(speedSum / segmentSpeeds.Length)
            : 0f;
        float peakToMeanSpeedRatio = 0f;
        bool peakToMeanSpeedRatioValid = false;
        if (meanSegmentSpeed > 0.000001f && IsFinite(peakSegmentSpeed) && IsFinite(meanSegmentSpeed))
        {
            peakToMeanSpeedRatio = peakSegmentSpeed / meanSegmentSpeed;
            peakToMeanSpeedRatioValid = IsFinite(peakToMeanSpeedRatio);
        }

        // 3. Speed-profile shape is aligned from the first synchronized post-reset
        // sample (u=0) through first reachDistance crossing (u=1). Post-reach
        // stabilization is excluded. The initial speed is anchored at zero because
        // the controller reset explicitly zeroes joint velocity; final speed is
        // retained as measured (the distance event does not imply a stop).
        float[] episodeStartToReachSpeeds = (float[])speeds.Clone();
        if (episodeStartToReachSpeeds.Length > 0)
            episodeStartToReachSpeeds[0] = 0f;

        bool speedProfileShapeValid = TryCalculateMinimumJerkSpeedProfileError(
            episodeStartToReachSpeeds,
            out float[] normalizedSpeedProfile,
            out float minimumJerkProfileRmse,
            out float minimumJerkProfileCorrelation,
            out bool minimumJerkProfileCorrelationValid);

        bool gaussianSpeedProfileSimilarityValid = TryCalculateGaussianSimilarity(
            normalizedSpeedProfile,
            out float gaussianSpeedProfileSimilarity,
            out float gaussianFitCenterNormalizedTime,
            out float gaussianFitSigmaNormalizedTime,
            out float gaussianSpeedProfileRmse);

        // 4. Cartesian dimensionless squared jerk is integrated over the SAME
        // complete start-to-first-reach interval as the speed-profile comparison.
        bool jerkValid = false;
        float dimensionlessSquaredJerk = 0f;
        if (amplitude > 0.00001f)
        {
            double integratedSquaredJerk = 0.0;
            for (int i = startIndex; i < endIndex; i++)
            {
                double jerkSquaredA = jerks[i].sqrMagnitude;
                double jerkSquaredB = jerks[i + 1].sqrMagnitude;
                integratedSquaredJerk += 0.5 * (jerkSquaredA + jerkSquaredB) * dt;
            }

            double dimensionlessJerk = Math.Pow(duration, 5.0) * integratedSquaredJerk /
                                       ((double)amplitude * amplitude);
            if (IsFinite(dimensionlessJerk) && dimensionlessJerk >= 0.0)
            {
                dimensionlessSquaredJerk = (float)dimensionlessJerk;
                jerkValid = IsFinite(dimensionlessSquaredJerk);
            }
        }
        else
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] Jerk/path ratio invalid: endpoint amplitude too small " +
                $"({amplitude:F8} m), while speed-profile metrics may still be valid.");
        }

        // 5. SPARC is calculated independently on the same full reaching speed profile.
        bool sparcValid = TryCalculateSparc(segmentSpeeds, sampleRateHz, out float sparcResult);
        float sparc = sparcValid ? sparcResult : 0f;

        if (!jerkValid)
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] Jerk calculation returned an invalid value. " +
                $"duration={duration:F4}s, amplitude={amplitude:F5}m, " +
                $"analysisSamples={segmentSampleCount}.");
        }

        if (!sparcValid)
        {
            Debug.LogWarning(
                $"[SmoothnessDiagnostic] SPARC calculation failed. " +
                $"segmentSamples={segmentSampleCount}, sampleRate={sampleRateHz:F2}Hz, " +
                $"cutoff={sparcMaxCutoffFrequencyHz:F2}Hz, amplitudeThreshold={sparcAmplitudeThreshold:F3}.");
        }

        return new ReachingSmoothnessMetrics(
            reachedTarget,
            jerkValid,
            dimensionlessSquaredJerk,
            sparc,
            rawSampleCount,
            sampleRateHz,
            analysisSampleCount,
            durationSeconds,
            amplitudeMeters,
            sparcValid,
            pathLengthRatioValid,
            pathLengthRatio,
            actualPathLengthMeters,
            amplitude,
            peakToMeanSpeedRatioValid,
            peakToMeanSpeedRatio,
            peakSegmentSpeed,
            meanSegmentSpeed,
            speedProfileShapeValid,
            minimumJerkProfileRmse,
            minimumJerkProfileCorrelation,
            minimumJerkProfileCorrelationValid,
            normalizedSpeedProfile,
            gaussianSpeedProfileSimilarityValid,
            gaussianSpeedProfileSimilarity,
            gaussianFitCenterNormalizedTime,
            gaussianFitSigmaNormalizedTime,
            gaussianSpeedProfileRmse);
    }

    /// <summary>
    /// Fits a unit-peak Gaussian bell curve to the normalized 0..1 speed profile.
    /// The fit searches centre (0.25..0.75, 0.01 increments) and sigma
    /// (0.06..0.35, 0.01 increments), preventing an almost-flat Gaussian from
    /// being selected as a substitute for a bell-shaped speed profile. Similarity
    /// is 1-RMSE, bounded to [0,1], with 1 representing an exact Gaussian profile.
    /// This is a shape-fit score, not a probability or a statistical confidence.
    /// </summary>
    private static bool TryCalculateGaussianSimilarity(
        float[] normalizedProfile,
        out float similarity,
        out float bestCenter,
        out float bestSigma,
        out float bestRmse)
    {
        similarity = 0f;
        bestCenter = 0f;
        bestSigma = 0f;
        bestRmse = 0f;

        if (normalizedProfile == null || normalizedProfile.Length < 9)
            return false;

        float profilePeak = 0f;
        for (int i = 0; i < normalizedProfile.Length; i++)
        {
            if (!IsFinite(normalizedProfile[i]))
                return false;
            profilePeak = Mathf.Max(profilePeak, normalizedProfile[i]);
        }
        if (profilePeak <= 0.000001f)
            return false;

        double bestSquaredError = double.PositiveInfinity;
        int count = normalizedProfile.Length;
        for (int centerIndex = 0; centerIndex <= 50; centerIndex++)
        {
            float center = 0.25f + centerIndex * 0.01f;
            for (int sigmaIndex = 0; sigmaIndex <= 29; sigmaIndex++)
            {
                float sigma = 0.06f + sigmaIndex * 0.01f;
                double squaredError = 0.0;
                for (int i = 0; i < count; i++)
                {
                    float t = i / (float)(count - 1);
                    float z = (t - center) / sigma;
                    float gaussian = Mathf.Exp(-0.5f * z * z);
                    float difference = Mathf.Clamp01(normalizedProfile[i] / profilePeak) - gaussian;
                    squaredError += difference * difference;
                }

                if (squaredError < bestSquaredError)
                {
                    bestSquaredError = squaredError;
                    bestCenter = center;
                    bestSigma = sigma;
                }
            }
        }

        bestRmse = (float)Math.Sqrt(bestSquaredError / count);
        if (!IsFinite(bestRmse))
            return false;

        similarity = Mathf.Clamp01(1f - bestRmse);
        return IsFinite(similarity);
    }

    private static bool TryCalculateMinimumJerkSpeedProfileError(
        float[] inputSpeeds,
        out float[] normalizedProfile,
        out float rmse,
        out float correlation,
        out bool correlationValid)
    {
        normalizedProfile = new float[0];
        rmse = 0f;
        correlation = 0f;
        correlationValid = false;

        if (inputSpeeds == null || inputSpeeds.Length < 9)
            return false;

        float peak = 0f;
        for (int i = 0; i < inputSpeeds.Length; i++)
            peak = Mathf.Max(peak, inputSpeeds[i]);
        if (!IsFinite(peak) || peak <= 0.000001f)
            return false;

        normalizedProfile = new float[NormalizedSpeedProfileSampleCount];
        double observedMean = 0.0;
        double referenceMean = 0.0;
        double squaredErrorSum = 0.0;

        for (int sample = 0; sample < NormalizedSpeedProfileSampleCount; sample++)
        {
            float normalizedTime = sample / (float)(NormalizedSpeedProfileSampleCount - 1);
            float sourcePosition = normalizedTime * (inputSpeeds.Length - 1);
            int lower = Mathf.Clamp(Mathf.FloorToInt(sourcePosition), 0, inputSpeeds.Length - 1);
            int upper = Mathf.Min(lower + 1, inputSpeeds.Length - 1);
            float fraction = sourcePosition - lower;
            float interpolatedSpeed = Mathf.Lerp(inputSpeeds[lower], inputSpeeds[upper], fraction);
            float normalizedSpeed = Mathf.Clamp01(interpolatedSpeed / peak);
            normalizedProfile[sample] = normalizedSpeed;

            double referenceSpeed = 16.0 * normalizedTime * normalizedTime *
                                    (1.0 - normalizedTime) * (1.0 - normalizedTime);
            observedMean += normalizedSpeed;
            referenceMean += referenceSpeed;
            double difference = normalizedSpeed - referenceSpeed;
            squaredErrorSum += difference * difference;
        }

        int count = NormalizedSpeedProfileSampleCount;
        observedMean /= count;
        referenceMean /= count;
        rmse = (float)Math.Sqrt(squaredErrorSum / count);

        double covariance = 0.0;
        double observedVariance = 0.0;
        double referenceVariance = 0.0;
        for (int sample = 0; sample < count; sample++)
        {
            float normalizedTime = sample / (float)(count - 1);
            double referenceSpeed = 16.0 * normalizedTime * normalizedTime *
                                    (1.0 - normalizedTime) * (1.0 - normalizedTime);
            double observedDifference = normalizedProfile[sample] - observedMean;
            double referenceDifference = referenceSpeed - referenceMean;
            covariance += observedDifference * referenceDifference;
            observedVariance += observedDifference * observedDifference;
            referenceVariance += referenceDifference * referenceDifference;
        }

        correlationValid = observedVariance > 1e-12 && referenceVariance > 1e-12;
        if (correlationValid)
            correlation = (float)(covariance / Math.Sqrt(observedVariance * referenceVariance));

        return IsFinite(rmse) && IsFinite(normalizedProfile[0]) &&
               (correlationValid ? IsFinite(correlation) : true);
    }

    private bool TryEstimatePositionVelocityAndJerk(
        List<Vector3> positions,
        int centreIndex,
        int windowSize,
        float dt,
        out Vector3 smoothedPosition,
        out Vector3 velocity,
        out Vector3 jerk)
    {
        smoothedPosition = Vector3.zero;
        velocity = Vector3.zero;
        jerk = Vector3.zero;

        int polynomialSize = SmoothnessPolynomialOrder + 1;
        int halfWindow = (windowSize - 1) / 2;
        int firstIndex = Mathf.Clamp(
            centreIndex - halfWindow,
            0,
            positions.Count - windowSize);

        double[,] normalMatrix = new double[polynomialSize, polynomialSize];
        double[] rhsX = new double[polynomialSize];
        double[] rhsY = new double[polynomialSize];
        double[] rhsZ = new double[polynomialSize];

        for (int sample = firstIndex; sample < firstIndex + windowSize; sample++)
        {
            // Scale sample coordinates to keep the least-squares system well-conditioned.
            double normalizedTime = (sample - centreIndex) / (double)halfWindow;
            double[] basis = new double[polynomialSize];
            basis[0] = 1.0;
            for (int power = 1; power < polynomialSize; power++)
                basis[power] = basis[power - 1] * normalizedTime;

            Vector3 position = positions[sample];
            for (int row = 0; row < polynomialSize; row++)
            {
                rhsX[row] += basis[row] * position.x;
                rhsY[row] += basis[row] * position.y;
                rhsZ[row] += basis[row] * position.z;

                for (int column = 0; column < polynomialSize; column++)
                    normalMatrix[row, column] += basis[row] * basis[column];
            }
        }

        if (!TrySolveLinearSystem(normalMatrix, rhsX, out double[] coefficientsX) ||
            !TrySolveLinearSystem(normalMatrix, rhsY, out double[] coefficientsY) ||
            !TrySolveLinearSystem(normalMatrix, rhsZ, out double[] coefficientsZ))
        {
            return false;
        }

        double timeScale = halfWindow * (double)dt;
        if (timeScale <= 0.0000001)
            return false;

        double firstDerivativeScale = 1.0 / timeScale;
        double thirdDerivativeScale = 6.0 / Math.Pow(timeScale, 3.0);

        smoothedPosition = new Vector3(
            (float)coefficientsX[0],
            (float)coefficientsY[0],
            (float)coefficientsZ[0]);

        velocity = new Vector3(
            (float)(coefficientsX[1] * firstDerivativeScale),
            (float)(coefficientsY[1] * firstDerivativeScale),
            (float)(coefficientsZ[1] * firstDerivativeScale));

        jerk = new Vector3(
            (float)(coefficientsX[3] * thirdDerivativeScale),
            (float)(coefficientsY[3] * thirdDerivativeScale),
            (float)(coefficientsZ[3] * thirdDerivativeScale));

        return IsFinite(smoothedPosition) && IsFinite(velocity) && IsFinite(jerk);
    }

    private static bool TrySolveLinearSystem(
        double[,] matrix,
        double[] rightHandSide,
        out double[] solution)
    {
        int size = rightHandSide.Length;
        solution = new double[size];
        double[,] augmented = new double[size, size + 1];

        for (int row = 0; row < size; row++)
        {
            for (int column = 0; column < size; column++)
                augmented[row, column] = matrix[row, column];
            augmented[row, size] = rightHandSide[row];
        }

        // Gaussian elimination with partial pivoting.
        for (int pivot = 0; pivot < size; pivot++)
        {
            int bestRow = pivot;
            double bestMagnitude = Math.Abs(augmented[pivot, pivot]);
            for (int row = pivot + 1; row < size; row++)
            {
                double magnitude = Math.Abs(augmented[row, pivot]);
                if (magnitude > bestMagnitude)
                {
                    bestMagnitude = magnitude;
                    bestRow = row;
                }
            }

            if (bestMagnitude < 1e-12)
                return false;

            if (bestRow != pivot)
            {
                for (int column = pivot; column <= size; column++)
                {
                    double temporary = augmented[pivot, column];
                    augmented[pivot, column] = augmented[bestRow, column];
                    augmented[bestRow, column] = temporary;
                }
            }

            double pivotValue = augmented[pivot, pivot];
            for (int column = pivot; column <= size; column++)
                augmented[pivot, column] /= pivotValue;

            for (int row = 0; row < size; row++)
            {
                if (row == pivot)
                    continue;

                double factor = augmented[row, pivot];
                for (int column = pivot; column <= size; column++)
                    augmented[row, column] -= factor * augmented[pivot, column];
            }
        }

        for (int row = 0; row < size; row++)
        {
            solution[row] = augmented[row, size];
            if (!IsFinite(solution[row]))
                return false;
        }

        return true;
    }

    private bool TryCalculateSparc(float[] speedProfile, float sampleRateHz, out float sparcValue)
    {
        sparcValue = 0f;
        if (speedProfile == null || speedProfile.Length < 5 || sampleRateHz <= 0f)
            return false;

        int fftSize = 1;
        while (fftSize < speedProfile.Length)
            fftSize <<= 1;
        fftSize <<= SparcZeroPaddingLevel;

        // Guard against excessive allocation for unusually long trajectories.
        if (fftSize > (1 << 20))
            return false;

        double[] real = new double[fftSize];
        double[] imaginary = new double[fftSize];
        for (int i = 0; i < speedProfile.Length; i++)
            real[i] = speedProfile[i]; // Remaining values are zero-padding.

        ComputeRadixTwoFft(real, imaginary);

        int positiveFrequencyBinCount = fftSize / 2;
        double dcMagnitude = Math.Sqrt(real[0] * real[0] + imaginary[0] * imaginary[0]);
        if (dcMagnitude <= 1e-12)
            return false;

        double effectiveMaximumFrequency = Math.Min(
            Math.Max(0.1, sparcMaxCutoffFrequencyHz),
            sampleRateHz * 0.5);
        int maximumBin = Math.Min(
            positiveFrequencyBinCount,
            (int)Math.Floor(effectiveMaximumFrequency * fftSize / sampleRateHz));
        if (maximumBin < 2)
            return false;

        double[] normalizedMagnitude = new double[maximumBin + 1];
        for (int bin = 0; bin <= maximumBin; bin++)
        {
            double magnitude = Math.Sqrt(
                real[bin] * real[bin] + imaginary[bin] * imaginary[bin]);
            normalizedMagnitude[bin] = magnitude / dcMagnitude;
        }

        // Adaptive cutoff: last frequency bin up to fc whose normalized amplitude
        // reaches the specified threshold.
        double threshold = Math.Max(0.001, Math.Min(0.5, sparcAmplitudeThreshold));
        int cutoffBin = -1;
        for (int bin = 1; bin <= maximumBin; bin++)
        {
            if (normalizedMagnitude[bin] >= threshold)
                cutoffBin = bin;
        }

        if (cutoffBin < 1)
            return false;

        double normalizedFrequencyStep = 1.0 / cutoffBin;
        double arcLength = 0.0;
        for (int bin = 1; bin <= cutoffBin; bin++)
        {
            double magnitudeDifference =
                normalizedMagnitude[bin] - normalizedMagnitude[bin - 1];
            arcLength += Math.Sqrt(
                normalizedFrequencyStep * normalizedFrequencyStep +
                magnitudeDifference * magnitudeDifference);
        }

        double result = -arcLength;
        if (!IsFinite(result))
            return false;

        sparcValue = (float)result;
        return IsFinite(sparcValue);
    }

    private static void ComputeRadixTwoFft(double[] real, double[] imaginary)
    {
        int length = real.Length;
        if (length == 0 || (length & (length - 1)) != 0)
            throw new ArgumentException("FFT input length must be a non-zero power of two.");

        // Bit-reversal permutation.
        int j = 0;
        for (int i = 1; i < length; i++)
        {
            int bit = length >> 1;
            while ((j & bit) != 0)
            {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;

            if (i < j)
            {
                double temporaryReal = real[i];
                real[i] = real[j];
                real[j] = temporaryReal;

                double temporaryImaginary = imaginary[i];
                imaginary[i] = imaginary[j];
                imaginary[j] = temporaryImaginary;
            }
        }

        // Iterative Cooley-Tukey radix-2 FFT.
        for (int blockLength = 2; blockLength <= length; blockLength <<= 1)
        {
            double angle = -2.0 * Math.PI / blockLength;
            double stepReal = Math.Cos(angle);
            double stepImaginary = Math.Sin(angle);
            int halfBlock = blockLength >> 1;

            for (int blockStart = 0; blockStart < length; blockStart += blockLength)
            {
                double twiddleReal = 1.0;
                double twiddleImaginary = 0.0;

                for (int offset = 0; offset < halfBlock; offset++)
                {
                    int evenIndex = blockStart + offset;
                    int oddIndex = evenIndex + halfBlock;

                    double oddReal =
                        real[oddIndex] * twiddleReal - imaginary[oddIndex] * twiddleImaginary;
                    double oddImaginary =
                        real[oddIndex] * twiddleImaginary + imaginary[oddIndex] * twiddleReal;

                    double evenReal = real[evenIndex];
                    double evenImaginary = imaginary[evenIndex];

                    real[evenIndex] = evenReal + oddReal;
                    imaginary[evenIndex] = evenImaginary + oddImaginary;
                    real[oddIndex] = evenReal - oddReal;
                    imaginary[oddIndex] = evenImaginary - oddImaginary;

                    double nextTwiddleReal =
                        twiddleReal * stepReal - twiddleImaginary * stepImaginary;
                    double nextTwiddleImaginary =
                        twiddleReal * stepImaginary + twiddleImaginary * stepReal;
                    twiddleReal = nextTwiddleReal;
                    twiddleImaginary = nextTwiddleImaginary;
                }
            }

            if (blockLength == length)
                break; // Prevent integer overflow in the loop increment.
        }
    }

    private static bool IsFinite(double value)
    {
        return !double.IsNaN(value) && !double.IsInfinity(value);
    }

    private static bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }

    private static bool IsFinite(Vector3 value)
    {
        return IsFinite(value.x) && IsFinite(value.y) && IsFinite(value.z);
    }
}

public struct ReachingSmoothnessMetrics
{
    public bool ReachedTarget { get; }
    public bool DimensionlessJerkValid { get; }
    public float CartesianDimensionlessSquaredJerk { get; }
    public float Sparc { get; }
    public bool SparcValid { get; }
    public int RawSampleCount { get; }
    public float SamplingFrequencyHz { get; }
    public int AnalysisSampleCount { get; }
    public float DurationSeconds { get; }
    public float AmplitudeMeters { get; }

    public bool PathLengthRatioValid { get; }
    public float PathLengthRatio { get; }
    public float ActualPathLengthMeters { get; }
    public float StraightLineDistanceMeters { get; }

    public bool PeakToMeanSpeedRatioValid { get; }
    public float PeakToMeanSpeedRatio { get; }
    public float PeakSpeedMetersPerSecond { get; }
    public float MeanSpeedMetersPerSecond { get; }

    public bool SpeedProfileShapeValid { get; }
    public float MinimumJerkSpeedProfileRmse { get; }
    public float MinimumJerkSpeedProfileCorrelation { get; }
    public bool MinimumJerkSpeedProfileCorrelationValid { get; }
    public bool GaussianSpeedProfileSimilarityValid { get; }
    public float GaussianSpeedProfileSimilarity01 { get; }
    public float GaussianFitCenterNormalizedTime { get; }
    public float GaussianFitSigmaNormalizedTime { get; }
    public float GaussianSpeedProfileRMSE { get; }
    /// <summary>101 samples from synchronized episode start (0) to first reach event (1), normalized by peak speed.</summary>
    public float[] NormalizedSpeedProfile { get; }

    public static ReachingSmoothnessMetrics Empty => new ReachingSmoothnessMetrics(
        false, false, 0f, 0f, 0, 0f, 0, 0f, 0f);

    public ReachingSmoothnessMetrics(
        bool reachedTarget,
        bool dimensionlessJerkValid,
        float dimensionlessSquaredJerk,
        float sparc,
        int rawSampleCount,
        float samplingFrequencyHz,
        int analysisSampleCount,
        float durationSeconds,
        float amplitudeMeters,
        bool sparcValid = false,
        bool pathLengthRatioValid = false,
        float pathLengthRatio = 0f,
        float actualPathLengthMeters = 0f,
        float straightLineDistanceMeters = 0f,
        bool peakToMeanSpeedRatioValid = false,
        float peakToMeanSpeedRatio = 0f,
        float peakSpeedMetersPerSecond = 0f,
        float meanSpeedMetersPerSecond = 0f,
        bool speedProfileShapeValid = false,
        float minimumJerkSpeedProfileRmse = 0f,
        float minimumJerkSpeedProfileCorrelation = 0f,
        bool minimumJerkSpeedProfileCorrelationValid = false,
        float[] normalizedSpeedProfile = null,
        bool gaussianSpeedProfileSimilarityValid = false,
        float gaussianSpeedProfileSimilarity01 = 0f,
        float gaussianFitCenterNormalizedTime = 0f,
        float gaussianFitSigmaNormalizedTime = 0f,
        float gaussianSpeedProfileRmse = 0f)
    {
        ReachedTarget = reachedTarget;
        DimensionlessJerkValid = dimensionlessJerkValid;
        CartesianDimensionlessSquaredJerk = dimensionlessSquaredJerk;
        Sparc = sparc;
        SparcValid = sparcValid;
        RawSampleCount = rawSampleCount;
        SamplingFrequencyHz = samplingFrequencyHz;
        AnalysisSampleCount = analysisSampleCount;
        DurationSeconds = durationSeconds;
        AmplitudeMeters = amplitudeMeters;

        PathLengthRatioValid = pathLengthRatioValid;
        PathLengthRatio = pathLengthRatio;
        ActualPathLengthMeters = actualPathLengthMeters;
        StraightLineDistanceMeters = straightLineDistanceMeters;

        PeakToMeanSpeedRatioValid = peakToMeanSpeedRatioValid;
        PeakToMeanSpeedRatio = peakToMeanSpeedRatio;
        PeakSpeedMetersPerSecond = peakSpeedMetersPerSecond;
        MeanSpeedMetersPerSecond = meanSpeedMetersPerSecond;

        SpeedProfileShapeValid = speedProfileShapeValid;
        MinimumJerkSpeedProfileRmse = minimumJerkSpeedProfileRmse;
        MinimumJerkSpeedProfileCorrelation = minimumJerkSpeedProfileCorrelation;
        MinimumJerkSpeedProfileCorrelationValid = minimumJerkSpeedProfileCorrelationValid;
        GaussianSpeedProfileSimilarityValid = gaussianSpeedProfileSimilarityValid;
        GaussianSpeedProfileSimilarity01 = gaussianSpeedProfileSimilarity01;
        GaussianFitCenterNormalizedTime = gaussianFitCenterNormalizedTime;
        GaussianFitSigmaNormalizedTime = gaussianFitSigmaNormalizedTime;
        GaussianSpeedProfileRMSE = gaussianSpeedProfileRmse;
        NormalizedSpeedProfile = normalizedSpeedProfile ?? new float[0];
    }
}
