#!/usr/bin/env python3
"""Compare per-episode CSVs produced by NicoAgentReach2 fixed evaluation mode.

In addition to scalar metrics, this reads the semicolon-delimited 101-sample
episode-start-to-first-reach speed profile and the per-decision joint-command
profile CSV. It plots run means and standard-deviation bands for every joint
on a shared phase axis: 0=start, 1=first reach, 2=end of post-reach stabilization.
Updated Unity CSVs also include per-joint physical travel and controller settings.

Usage:
    python analyze_nico_evaluation.py /path/to/NicoEvaluationResults
    python analyze_nico_evaluation.py run_a.csv run_b.csv

Requires: pandas, numpy, matplotlib
    python -m pip install pandas numpy matplotlib
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    "Episode", "TargetSeed", "TargetWorldX", "TargetWorldY", "TargetWorldZ",
    "InitialTargetDistanceM", "DecisionSteps", "TerminalProximityAtEpisodeEnd",
    "CumulativeReward", "StableHoldSuccess", "StableHoldCompletionPhysicsStep",
    "SuccessfulStableSequenceDistanceStdDevValid", "SuccessfulStableSequenceDistanceStdDevM",
    "SuccessfulStableSequenceDistanceSampleCount", "StableHoldConsecutivePhysicsStepsAtEpisodeEnd",
    "StableHoldVelocityConditionEnabled", "StableHoldAccelerationConditionEnabled",
    "StableHoldMaxRelativeSpeedDuringSuccessMPerS",
    "StableHoldMaxRelativeAccelerationDuringSuccessMPerS2",
    "LastRelativeSpeedValid", "LastRelativeSpeedMPerS",
    "LastRelativeAccelerationValid", "LastRelativeAccelerationMPerS2",
    "ReachedReachDistance", "JerkValid", "CartesianDimensionlessSquaredJerk",
    "SPARCValid", "SPARC", "ReachDurationSeconds", "ReachAmplitudeMeters",
    "RawTrajectorySamples", "AnalysisSamples", "PhysicsSamplingFrequencyHz",
    "FixedDeltaTime", "TimeScale", "PositionToleranceM", "VelocityToleranceMPerS",
    "AccelerationToleranceMPerS2", "RequireVelocityCondition",
    "RequireAccelerationCondition", "RequiredStableHoldPhysicsSteps", "ReachDistanceM",
    "PostReachDecisions", "MaxReachDecisions", "PathLengthRatioValid",
    "PathLengthRatio", "ActualPathLengthMeters", "StraightLineDistanceMeters",
    "PeakToMeanSpeedRatioValid", "PeakToMeanSpeedRatio", "PeakSpeedMetersPerSecond",
    "MeanSpeedMetersPerSecond", "SpeedProfileShapeValid", "MinimumJerkSpeedProfileRMSE",
    "MinimumJerkSpeedProfileCorrelationValid", "MinimumJerkSpeedProfileCorrelation",
    "GaussianSpeedProfileSimilarityValid", "GaussianSpeedProfileSimilarity01",
    "GaussianFitCenterNormalizedTime", "GaussianFitSigmaNormalizedTime",
    "GaussianSpeedProfileRMSE", "EffectiveActionChangeMagnitude",
    "EffectiveMaxAccumulatedChange", "PhysicsSamplesPerAgentDecisionAverage",
    "PhysicsSamplesPerAgentDecisionMinimum", "PhysicsSamplesPerAgentDecisionMaximum",
    "SwivelConfigurationValid", "SwivelStartAngleValid", "SwivelStartAngleDeg",
    "SwivelReachAngleValid", "SwivelAngleAtReachDeg", "SwivelEndAngleValid",
    "SwivelEndAngleDeg", "SwivelMaxContiguousRangeValid",
    "SwivelMaxContiguousRangeDeg", "SwivelRangeComplete",
    "SwivelObservedAngularTravelValid", "SwivelObservedAngularTravelDeg",
    "SwivelTravelComplete", "SwivelValidSampleCount", "SwivelInvalidSampleCount",
    "SwivelAdjacentValidPairCount", "SwivelValidSampleFraction",
]

COMPARISON_METADATA_REQUIRED_FIELDS = {
    "unityVersion", "activeScene", "activeScenePath", "platform",
    "agentRootTransform", "endEffectorTransform", "targetTransform",
    "targetRigidbodyConfiguration", "spawnVolumeTransform", "spawnVolumeBoxCollider",
    "targetObjectScale", "targetColliderGeometry", "initialPoseConfiguration",
    "spawnBoundaryMarginLocal", "decisionRequesterSettings", "behaviorType",
    "deterministicInference", "expectedContinuousActions", "expectedVectorObservations",
    "jointConfiguration", "continuationChainConfiguration", "stableSuccessSettings",
    "reachAndPostReachSettings", "rewardSettings", "controllerSettings",
    "physicsSettings", "implementationVersion",
}
COMPARISON_NUMERIC_ARRAY_LENGTHS = {
    "stableSuccessSettings": 6,
    "reachAndPostReachSettings": 5,
    "rewardSettings": 8,
    "controllerSettings": 2,
    "physicsSettings": 9,
}


METRICS = {
    "First-reach event rate": ("ReachedReachDistance", None),
    "Terminal proximity at episode end rate": ("TerminalProximityAtEpisodeEnd", None),
    "N-consecutive stable-hold success rate": ("StableHoldSuccess", None),
    "Stable-hold completion physics step (successful episodes only)": (
        "StableHoldCompletionPhysicsStep", "StableHoldSuccess"),
    "Stable-condition distance standard deviation (m)": (
        "SuccessfulStableSequenceDistanceStdDevM", "SuccessfulStableSequenceDistanceStdDevValid"),
    "Maximum relative speed during successful stable sequence (m/s)": (
        "StableHoldMaxRelativeSpeedDuringSuccessMPerS", "StableHoldSuccess"),
    "Maximum relative acceleration during successful stable sequence (m/s²)": (
        "StableHoldMaxRelativeAccelerationDuringSuccessMPerS2", "StableHoldSuccess"),
    "Average physics samples per Agent decision": ("PhysicsSamplesPerAgentDecisionAverage", None),
    "Cartesian dimensionless squared jerk": ("CartesianDimensionlessSquaredJerk", "JerkValid"),
    "SPARC": ("SPARC", "SPARCValid"),
    "Initial target distance (m)": ("InitialTargetDistanceM", None),
    "Episode decisions": ("DecisionSteps", None),
    "Episode cumulative reward (diagnostic only)": ("CumulativeReward", None),
    "Path length ratio (lower is straighter; ideal = 1)": ("PathLengthRatio", "PathLengthRatioValid"),
    "Actual smoothed path length (m)": ("ActualPathLengthMeters", "PathLengthRatioValid"),
    "Straight-line reaching displacement (m)": ("StraightLineDistanceMeters", "PathLengthRatioValid"),
    "Peak-to-mean speed ratio": ("PeakToMeanSpeedRatio", "PeakToMeanSpeedRatioValid"),
    "Peak speed (m/s)": ("PeakSpeedMetersPerSecond", "PeakToMeanSpeedRatioValid"),
    "Mean speed (m/s)": ("MeanSpeedMetersPerSecond", "PeakToMeanSpeedRatioValid"),
    "Minimum-jerk speed-profile RMSE (lower is closer)": ("MinimumJerkSpeedProfileRMSE", "SpeedProfileShapeValid"),
    "Minimum-jerk speed-profile correlation (higher is closer)": ("MinimumJerkSpeedProfileCorrelation", "MinimumJerkSpeedProfileCorrelationValid"),
    "Gaussian speed-profile similarity (0 to 1; higher is closer)": ("GaussianSpeedProfileSimilarity01", "GaussianSpeedProfileSimilarityValid"),
}



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more per-episode CSV files, or directories containing NicoEvalEpisodes_*.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: <first input directory>/Analysis)",
    )
    return parser.parse_args()


def collect_files(inputs: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        path = Path(item).expanduser().resolve()
        if path.is_dir():
            files.extend(sorted(path.glob("NicoEvalEpisodes_*.csv")))
        elif path.is_file() and path.suffix.lower() == ".csv":
            files.append(path)
        else:
            warnings.warn(f"Skipping unsupported or missing input: {path}")

    # Keep first occurrence of each absolute path.
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in files:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def _metadata_file_for_episode_csv(episode_csv: Path) -> Path:
    return episode_csv.with_name(
        episode_csv.name.replace("NicoEvalEpisodes_", "NicoEvalMetadata_", 1).replace(".csv", ".json")
    )


def load_run(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"No episode rows in {path}")

    missing = [column for column in ("RunLabel", "Episode", "TargetSeed") if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in frame.columns:
        if column.startswith((
            "JointMotionValid__", "JointTravelFractionOfRange__",
            "JointPostReachMotionValid__", "JointPostReachTravelFractionOfRange__",
            "JointPostReachTotalAbsTravel__", "JointTotalAbsTravel__",
            "JointNetDisplacement__", "JointRangeOfMotion__",
        )):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["RunLabel"] = frame["RunLabel"].fillna(path.stem).astype(str)
    frame = frame.sort_values("Episode").reset_index(drop=True)
    frame["_source_file"] = path.name
    frame.attrs["source_path"] = path

    metadata_path = _metadata_file_for_episode_csv(path)
    metadata = None
    if metadata_path.exists():
        try:
            with metadata_path.open("r", encoding="utf-8-sig") as handle:
                metadata = json.load(handle)
        except Exception as exc:
            warnings.warn(f"Could not parse metadata sidecar {metadata_path.name}: {exc}")
    else:
        warnings.warn(
            f"No metadata sidecar found for {path.name}. The data can be summarized, "
            "but full protocol comparability cannot be certified."
        )
    frame.attrs["metadata"] = metadata
    frame.attrs["metadata_path"] = metadata_path if metadata_path.exists() else None
    return frame


def _validate_run_rows(frame: pd.DataFrame) -> bool:
    source = str(frame["_source_file"].iloc[0])
    ok = True
    required = ["Episode", "TargetSeed", "TargetWorldX", "TargetWorldY", "TargetWorldZ"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        warnings.warn(f"{source} lacks fields needed for integrity validation: {missing}")
        return False

    episode = pd.to_numeric(frame["Episode"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(episode)) or not np.all(episode == np.floor(episode)):
        warnings.warn(f"{source} contains missing or non-integer episode identifiers.")
        ok = False
    elif len(np.unique(episode)) != len(episode):
        warnings.warn(f"{source} contains duplicate episode identifiers.")
        ok = False
    elif not np.array_equal(np.sort(episode).astype(int), np.arange(1, len(episode) + 1)):
        warnings.warn(f"{source} episode identifiers are not a complete 1..N sequence.")
        ok = False

    targets = frame[["TargetWorldX", "TargetWorldY", "TargetWorldZ"]].to_numpy(dtype=float)
    if not np.all(np.isfinite(targets)):
        warnings.warn(f"{source} contains missing/non-finite target coordinates.")
        ok = False

    seeds = pd.to_numeric(frame["TargetSeed"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(seeds)) or len(np.unique(seeds)) != 1:
        warnings.warn(f"{source} has missing or inconsistent TargetSeed values.")
        ok = False

    metadata = frame.attrs.get("metadata")
    if isinstance(metadata, dict):
        expected = metadata.get("requestedEpisodes")
        try:
            if expected is not None and int(expected) != len(frame):
                warnings.warn(f"{source} has {len(frame)} episode rows but metadata requests {expected}.")
                ok = False
        except (TypeError, ValueError, OverflowError):
            warnings.warn(f"{source} has an invalid requestedEpisodes value in its metadata.")
            ok = False
        metadata_seed = metadata.get("targetSeed")
        try:
            if metadata_seed is not None and np.isfinite(seeds).all() and int(metadata_seed) != int(seeds[0]):
                warnings.warn(f"{source} CSV TargetSeed does not match its metadata sidecar.")
                ok = False
        except (TypeError, ValueError, OverflowError):
            warnings.warn(f"{source} has an invalid targetSeed value in its metadata.")
            ok = False
    return ok


def check_target_sets(runs: list[pd.DataFrame]) -> bool:
    """Check that runs contain identical, complete, ordered fixed target sets."""
    if not runs:
        return False
    all_match = all(_validate_run_rows(frame) for frame in runs)
    if not all_match:
        return False

    reference = runs[0]
    target_columns = ["Episode", "TargetWorldX", "TargetWorldY", "TargetWorldZ"]
    ref_metadata = reference.attrs.get("metadata") or {}
    ref_region = ref_metadata.get("targetRegionFraction")
    ref_seed = int(reference["TargetSeed"].iloc[0])

    for candidate in runs[1:]:
        candidate_seed = int(candidate["TargetSeed"].iloc[0])
        candidate_metadata = candidate.attrs.get("metadata") or {}
        same_region = candidate_metadata.get("targetRegionFraction") == ref_region
        same_seed = candidate_seed == ref_seed
        if not same_seed or not same_region:
            warnings.warn(
                f"Target seed or target-region fraction differs between "
                f"{reference['_source_file'].iloc[0]} and {candidate['_source_file'].iloc[0]}."
            )
            all_match = False

        if len(reference) != len(candidate):
            warnings.warn(
                f"Episode counts differ ({len(reference)} vs {len(candidate)}): "
                f"{reference['_source_file'].iloc[0]} / {candidate['_source_file'].iloc[0]}"
            )
            all_match = False
            continue

        left = reference[target_columns].to_numpy(dtype=float)
        right = candidate[target_columns].to_numpy(dtype=float)
        if not np.allclose(left, right, rtol=0.0, atol=1e-6):
            warnings.warn(
                f"Ordered target positions differ between {reference['_source_file'].iloc[0]} "
                f"and {candidate['_source_file'].iloc[0]}."
            )
            all_match = False
    return all_match


def check_metadata_compatibility(runs: list[pd.DataFrame]) -> bool:
    """Require matching protocol metadata; model/checkpoint identity may differ."""
    if not runs:
        return False
    metadata_list = [frame.attrs.get("metadata") for frame in runs]
    if any(not isinstance(meta, dict) for meta in metadata_list):
        warnings.warn("At least one run lacks valid metadata. Full protocol comparability is NOT established.")
        return False

    for frame, metadata in zip(runs, metadata_list):
        if str(metadata.get("schemaVersion", "")) != "2.1":
            warnings.warn(
                f"{frame['_source_file'].iloc[0]} has unsupported/missing metadata schemaVersion "
                f"{metadata.get('schemaVersion')!r}; expected '2.1'."
            )
            return False
        required_metadata = ("targetSeed", "requestedEpisodes", "targetRegionFraction", "modelIdentifier")
        missing_metadata = [key for key in required_metadata if key not in metadata]
        if missing_metadata:
            warnings.warn(
                f"{frame['_source_file'].iloc[0]} metadata is missing required fields: {missing_metadata}."
            )
            return False
        model_identifier = metadata.get("modelIdentifier")
        if not isinstance(model_identifier, str) or not model_identifier.strip():
            warnings.warn(f"{frame['_source_file'].iloc[0]} has an empty modelIdentifier in metadata.")
            return False
        try:
            region = np.asarray(metadata.get("targetRegionFraction"), dtype=float)
        except (TypeError, ValueError):
            region = np.asarray([], dtype=float)
        if region.shape != (3,) or not np.all(np.isfinite(region)):
            warnings.warn(f"{frame['_source_file'].iloc[0]} has invalid targetRegionFraction metadata.")
            return False
        comparison = metadata.get("comparison")
        if not isinstance(comparison, dict) or not comparison:
            warnings.warn(f"{frame['_source_file'].iloc[0]} has no comparison configuration object.")
            return False
        missing_comparison = sorted(COMPARISON_METADATA_REQUIRED_FIELDS.difference(comparison))
        if missing_comparison:
            warnings.warn(
                f"{frame['_source_file'].iloc[0]} comparison metadata is incomplete; missing fields: "
                f"{missing_comparison}. Full protocol comparability is NOT established."
            )
            return False
        for key in COMPARISON_METADATA_REQUIRED_FIELDS.difference(COMPARISON_NUMERIC_ARRAY_LENGTHS):
            if key in {"jointConfiguration", "continuationChainConfiguration"}:
                value = comparison.get(key)
                if not isinstance(value, list) or (key == "jointConfiguration" and not value):
                    warnings.warn(f"{frame['_source_file'].iloc[0]} has invalid {key} metadata.")
                    return False
            elif key in {"expectedContinuousActions", "expectedVectorObservations"}:
                try:
                    if int(comparison.get(key)) <= 0:
                        raise ValueError()
                except (TypeError, ValueError, OverflowError):
                    warnings.warn(f"{frame['_source_file'].iloc[0]} has invalid {key} metadata.")
                    return False
            elif key == "spawnBoundaryMarginLocal":
                try:
                    if not math.isfinite(float(comparison.get(key))):
                        raise ValueError()
                except (TypeError, ValueError, OverflowError):
                    warnings.warn(f"{frame['_source_file'].iloc[0]} has invalid {key} metadata.")
                    return False
            elif key not in {"jointConfiguration", "continuationChainConfiguration"}:
                value = comparison.get(key)
                if value is None or (isinstance(value, str) and not value.strip()):
                    warnings.warn(f"{frame['_source_file'].iloc[0]} has empty {key} metadata.")
                    return False
        for key, expected_length in COMPARISON_NUMERIC_ARRAY_LENGTHS.items():
            try:
                values = np.asarray(comparison.get(key), dtype=float)
            except (TypeError, ValueError):
                values = np.asarray([], dtype=float)
            if values.shape != (expected_length,) or not np.all(np.isfinite(values)):
                warnings.warn(
                    f"{frame['_source_file'].iloc[0]} has invalid {key}: expected "
                    f"{expected_length} finite numeric values."
                )
                return False

    reference_meta = metadata_list[0]
    reference_comparison = reference_meta["comparison"]
    reference_canonical = json.dumps(reference_comparison, sort_keys=True, separators=(",", ":"))
    all_match = True
    for frame, metadata in zip(runs[1:], metadata_list[1:]):
        candidate_canonical = json.dumps(metadata["comparison"], sort_keys=True, separators=(",", ":"))
        if candidate_canonical != reference_canonical:
            reference_keys = set(reference_comparison)
            candidate_keys = set(metadata["comparison"])
            mismatches = sorted(
                key for key in reference_keys | candidate_keys
                if reference_comparison.get(key) != metadata["comparison"].get(key)
            )
            warnings.warn(
                f"Protocol metadata differs between {runs[0]['_source_file'].iloc[0]} and "
                f"{frame['_source_file'].iloc[0]}. Mismatched fields: {mismatches}. "
                "Target-set equality alone is not sufficient for a valid checkpoint comparison."
            )
            all_match = False
    return all_match


def check_measured_timing_match(runs: list[pd.DataFrame]) -> bool:
    """Validate within-run timing fields, then compare aligned episodes across runs."""
    timing_columns = (
        "PhysicsSamplesPerAgentDecisionAverage",
        "PhysicsSamplesPerAgentDecisionMinimum",
        "PhysicsSamplesPerAgentDecisionMaximum",
    )
    environment_columns = ("FixedDeltaTime", "TimeScale")
    if not runs:
        return False

    extracted: list[dict[str, np.ndarray]] = []
    for frame in runs:
        source = str(frame["_source_file"].iloc[0])
        required = timing_columns + environment_columns
        missing = [column for column in required if column not in frame.columns]
        if missing:
            warnings.warn(f"{source} lacks timing/environment fields: {missing}.")
            return False

        values = {
            column: pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            for column in required
        }
        if any(not np.all(np.isfinite(array)) for array in values.values()):
            warnings.warn(f"{source} has missing/non-finite timing or physics settings.")
            return False

        average = values[timing_columns[0]]
        minimum = values[timing_columns[1]]
        maximum = values[timing_columns[2]]
        if (np.any(average <= 0.0) or np.any(minimum < 1.0) or
                np.any(maximum < minimum) or np.any(average < minimum - 1e-6) or
                np.any(average > maximum + 1e-6)):
            warnings.warn(
                f"{source} contains invalid samples-per-decision values; expected "
                "1 <= minimum <= average <= maximum and average > 0."
            )
            return False

        for column in environment_columns:
            if np.any(values[column] <= 0.0) or not np.allclose(
                values[column], values[column][0], rtol=0.0, atol=1e-9
            ):
                warnings.warn(f"{source} has non-positive or varying {column} within the run.")
                return False

        metadata = frame.attrs.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("comparison"), dict):
            comparison = metadata["comparison"]
            try:
                physics_settings = np.asarray(comparison.get("physicsSettings", []), dtype=float)
            except (TypeError, ValueError):
                physics_settings = np.asarray([], dtype=float)
            if physics_settings.shape == (9,):
                if (not np.isclose(physics_settings[0], values["FixedDeltaTime"][0], rtol=0.0, atol=1e-9)
                        or not np.isclose(physics_settings[1], values["TimeScale"][0], rtol=0.0, atol=1e-9)):
                    warnings.warn(f"{source} episode timing fields disagree with metadata physicsSettings.")
                    return False

            row_metadata_checks = [
                ("stableSuccessSettings", [
                    "PositionToleranceM", "VelocityToleranceMPerS", "AccelerationToleranceMPerS2",
                    "RequiredStableHoldPhysicsSteps", "RequireVelocityCondition", "RequireAccelerationCondition",
                ]),
                ("reachAndPostReachSettings", [
                    "ReachDistanceM", "MaxReachDecisions", "PostReachDecisions",
                ]),
                ("controllerSettings", [
                    "EffectiveActionChangeMagnitude", "EffectiveMaxAccumulatedChange",
                ]),
            ]
            for metadata_key, columns in row_metadata_checks:
                expected_values = np.asarray(comparison.get(metadata_key, []), dtype=float)
                if expected_values.size < len(columns):
                    warnings.warn(f"{source} metadata field {metadata_key} is too short to validate episode rows.")
                    return False
                for index, column in enumerate(columns):
                    if column not in frame.columns:
                        warnings.warn(f"{source} lacks {column}, needed to cross-check {metadata_key}.")
                        return False
                    recorded = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
                    if not np.all(np.isfinite(recorded)) or not np.allclose(
                        recorded, expected_values[index], rtol=0.0, atol=1e-6
                    ):
                        warnings.warn(
                            f"{source} episode column {column} disagrees with metadata {metadata_key}."
                        )
                        return False

        extracted.append(values)

    reference = extracted[0]
    all_match = True
    for run_index, candidate in enumerate(extracted[1:], start=1):
        source = str(runs[run_index]["_source_file"].iloc[0])
        if len(runs[run_index]) != len(runs[0]):
            warnings.warn(f"Episode counts differ; measured timing cannot be paired with {source}.")
            all_match = False
            continue

        for column in timing_columns + environment_columns:
            if not np.allclose(reference[column], candidate[column], rtol=0.0, atol=1e-6):
                warnings.warn(
                    f"Measured {column} differs between {runs[0]['_source_file'].iloc[0]} "
                    f"and {source}; physics/decision timing may confound paired comparisons."
                )
                all_match = False
    return all_match


def selected_values(frame: pd.DataFrame, value_column: str, filter_column: str | None) -> np.ndarray:
    if value_column not in frame.columns:
        return np.array([], dtype=float)

    selected = frame
    if filter_column:
        if filter_column not in frame.columns:
            return np.array([], dtype=float)
        selected = selected[selected[filter_column] == 1]

    values = pd.to_numeric(selected[value_column], errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return values


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else math.nan


def describe(values: np.ndarray) -> dict[str, float | int]:
    if not values.size:
        return {"N": 0, "Mean": math.nan, "Median": math.nan, "SampleStdDev": math.nan,
                "P25": math.nan, "P75": math.nan, "P90": math.nan}

    return {
        "N": int(values.size),
        "Mean": float(np.mean(values)),
        "Median": float(np.median(values)),
        "SampleStdDev": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "P25": percentile(values, 25),
        "P75": percentile(values, 75),
        "P90": percentile(values, 90),
    }


def build_summary(runs: list[pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for frame in runs:
        label = str(frame["RunLabel"].iloc[0])
        source = str(frame["_source_file"].iloc[0])

        for metric_name, (value_column, filter_column) in METRICS.items():
            values = selected_values(frame, value_column, filter_column)
            result = describe(values)
            rows.append({"RunLabel": label, "SourceFile": source, "Metric": metric_name, **result})


    return pd.DataFrame(rows)


def make_boxplot(runs: list[pd.DataFrame], value_column: str, filter_column: str | None,
                 title: str, ylabel: str, output_path: Path) -> None:
    data: list[np.ndarray] = []
    labels: list[str] = []
    for frame in runs:
        values = selected_values(frame, value_column, filter_column)
        if values.size:
            data.append(values)
            labels.append(str(frame["RunLabel"].iloc[0]))

    if not data:
        return

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.4), 5))
    matplotlib_version = tuple(int(part) for part in matplotlib.__version__.split(".")[:2])
    label_argument = "tick_labels" if matplotlib_version >= (3, 9) else "labels"
    ax.boxplot(data, showmeans=True, showfliers=True, **{label_argument: labels})
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def make_success_plot(runs: list[pd.DataFrame], output_path: Path) -> None:
    """Plot the three distinct episode outcomes without IID confidence intervals."""
    labels = [str(frame["RunLabel"].iloc[0]) for frame in runs]
    series = [
        ("First reach", "ReachedReachDistance"),
        ("Terminal proximity", "TerminalProximityAtEpisodeEnd"),
        ("N-step stable hold", "StableHoldSuccess"),
    ]
    values_by_series: list[list[float]] = []
    for _, column in series:
        rates: list[float] = []
        for frame in runs:
            values = selected_values(frame, column, None)
            rates.append(float(np.mean(values == 1)) if values.size else math.nan)
        values_by_series.append(rates)

    if not any(np.isfinite(value) for values in values_by_series for value in values):
        return

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.6), 5.2))
    positions = np.arange(len(labels))
    width = 0.24
    offsets = np.linspace(-width, width, len(series))
    for (series_label, _), rates, offset in zip(series, values_by_series, offsets):
        ax.bar(positions + offset, rates, width=width, label=series_label)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Empirical proportion of fixed target set")
    ax.set_title("Fixed-set outcomes: reach, endpoint proximity and N-step stable hold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_paired_target_comparisons(
    runs: list[pd.DataFrame],
    output_dir: Path,
    target_sets_match: bool,
    protocol_metadata_match: bool,
) -> None:
    """Export episode-matched deltas only when the full benchmark protocol matches."""
    if len(runs) < 2 or not target_sets_match or not protocol_metadata_match:
        warnings.warn(
            "Paired per-target deltas were not generated: identical fixed targets, matching "
            "protocol metadata and matching measured timing are all required."
        )
        return

    metric_columns = [
        "StableHoldSuccess", "ReachedReachDistance", "TerminalProximityAtEpisodeEnd",
        "GaussianSpeedProfileSimilarity01", "CartesianDimensionlessSquaredJerk", "SPARC",
        "MinimumJerkSpeedProfileRMSE", "PathLengthRatio", "PeakToMeanSpeedRatio",
    ]
    reference = runs[0].set_index("Episode", drop=False)
    rows: list[dict[str, object]] = []
    for candidate_frame in runs[1:]:
        candidate = candidate_frame.set_index("Episode", drop=False)
        reference_label = str(runs[0]["RunLabel"].iloc[0])
        candidate_label = str(candidate_frame["RunLabel"].iloc[0])
        for episode_id in reference.index:
            if episode_id not in candidate.index:
                continue
            left = reference.loc[episode_id]
            right = candidate.loc[episode_id]
            row: dict[str, object] = {
                "ReferenceRun": reference_label,
                "ComparisonRun": candidate_label,
                "Episode": int(episode_id),
                "TargetWorldX": float(left["TargetWorldX"]),
                "TargetWorldY": float(left["TargetWorldY"]),
                "TargetWorldZ": float(left["TargetWorldZ"]),
                "PairingBasis": "Episode index and identical ordered target coordinates; protocol metadata and measured timing match",
            }
            for column in metric_columns:
                if column not in reference.columns or column not in candidate.columns:
                    continue
                left_value = pd.to_numeric(pd.Series([left[column]]), errors="coerce").iloc[0]
                right_value = pd.to_numeric(pd.Series([right[column]]), errors="coerce").iloc[0]
                row[column + "_Reference"] = left_value
                row[column + "_Comparison"] = right_value
                row[column + "_Delta_ComparisonMinusReference"] = (
                    float(right_value - left_value)
                    if pd.notna(left_value) and pd.notna(right_value) else math.nan
                )
            rows.append(row)

    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "paired_target_level_deltas.csv", index=False)


def parse_normalized_speed_profile(value: object) -> np.ndarray:
    """Decode the semicolon-delimited 101-point normalized speed curve in the episode CSV."""
    if not isinstance(value, str) or not value.strip():
        return np.array([], dtype=float)
    try:
        values = np.asarray([float(part) for part in value.split(";") if part.strip()], dtype=float)
    except ValueError:
        return np.array([], dtype=float)
    if values.size != 101 or not np.all(np.isfinite(values)):
        return np.array([], dtype=float)
    if np.any(values < -1e-6) or np.any(values > 1.0 + 1e-6):
        return np.array([], dtype=float)
    return np.clip(values, 0.0, 1.0)


def minimum_jerk_speed_reference() -> np.ndarray:
    """Peak-normalized speed for x(u)=10u^3-15u^4+6u^5."""
    u = np.linspace(0.0, 1.0, 101)
    return 16.0 * (u ** 2) * ((1.0 - u) ** 2)


def profile_rmse(profile: np.ndarray, reference: np.ndarray) -> float:
    if profile.size != reference.size or profile.size == 0:
        return math.nan
    return float(np.sqrt(np.mean((profile - reference) ** 2)))


def profile_correlation(profile: np.ndarray, reference: np.ndarray) -> float:
    if profile.size != reference.size or profile.size < 2:
        return math.nan
    if np.std(profile) <= 1e-12 or np.std(reference) <= 1e-12:
        return math.nan
    return float(np.corrcoef(profile, reference)[0, 1])


def extract_profiles(frame: pd.DataFrame) -> list[tuple[int, np.ndarray]]:
    """Decode the new 101-point episode-start-to-first-reach speed curves."""
    profile_column = "EpisodeStartToReachNormalizedSpeedProfile101"
    if profile_column not in frame.columns:
        if "NormalizedSpeedProfile101" in frame.columns:
            warnings.warn(
                "This CSV contains the legacy NormalizedSpeedProfile101 column, which was cropped "
                "to detected movement onset. It cannot be shifted back to episode start. "
                "Re-run fixed evaluation with the updated Unity source to obtain the correctly aligned curve."
            )
        return []

    profiles: list[tuple[int, np.ndarray]] = []
    for _, row in frame.iterrows():
        if "SpeedProfileShapeValid" in frame.columns and pd.notna(row.get("SpeedProfileShapeValid")):
            if int(row.get("SpeedProfileShapeValid", 0)) != 1:
                continue
        profile = parse_normalized_speed_profile(row.get(profile_column))
        if profile.size:
            if abs(float(profile[0])) > 1e-4:
                warnings.warn(
                    f"Episode {row.get('Episode')} in {frame.attrs.get('source_path')} "
                    "does not start at normalized speed zero; check the synchronized reset baseline."
                )
            episode = int(row["Episode"]) if pd.notna(row.get("Episode")) else -1
            profiles.append((episode, profile))
    return profiles


def make_speed_profile_plots(runs: list[pd.DataFrame], output_dir: Path) -> None:
    """Plot full episode-start-to-first-reach profiles against minimum-jerk and Gaussian references."""
    time_axis = np.linspace(0.0, 1.0, 101)
    reference = minimum_jerk_speed_reference()
    mean_comparison: list[tuple[str, np.ndarray, np.ndarray]] = []
    diagnostic_rows: list[dict[str, object]] = []

    for frame in runs:
        label = str(frame["RunLabel"].iloc[0])
        profiles = extract_profiles(frame)
        if not profiles:
            warnings.warn(
                f"No valid 101-point speed profiles found for {label}. "
                "Re-evaluate with the updated Unity CSV logger to export full episode-start profiles."
            )
            continue

        matrix = np.vstack([profile for _, profile in profiles])
        mean_profile = np.mean(matrix, axis=0)
        std_profile = np.std(matrix, axis=0, ddof=1) if matrix.shape[0] > 1 else np.zeros(matrix.shape[1])

        fitted_gaussian_curves: list[np.ndarray] = []
        if {"Episode", "GaussianSpeedProfileSimilarityValid", "GaussianFitCenterNormalizedTime",
            "GaussianFitSigmaNormalizedTime"}.issubset(frame.columns):
            for episode_id, _ in profiles:
                rows = frame[frame["Episode"] == episode_id]
                if rows.empty:
                    continue
                row = rows.iloc[0]
                if pd.to_numeric(pd.Series([row["GaussianSpeedProfileSimilarityValid"]]), errors="coerce").iloc[0] != 1:
                    continue
                center = pd.to_numeric(pd.Series([row["GaussianFitCenterNormalizedTime"]]), errors="coerce").iloc[0]
                sigma = pd.to_numeric(pd.Series([row["GaussianFitSigmaNormalizedTime"]]), errors="coerce").iloc[0]
                if not np.isfinite(center) or not np.isfinite(sigma) or sigma <= 0:
                    continue
                gaussian = np.exp(-0.5 * ((time_axis - float(center)) / float(sigma)) ** 2)
                fitted_gaussian_curves.append(gaussian)
                observed = next((profile for eid, profile in profiles if eid == episode_id), None)
                if observed is not None:
                    diagnostic_rows.append({
                        "RunLabel": label,
                        "Episode": episode_id,
                        "RecomputedMinimumJerkRMSE": profile_rmse(observed, reference),
                        "RecomputedMinimumJerkCorrelation": profile_correlation(observed, reference),
                        "LoggedGaussianSimilarity01": float(row["GaussianSpeedProfileSimilarity01"])
                            if pd.notna(row.get("GaussianSpeedProfileSimilarity01")) else math.nan,
                        "RecomputedGaussianSimilarity01": 1.0 - profile_rmse(observed, gaussian),
                        "GaussianFitCenterNormalizedTime": float(center),
                        "GaussianFitSigmaNormalizedTime": float(sigma),
                    })

        mean_gaussian = (
            np.mean(np.vstack(fitted_gaussian_curves), axis=0)
            if fitted_gaussian_curves else np.full(time_axis.shape, np.nan, dtype=float)
        )
        mean_comparison.append((label, mean_profile, mean_gaussian))

        fig, ax = plt.subplots(figsize=(9, 5.2))
        for _, profile in profiles:
            ax.plot(time_axis, profile, alpha=0.12, linewidth=0.8)
        ax.fill_between(
            time_axis,
            np.clip(mean_profile - std_profile, 0.0, 1.0),
            np.clip(mean_profile + std_profile, 0.0, 1.0),
            alpha=0.18,
            label="Mean ± 1 SD",
        )
        ax.plot(time_axis, mean_profile, linewidth=2.2, label="Observed run mean")
        ax.plot(time_axis, reference, linestyle="--", linewidth=1.8,
                label="Ideal rest-to-rest minimum-jerk reference")
        if np.isfinite(mean_gaussian).any():
            ax.plot(time_axis, mean_gaussian, linestyle="-.", linewidth=1.8,
                    label="Mean best-fit Gaussian bell curve")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(bottom=0.0, top=1.05)
        ax.set_xlabel("Normalized episode time (0 = synchronized reset, 1 = first reach-distance crossing)")
        ax.set_ylabel("Speed / peak speed")
        ax.set_title(f"Full start-to-first-reach speed profiles — {label} (N={len(profiles)})")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
        fig.savefig(output_dir / f"speed_profile_{safe_label}.png", dpi=160)
        plt.close(fig)

    if mean_comparison:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for label, mean_profile, mean_gaussian in mean_comparison:
            ax.plot(time_axis, mean_profile, linewidth=2, label=f"{label} observed")
            if np.isfinite(mean_gaussian).any():
                ax.plot(time_axis, mean_gaussian, linestyle="-.", linewidth=1.3,
                        label=f"{label} fitted Gaussian")
        ax.plot(time_axis, reference, linestyle="--", linewidth=2,
                label="Ideal rest-to-rest minimum-jerk reference")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(bottom=0.0, top=1.05)
        ax.set_xlabel("Normalized episode time (0 = synchronized reset, 1 = first reach-distance crossing)")
        ax.set_ylabel("Speed / peak speed")
        ax.set_title("Full episode-start-to-first-reach speed profiles by checkpoint")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "speed_profile_mean_checkpoint_comparison.png", dpi=160)
        plt.close(fig)

    if diagnostic_rows:
        pd.DataFrame(diagnostic_rows).to_csv(
            output_dir / "speed_profile_per_episode_analysis.csv", index=False
        )


def joint_travel_columns(
    frame: pd.DataFrame,
    prefix: str = "JointTravelFractionOfRange",
) -> list[tuple[str, str, str]]:
    """Return (joint key, display label, travel-fraction column) in joint-index order."""
    pattern = re.compile(rf"^{re.escape(prefix)}__(\d+__.+)$")
    found: list[tuple[int, str, str]] = []
    for column in frame.columns:
        match = pattern.match(column)
        if match:
            key = match.group(1)
            # The key begins with a zero-padded index followed by the sanitized joint name.
            display_label = key.split("__", 1)[1]
            index = int(key.split("__", 1)[0])
            found.append((index, key, display_label))
    found.sort(key=lambda item: item[0])
    return [(key, label, f"JointTravelFractionOfRange__{key}") for _, key, label in found]


def _joint_metric_column(frame: pd.DataFrame, prefix: str, key: str) -> str | None:
    candidates = [column for column in frame.columns if column.startswith(f"{prefix}__{key}__")]
    return candidates[0] if candidates else None


def make_joint_movement_plots(runs: list[pd.DataFrame], output_dir: Path) -> None:
    """Plot per-joint movement distributions and episode-by-episode movement."""
    summary_rows: list[dict[str, object]] = []

    for frame in runs:
        if "Episode" not in frame.columns:
            continue
        label = str(frame["RunLabel"].iloc[0])
        joint_columns = joint_travel_columns(frame)
        if not joint_columns:
            warnings.warn(
                f"No per-joint movement columns found for {label}. "
                "This requires evaluation CSVs written by the updated Unity project."
            )
            continue

        distributions: list[np.ndarray] = []
        joint_labels: list[str] = []
        episode_matrix: list[tuple[str, np.ndarray]] = []

        for key, joint_name, travel_column in joint_columns:
            values = pd.to_numeric(frame[travel_column], errors="coerce")
            valid_column = f"JointMotionValid__{key}"
            if valid_column in frame.columns:
                values = values[frame[valid_column] == 1]
            values = values.dropna().to_numpy(dtype=float)
            values = values[np.isfinite(values)]

            if values.size:
                distributions.append(values)
                joint_labels.append(joint_name)

            # Keep episode order and NaNs so missing samples are not converted to zero.
            episode_values = pd.to_numeric(frame[travel_column], errors="coerce").to_numpy(dtype=float)
            episode_matrix.append((joint_name, episode_values))

            total_abs_column = _joint_metric_column(frame, "JointTotalAbsTravel", key)
            net_column = _joint_metric_column(frame, "JointNetDisplacement", key)
            range_column = _joint_metric_column(frame, "JointRangeOfMotion", key)
            unit = "unknown"
            if total_abs_column:
                unit = total_abs_column.rsplit("__", 1)[-1]
                absolute_values = pd.to_numeric(frame[total_abs_column], errors="coerce").dropna().to_numpy(dtype=float)
            else:
                absolute_values = np.array([], dtype=float)

            summary_rows.append({
                "RunLabel": label,
                "JointName": joint_name,
                "Unit": unit,
                "ValidEpisodes": int(values.size),
                "MeanTravelFractionOfFullRange": float(np.mean(values)) if values.size else math.nan,
                "MedianTravelFractionOfFullRange": float(np.median(values)) if values.size else math.nan,
                "SampleStdDevTravelFractionOfFullRange": float(np.std(values, ddof=1)) if values.size > 1 else (0.0 if values.size else math.nan),
                "MeanTotalAbsoluteTravel": float(np.mean(absolute_values)) if absolute_values.size else math.nan,
                "MeanPostReachTravelFractionOfFullRange": (
                    float(pd.to_numeric(frame[f"JointPostReachTravelFractionOfRange__{key}"], errors="coerce").mean())
                    if f"JointPostReachTravelFractionOfRange__{key}" in frame.columns
                    and pd.to_numeric(frame[f"JointPostReachTravelFractionOfRange__{key}"], errors="coerce").notna().any()
                    else math.nan
                ),
                "MeanNetDisplacement": (
                    float(pd.to_numeric(frame[net_column], errors="coerce").mean())
                    if net_column and pd.to_numeric(frame[net_column], errors="coerce").notna().any()
                    else math.nan
                ),
                "MeanRangeOfMotion": (
                    float(pd.to_numeric(frame[range_column], errors="coerce").mean())
                    if range_column and pd.to_numeric(frame[range_column], errors="coerce").notna().any()
                    else math.nan
                ),
            })

        if distributions:
            fig, ax = plt.subplots(figsize=(max(9, len(joint_labels) * 0.75), 5.5))
            matplotlib_version = tuple(int(part) for part in matplotlib.__version__.split(".")[:2])
            label_argument = "tick_labels" if matplotlib_version >= (3, 9) else "labels"
            ax.boxplot(distributions, showmeans=True, showfliers=True, **{label_argument: joint_labels})
            ax.set_title(f"Per-joint physical movement — {label}")
            ax.set_ylabel("Cumulative absolute travel / full joint range (dimensionless)")
            ax.set_xlabel("Joint")
            ax.tick_params(axis="x", labelrotation=60)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
            fig.savefig(output_dir / f"joint_travel_fraction_boxplot_{safe_label}.png", dpi=160)
            plt.close(fig)

        postreach_distributions: list[np.ndarray] = []
        postreach_labels: list[str] = []
        postreach_episode_matrix: list[tuple[str, np.ndarray]] = []
        for key, joint_name, _ in joint_columns:
            column = f"JointPostReachTravelFractionOfRange__{key}"
            if column not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce")
            valid_column = f"JointPostReachMotionValid__{key}"
            if valid_column in frame.columns:
                values = values[frame[valid_column] == 1]
            values = values.dropna().to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                postreach_distributions.append(values)
                postreach_labels.append(joint_name)
            postreach_episode_matrix.append((
                joint_name,
                pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float),
            ))

        if postreach_distributions:
            fig, ax = plt.subplots(figsize=(max(9, len(postreach_labels) * 0.75), 5.5))
            matplotlib_version = tuple(int(part) for part in matplotlib.__version__.split(".")[:2])
            label_argument = "tick_labels" if matplotlib_version >= (3, 9) else "labels"
            ax.boxplot(postreach_distributions, showmeans=True, showfliers=True,
                       **{label_argument: postreach_labels})
            ax.set_title(f"Post-reach per-joint physical movement — {label}")
            ax.set_ylabel("Post-reach absolute travel / full joint range (dimensionless)")
            ax.set_xlabel("Joint")
            ax.tick_params(axis="x", labelrotation=60)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
            fig.savefig(output_dir / f"joint_post_reach_travel_fraction_boxplot_{safe_label}.png", dpi=160)
            plt.close(fig)

        if postreach_episode_matrix:
            fig, ax = plt.subplots(figsize=(11, 6))
            episodes = pd.to_numeric(frame["Episode"], errors="coerce").to_numpy(dtype=float)
            for joint_name, values in postreach_episode_matrix:
                ax.plot(episodes, values, linewidth=1.2, marker=".", markersize=3, label=joint_name)
            ax.set_title(f"Post-reach joint movement by episode — {label}")
            ax.set_xlabel("Evaluation episode")
            ax.set_ylabel("Post-reach absolute travel / full joint range (dimensionless)")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize="small", ncol=2)
            fig.tight_layout()
            safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
            fig.savefig(output_dir / f"joint_post_reach_travel_fraction_by_episode_{safe_label}.png", dpi=160)
            plt.close(fig)

        if episode_matrix:
            fig, ax = plt.subplots(figsize=(11, 6))
            episodes = pd.to_numeric(frame["Episode"], errors="coerce").to_numpy(dtype=float)
            for joint_name, values in episode_matrix:
                ax.plot(episodes, values, linewidth=1.2, marker=".", markersize=3, label=joint_name)
            ax.set_title(f"Per-episode joint movement — {label}")
            ax.set_xlabel("Evaluation episode")
            ax.set_ylabel("Cumulative absolute travel / full joint range (dimensionless)")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize="small", ncol=2)
            fig.tight_layout()
            safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
            fig.savefig(output_dir / f"joint_travel_fraction_by_episode_{safe_label}.png", dpi=160)
            plt.close(fig)

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(output_dir / "joint_movement_summary.csv", index=False)


def joint_accumulated_command_columns(profile: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Return (joint key, display label, normalized accumulated-command column)."""
    pattern = re.compile(r"^AccumulatedCommandFractionOfMax__(\d+__.+)$")
    found: list[tuple[int, str, str]] = []
    for column in profile.columns:
        match = pattern.match(column)
        if not match:
            continue
        key = match.group(1)
        index = int(key.split("__", 1)[0])
        label = key.split("__", 1)[1]
        found.append((index, key, label))
    found.sort(key=lambda item: item[0])
    return [(key, label, f"AccumulatedCommandFractionOfMax__{key}")
            for _, key, label in found]


def _profile_mean_and_std(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise mean/sample SD/count, ignoring episodes outside their phase range."""
    counts = np.sum(np.isfinite(matrix), axis=0).astype(int)
    means = np.full(matrix.shape[1], np.nan, dtype=float)
    stds = np.full(matrix.shape[1], np.nan, dtype=float)
    for index in range(matrix.shape[1]):
        values = matrix[:, index]
        values = values[np.isfinite(values)]
        if values.size:
            means[index] = float(np.mean(values))
        if values.size > 1:
            stds[index] = float(np.std(values, ddof=1))
        elif values.size == 1:
            stds[index] = 0.0
    return means, stds, counts


def make_joint_command_profile_plots(runs: list[pd.DataFrame], output_dir: Path) -> None:
    """Aggregate per-decision accumulators on the shared start/reach/stabilize phase axis."""
    grid = np.linspace(0.0, 2.0, 201)
    all_summary_rows: list[dict[str, object]] = []

    for episode_frame in runs:
        source_path = episode_frame.attrs.get("source_path")
        if source_path is None:
            warnings.warn("Cannot locate sibling joint-command profile CSV for a loaded episode file.")
            continue
        source_path = Path(source_path)
        profile_name = source_path.name.replace(
            "NicoEvalEpisodes_", "NicoEvalJointCommandProfiles_", 1
        )
        profile_path = source_path.with_name(profile_name)
        if not profile_path.exists():
            warnings.warn(
                f"No per-decision joint-command file found for {source_path.name}. "
                "Re-run fixed evaluation with the updated Unity logger to produce it."
            )
            continue

        try:
            profile = pd.read_csv(profile_path)
        except Exception as exc:
            warnings.warn(f"Could not load joint-command profile {profile_path}: {exc}")
            continue

        required = {"Episode", "EpisodeReachedTarget", "PhaseCoordinateValid", "NormalizedEpisodePhase"}
        missing = sorted(required.difference(profile.columns))
        if missing:
            warnings.warn(f"Joint-command profile {profile_path.name} is missing columns: {missing}")
            continue

        for column in ("Episode", "EpisodeReachedTarget", "PhaseCoordinateValid", "NormalizedEpisodePhase"):
            profile[column] = pd.to_numeric(profile[column], errors="coerce")
        joint_columns = joint_accumulated_command_columns(profile)
        if not joint_columns:
            warnings.warn(f"No accumulated-command joint columns found in {profile_path.name}.")
            continue

        label = str(episode_frame["RunLabel"].iloc[0])
        successful = profile[
            (profile["EpisodeReachedTarget"] == 1) &
            (profile["PhaseCoordinateValid"] == 1) &
            profile["NormalizedEpisodePhase"].notna()
        ].copy()
        if successful.empty:
            warnings.warn(
                f"No successful, phase-aligned episodes in {profile_path.name}; "
                "there is no first-reach anchor for the requested 0-to-1 timeline."
            )
            continue

        episode_ids = sorted(successful["Episode"].dropna().astype(int).unique().tolist())
        ncols = 3
        nrows = int(math.ceil(len(joint_columns) / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(16, max(4.5, 3.2 * nrows)),
            sharex=True, squeeze=False
        )
        axes_flat = axes.ravel()

        for joint_index, (joint_key, joint_label, value_column) in enumerate(joint_columns):
            ax = axes_flat[joint_index]
            episode_curves: list[np.ndarray] = []
            valid_episode_count = 0

            for episode_id in episode_ids:
                episode_rows = successful[successful["Episode"] == episode_id].copy()
                episode_rows[value_column] = pd.to_numeric(episode_rows[value_column], errors="coerce")
                episode_rows = episode_rows[
                    episode_rows["NormalizedEpisodePhase"].notna() & episode_rows[value_column].notna()
                ].sort_values("NormalizedEpisodePhase")
                if episode_rows.empty:
                    continue

                # Average duplicate phase coordinates before interpolation. The
                # first-reach sample is phase 1; post-reach samples span (1, 2].
                collapsed = episode_rows.groupby("NormalizedEpisodePhase", as_index=False)[value_column].mean()
                phases = collapsed["NormalizedEpisodePhase"].to_numpy(dtype=float)
                values = collapsed[value_column].to_numpy(dtype=float)
                if phases.size < 2 or not np.all(np.isfinite(phases)) or not np.all(np.isfinite(values)):
                    continue
                if np.any(np.diff(phases) < 0):
                    continue

                interpolated = np.interp(grid, phases, values)
                interpolated[grid < phases[0]] = np.nan
                interpolated[grid > phases[-1]] = np.nan
                episode_curves.append(interpolated)
                valid_episode_count += 1

            if not episode_curves:
                ax.set_title(f"{joint_label} (no valid profiles)")
                ax.set_xlim(0.0, 2.0)
                ax.grid(alpha=0.2)
                continue

            matrix = np.vstack(episode_curves)
            mean, std, counts = _profile_mean_and_std(matrix)
            ax.fill_between(grid, mean - std, mean + std, alpha=0.20, label="Mean ± 1 SD")
            ax.plot(grid, mean, linewidth=1.8, label="Mean")
            ax.axvline(1.0, linestyle="--", linewidth=1.0, label="First reach")
            ax.axvline(2.0, linestyle=":", linewidth=0.8)
            ax.set_title(f"{joint_label} (N={valid_episode_count})")
            ax.set_xlim(0.0, 2.0)
            band_values = np.concatenate([mean - std, mean + std])
            finite_band = band_values[np.isfinite(band_values)]
            if finite_band.size:
                band_min = min(-1.05, float(np.min(finite_band)) - 0.05)
                band_max = max(1.05, float(np.max(finite_band)) + 0.05)
                ax.set_ylim(band_min, band_max)
            else:
                ax.set_ylim(-1.05, 1.05)
            ax.set_xlabel("Normalized episode time")
            ax.set_ylabel("Accumulated command / max")
            ax.grid(alpha=0.2)

            for phase_index, phase_value in enumerate(grid):
                all_summary_rows.append({
                    "RunLabel": label,
                    "JointName": joint_label,
                    "JointKey": joint_key,
                    "NormalizedEpisodePhase": float(phase_value),
                    "EpisodeCount": int(counts[phase_index]),
                    "MeanAccumulatedCommandFractionOfMax": (
                        float(mean[phase_index]) if np.isfinite(mean[phase_index]) else math.nan
                    ),
                    "SampleStdDevAccumulatedCommandFractionOfMax": (
                        float(std[phase_index]) if np.isfinite(std[phase_index]) else math.nan
                    ),
                })

        for unused in range(len(joint_columns), len(axes_flat)):
            axes_flat[unused].axis("off")
        if len(joint_columns) > 0:
            axes_flat[0].legend(loc="best", fontsize="small")
        fig.suptitle(
            f"Accumulated joint-command profiles — {label}\n"
            "0 = episode start, 1 = first target reach, 2 = end of post-reach stabilization",
            y=0.99,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
        safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
        fig.savefig(output_dir / f"joint_accumulated_command_profiles_{safe_label}.png", dpi=160)
        plt.close(fig)

    if all_summary_rows:
        pd.DataFrame(all_summary_rows).to_csv(
            output_dir / "joint_accumulated_command_profile_mean_std.csv", index=False
        )


def make_controller_parameter_plots(runs: list[pd.DataFrame], output_dir: Path) -> None:
    """Track the effective global action-change parameters on every eval episode."""
    parameter_specs = [
        ("EffectiveMaxAccumulatedChange", "Effective max accumulated change", "effective_max_accumulated_change_by_episode.png"),
        ("EffectiveActionChangeMagnitude", "Effective action change magnitude", "effective_action_change_magnitude_by_episode.png"),
    ]

    for column, title, filename in parameter_specs:
        fig, ax = plt.subplots(figsize=(9, 5))
        plotted = False
        for frame in runs:
            if column not in frame.columns or "Episode" not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce")
            if not values.notna().any():
                continue
            label = str(frame["RunLabel"].iloc[0])
            episodes = pd.to_numeric(frame["Episode"], errors="coerce")
            ax.plot(episodes, values, marker=".", linewidth=1.2, label=label)
            plotted = True
        if plotted:
            ax.set_title(title)
            ax.set_xlabel("Evaluation episode")
            ax.set_ylabel("Articulation drive target units (degrees for revolute joints)")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def _swivel_profile_file_for_episode_csv(episode_csv: Path) -> Path:
    expected_name = episode_csv.name.replace(
        "NicoEvalEpisodes_", "NicoEvalSwivelProfiles_", 1
    )
    return episode_csv.with_name(expected_name)


def _unwrap_and_resample_swivel_episode(
    episode_rows: pd.DataFrame,
    grid: np.ndarray,
    branch_reference_degrees: float,
    maximum_phase_gap: float = 0.05,
) -> np.ndarray | None:
    """Resample each continuous swivel segment separately; never bridge a singularity."""
    required = ("NormalizedEpisodePhase", "SwivelUnwrappedAngleDeg", "SwivelValid")
    if any(column not in episode_rows.columns for column in required):
        return None

    rows = episode_rows.copy()
    for column in required:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows = rows[
        (rows["SwivelValid"] == 1)
        & rows["NormalizedEpisodePhase"].notna()
        & rows["SwivelUnwrappedAngleDeg"].notna()
    ].sort_values("NormalizedEpisodePhase")
    if rows.empty:
        return None

    # New Unity logs include ContinuitySegmentId. A segment ID changes after
    # every invalid geometry sample, so interpolation is confined to contiguous
    # valid runs. Legacy files without the field are treated as one segment.
    if "ContinuitySegmentId" in rows.columns:
        rows["ContinuitySegmentId"] = pd.to_numeric(rows["ContinuitySegmentId"], errors="coerce")
        segment_groups = list(rows.groupby("ContinuitySegmentId", sort=True, dropna=False))
    else:
        segment_groups = [(0, rows)]

    resampled = np.full(grid.shape, np.nan, dtype=float)
    contributed = False
    for _, segment in segment_groups:
        collapsed = segment.groupby("NormalizedEpisodePhase", as_index=False)["SwivelUnwrappedAngleDeg"].mean()
        phase = collapsed["NormalizedEpisodePhase"].to_numpy(dtype=float)
        angle = collapsed["SwivelUnwrappedAngleDeg"].to_numpy(dtype=float)
        if phase.size < 2 or not np.all(np.isfinite(phase)) or not np.all(np.isfinite(angle)):
            continue

        # Re-align each segment's arbitrary 360-degree branch to a common
        # circular reference without inferring rotation across the invalid gap.
        branch_shift = 360.0 * round((branch_reference_degrees - angle[0]) / 360.0)
        angle = angle + branch_shift
        inside = (grid >= phase[0]) & (grid <= phase[-1])
        if np.any(inside):
            segment_curve = np.interp(grid[inside], phase, angle)
            indices = np.flatnonzero(inside)
            resampled[indices] = segment_curve
            contributed = True

        # Do not bridge even a long temporal gap inside a nominal continuity
        # segment; singularity transitions are already represented by IDs.
        for index, gap in enumerate(np.diff(phase)):
            if gap > maximum_phase_gap:
                gap_mask = (grid > phase[index]) & (grid < phase[index + 1])
                resampled[gap_mask] = np.nan

    return resampled if contributed else None


def make_swivel_angle_plots(runs: list[pd.DataFrame], output_dir: Path) -> None:
    """Create per-run SEW swivel profiles, cross-run comparison and scalar summaries."""
    grid = np.linspace(0.0, 2.0, 201)
    profile_summary_rows: list[dict[str, object]] = []
    scalar_summary_rows: list[dict[str, object]] = []
    invalid_reason_rows: list[dict[str, object]] = []
    run_mean_curves: list[tuple[str, np.ndarray, np.ndarray]] = []
    scalar_specs = [
        ("SwivelMaxContiguousRangeDeg", "SEW maximum contiguous-segment swivel range", "swivel_angle_range_boxplot.png", "SwivelRangeComplete"),
        ("SwivelObservedAngularTravelDeg", "SEW observed adjacent-sample angular travel", "swivel_total_angular_travel_boxplot.png", "SwivelTravelComplete"),
        ("SwivelAngleAtReachDeg", "SEW swivel angle at first reach", "swivel_angle_at_reach_boxplot.png", "ReachedReachDistance"),
    ]

    for episode_frame in runs:
        label = str(episode_frame["RunLabel"].iloc[0])
        source_path = episode_frame.attrs.get("source_path")
        if source_path is None:
            warnings.warn("Cannot locate sibling SEW swivel-profile CSV for a loaded episode file.")
            continue
        profile_path = _swivel_profile_file_for_episode_csv(Path(source_path))
        if not profile_path.exists():
            warnings.warn(
                f"No SEW swivel profile CSV found for {Path(source_path).name}. "
                "Re-run fixed evaluation with the updated Unity source to produce swivel measurements."
            )
            continue

        try:
            profile = pd.read_csv(profile_path)
        except Exception as exc:
            warnings.warn(f"Could not load SEW swivel profile {profile_path}: {exc}")
            continue

        required = {
            "Episode", "EpisodeReachedTarget", "PhaseCoordinateValid",
            "NormalizedEpisodePhase", "SwivelValid", "SwivelUnwrappedAngleDeg",
        }
        missing = sorted(required.difference(profile.columns))
        if missing:
            warnings.warn(f"SEW swivel profile {profile_path.name} is missing columns: {missing}")
            continue

        for column in ("Episode", "EpisodeReachedTarget", "PhaseCoordinateValid",
                       "NormalizedEpisodePhase", "SwivelValid", "SwivelAngleDeg",
                       "SwivelUnwrappedAngleDeg", "ContinuitySegmentId"):
            if column in profile.columns:
                profile[column] = pd.to_numeric(profile[column], errors="coerce")

        eligible = profile[
            (profile["EpisodeReachedTarget"] == 1)
            & (profile["PhaseCoordinateValid"] == 1)
        ].copy()
        if eligible.empty:
            warnings.warn(f"No reached episodes with valid SEW phase profiles in {profile_path.name}.")
            continue

        if "InvalidReason" in profile.columns:
            invalid_rows = profile[pd.to_numeric(profile["SwivelValid"], errors="coerce") == 0]
            total_sample_rows = int(len(profile))
            for reason, reason_rows in invalid_rows.groupby("InvalidReason", dropna=False):
                reason_label = str(reason) if pd.notna(reason) and str(reason).strip() else "Unspecified"
                invalid_reason_rows.append({
                    "RunLabel": label,
                    "InvalidReason": reason_label,
                    "InvalidSampleCount": int(len(reason_rows)),
                    "TotalSampleCount": total_sample_rows,
                    "InvalidFractionOfSamples": (
                        float(len(reason_rows) / total_sample_rows) if total_sample_rows else math.nan
                    ),
                })

        episode_groups = list(eligible.groupby("Episode", sort=True))
        initial_angles: list[float] = []
        for _, group in episode_groups:
            valid_start = group[
                (group["SwivelValid"] == 1)
                & group["SwivelAngleDeg"].notna()
            ].sort_values("NormalizedEpisodePhase")
            if not valid_start.empty:
                initial_angles.append(float(valid_start["SwivelAngleDeg"].iloc[0]))

        if not initial_angles:
            warnings.warn(f"No valid SEW angle samples were found in {profile_path.name}.")
            continue

        # Circular mean gives a reference angle that is robust to +/-180 degree wrap.
        radians = np.deg2rad(np.asarray(initial_angles, dtype=float))
        mean_sin = float(np.mean(np.sin(radians)))
        mean_cos = float(np.mean(np.cos(radians)))
        if math.hypot(mean_sin, mean_cos) < 1e-8:
            branch_reference = initial_angles[0]
        else:
            branch_reference = math.degrees(math.atan2(mean_sin, mean_cos))

        episode_curves: list[np.ndarray] = []
        accepted_episode_ids: list[int] = []
        for episode_id, group in episode_groups:
            curve = _unwrap_and_resample_swivel_episode(group, grid, branch_reference)
            if curve is None or np.isfinite(curve).sum() < 2:
                continue
            episode_curves.append(curve)
            accepted_episode_ids.append(int(episode_id))

        if not episode_curves:
            warnings.warn(f"SEW profile interpolation produced no usable episodes for {label}.")
            continue

        matrix = np.vstack(episode_curves)
        counts = np.sum(np.isfinite(matrix), axis=0).astype(int)
        mean = np.full(grid.shape, np.nan, dtype=float)
        std = np.full(grid.shape, np.nan, dtype=float)
        for index in range(grid.size):
            values = matrix[:, index]
            values = values[np.isfinite(values)]
            if values.size:
                mean[index] = float(np.mean(values))
            if values.size > 1:
                std[index] = float(np.std(values, ddof=1))
            elif values.size == 1:
                std[index] = 0.0

        run_mean_curves.append((label, mean, std))
        safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for curve in episode_curves:
            ax.plot(grid, curve, alpha=0.10, linewidth=0.8)
        ax.fill_between(grid, mean - std, mean + std, alpha=0.20, label="Mean ± 1 sample SD")
        ax.plot(grid, mean, linewidth=2.2, label="Mean SEW swivel angle")
        ax.axvline(1.0, linestyle=":", linewidth=1.3, label="First target reach")
        ax.axhline(0.0, linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlim(0.0, 2.0)
        ax.set_xlabel("Normalized episode phase (0 = start, 1 = first reach, 2 = stabilization end)")
        ax.set_ylabel("Unwrapped SEW swivel angle (degrees)")
        ax.set_title(f"SEW swivel-angle profile — {label} (N={len(episode_curves)} reached episodes)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"swivel_angle_profiles_{safe_label}.png", dpi=160)
        plt.close(fig)

        for index, phase_value in enumerate(grid):
            profile_summary_rows.append({
                "RunLabel": label,
                "NormalizedEpisodePhase": float(phase_value),
                "EpisodeCount": int(counts[index]),
                "MeanSwivelAngleDeg": float(mean[index]) if np.isfinite(mean[index]) else math.nan,
                "SampleStdDevSwivelAngleDeg": float(std[index]) if np.isfinite(std[index]) else math.nan,
            })

        run_rows = episode_frame.copy()
        scalar_columns = [
            ("SwivelStartAngleDeg", None, "all attempted episodes"),
            ("SwivelAngleAtReachDeg", "ReachedReachDistance", "first-reach episodes"),
            ("SwivelEndAngleDeg", None, "all attempted episodes"),
            ("SwivelMaxContiguousRangeDeg", "SwivelRangeComplete", "complete swivel traces only"),
            ("SwivelObservedAngularTravelDeg", "SwivelTravelComplete", "complete swivel traces only"),
            ("SwivelValidSampleFraction", None, "all attempted episodes"),
        ]
        def append_scalar_summary(metric_column: str, selected: pd.DataFrame, population: str) -> None:
            values = (
                pd.to_numeric(selected[metric_column], errors="coerce").to_numpy(dtype=float)
                if metric_column in selected.columns else np.array([], dtype=float)
            )
            values = values[np.isfinite(values)]
            scalar_summary_rows.append({
                "RunLabel": label,
                "Metric": metric_column,
                "EpisodePopulation": population,
                "ValidEpisodes": int(values.size),
                "Mean": float(np.mean(values)) if values.size else math.nan,
                "Median": float(np.median(values)) if values.size else math.nan,
                "SampleStdDev": float(np.std(values, ddof=1)) if values.size > 1 else (0.0 if values.size else math.nan),
                "P25": float(np.percentile(values, 25)) if values.size else math.nan,
                "P75": float(np.percentile(values, 75)) if values.size else math.nan,
            })

        for metric_column, filter_column, population in scalar_columns:
            selected = run_rows
            if filter_column and filter_column in selected.columns:
                selected = selected[selected[filter_column] == 1]
            append_scalar_summary(metric_column, selected, population)

        # Keep partially observed values visible in the summary, but never mix
        # them into the complete-trace population above.
        for metric_column, complete_column in (
            ("SwivelMaxContiguousRangeDeg", "SwivelRangeComplete"),
            ("SwivelObservedAngularTravelDeg", "SwivelTravelComplete"),
        ):
            if metric_column in run_rows.columns and complete_column in run_rows.columns:
                partial = run_rows[pd.to_numeric(run_rows[complete_column], errors="coerce") == 0]
                append_scalar_summary(metric_column, partial, "partial observed traces only")

    if profile_summary_rows:
        pd.DataFrame(profile_summary_rows).to_csv(
            output_dir / "swivel_angle_profile_mean_std.csv", index=False
        )

    if run_mean_curves:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for label, mean, std in run_mean_curves:
            ax.plot(grid, mean, linewidth=2, label=label)
        ax.axvline(1.0, linestyle=":", linewidth=1.3, label="First target reach")
        ax.axhline(0.0, linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlim(0.0, 2.0)
        ax.set_xlabel("Normalized episode phase (0 = start, 1 = first reach, 2 = stabilization end)")
        ax.set_ylabel("Mean unwrapped SEW swivel angle (degrees)")
        ax.set_title("Mean SEW swivel-angle profiles by checkpoint")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "swivel_angle_mean_checkpoint_comparison.png", dpi=160)
        plt.close(fig)

    if scalar_summary_rows:
        pd.DataFrame(scalar_summary_rows).to_csv(
            output_dir / "swivel_angle_metrics_summary.csv", index=False
        )
    pd.DataFrame(
        invalid_reason_rows,
        columns=["RunLabel", "InvalidReason", "InvalidSampleCount", "TotalSampleCount", "InvalidFractionOfSamples"],
    ).to_csv(output_dir / "swivel_invalid_sample_reasons.csv", index=False)

    # Cross-run boxplots summarize episode-level scalar metrics. The profile graph
    # remains the primary view because it preserves when the arm changes posture.
    for metric_column, title, filename, filter_column in scalar_specs:
        distributions: list[np.ndarray] = []
        labels: list[str] = []
        for frame in runs:
            if metric_column not in frame.columns:
                continue
            selected = frame
            if filter_column in frame.columns:
                selected = frame[frame[filter_column] == 1]
            values = pd.to_numeric(selected[metric_column], errors="coerce").dropna().to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                distributions.append(values)
                labels.append(str(frame["RunLabel"].iloc[0]))
        if not distributions:
            continue
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.4), 5))
        matplotlib_version = tuple(int(part) for part in matplotlib.__version__.split(".")[:2])
        label_argument = "tick_labels" if matplotlib_version >= (3, 9) else "labels"
        ax.boxplot(distributions, showmeans=True, showfliers=True, **{label_argument: labels})
        ax.set_title(title + " by checkpoint")
        ax.set_ylabel("Degrees")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    files = collect_files(args.inputs)
    if not files:
        print("No NicoEvalEpisodes_*.csv files found. Select the folder containing the per-episode files.", file=sys.stderr)
        return 2

    runs: list[pd.DataFrame] = []
    for file_path in files:
        try:
            runs.append(load_run(file_path))
        except Exception as exc:  # keep other valid runs processable
            warnings.warn(f"Could not load {file_path}: {exc}")

    if not runs:
        print("No usable evaluation files were loaded.", file=sys.stderr)
        return 2

    same_targets = check_target_sets(runs)
    if same_targets:
        print("Target-set check: PASS — complete ordered episode IDs, target seed and target coordinates match.")
    else:
        print("Target-set check: FAIL/WARNING — target-set identity or episode data integrity is not established.")

    same_protocol = check_metadata_compatibility(runs)
    print(
        "Protocol metadata check: PASS — scene, robot/joint configuration, reset, controller, "
        "reward, success thresholds, inference settings and physics configuration match."
        if same_protocol else
        "Protocol metadata check: FAIL/WARNING — full experimental comparability is not established."
    )
    same_measured_timing = check_measured_timing_match(runs)
    print(
        "Measured timing check: PASS — actual physics samples per Agent decision match."
        if same_measured_timing else
        "Measured timing check: FAIL/WARNING — measured decision timing differs or is incomplete."
    )

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        first_input = Path(args.inputs[0]).expanduser().resolve()
        output_dir = first_input if first_input.is_dir() else first_input.parent
        output_dir = output_dir / "Analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = build_summary(runs)
    summary_path = output_dir / "fixed_evaluation_comparison_summary.csv"
    summary.to_csv(summary_path, index=False)

    make_success_plot(runs, output_dir / "episode_outcome_rates.png")
    write_paired_target_comparisons(
        runs, output_dir,
        target_sets_match=same_targets,
        protocol_metadata_match=(same_protocol and same_measured_timing),
    )
    make_boxplot(runs, "CartesianDimensionlessSquaredJerk", "JerkValid",
                 "Cartesian dimensionless squared jerk (valid reach episodes)",
                 "Dimensionless squared jerk (lower is smoother)",
                 output_dir / "dimensionless_jerk_boxplot.png")
    make_boxplot(runs, "SPARC", "SPARCValid",
                 "SPARC (valid reach episodes)", "SPARC (higher / closer to zero is smoother)",
                 output_dir / "sparc_boxplot.png")
    make_boxplot(runs, "SuccessfulStableSequenceDistanceStdDevM", "SuccessfulStableSequenceDistanceStdDevValid",
                 "Distance standard deviation during the successful N-step interval",
                 "Distance standard deviation (m; lower is steadier)",
                 output_dir / "successful_stable_sequence_distance_std_boxplot.png")
    make_boxplot(runs, "StableHoldCompletionPhysicsStep", "StableHoldSuccess",
                 "Stable-hold completion physics step (successful episodes only)", "Unity physics steps (lower is faster)",
                 output_dir / "stable_hold_completion_physics_step_boxplot.png")
    make_boxplot(runs, "PathLengthRatio", "PathLengthRatioValid",
                 "Path length ratio (valid reach episodes)",
                 "Actual smoothed path / straight-line displacement (ideal = 1)",
                 output_dir / "path_length_ratio_boxplot.png")
    make_boxplot(runs, "PeakToMeanSpeedRatio", "PeakToMeanSpeedRatioValid",
                 "Peak-to-mean speed ratio", "Peak speed / mean speed (dimensionless)",
                 output_dir / "peak_to_mean_speed_ratio_boxplot.png")
    make_boxplot(runs, "MinimumJerkSpeedProfileRMSE", "SpeedProfileShapeValid",
                 "Minimum-jerk speed-profile shape error",
                 "Normalized speed-profile RMSE (lower is closer)",
                 output_dir / "minimum_jerk_speed_profile_rmse_boxplot.png")
    make_boxplot(runs, "MinimumJerkSpeedProfileCorrelation", "MinimumJerkSpeedProfileCorrelationValid",
                 "Minimum-jerk speed-profile correlation",
                 "Pearson correlation (higher is closer)",
                 output_dir / "minimum_jerk_speed_profile_correlation_boxplot.png")
    make_boxplot(runs, "GaussianSpeedProfileSimilarity01", "GaussianSpeedProfileSimilarityValid",
                 "Gaussian bell-curve speed-profile similarity",
                 "Similarity = 1 - normalized RMSE (0 to 1; higher is closer)",
                 output_dir / "gaussian_speed_profile_similarity_boxplot.png")
    make_speed_profile_plots(runs, output_dir)
    make_joint_movement_plots(runs, output_dir)
    make_joint_command_profile_plots(runs, output_dir)
    make_controller_parameter_plots(runs, output_dir)
    make_swivel_angle_plots(runs, output_dir)

    print(f"Processed {len(runs)} run(s).")
    print(f"Comparison summary: {summary_path}")
    print(f"Plots: {output_dir}")
    if not (same_targets and same_protocol and same_measured_timing):
        print("Do not interpret these plots as a paired checkpoint comparison: target, protocol, and measured-timing checks must all pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
