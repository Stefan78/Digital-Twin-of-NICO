using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using System.IO;
using UnityEngine.SceneManagement;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

/// <summary>
/// Main ML-Agents component for training the NICO right hand to reach a target.
///
/// This class owns the Unity Inspector configuration and coordinates the helper
/// modules. Joint control, target spawning, curriculum progression, and episode
/// evaluation are implemented in separate ordinary C# classes.
///
/// Keep this component on the same GameObject as the Agent's ArticulationBody.
/// The helper classes are constructed automatically; they are not scene components.
/// </summary>
public class NicoAgentReach2 : Agent
{
    [Serializable]
    public class JointControlSetting
    {
        [Tooltip("One of the right-hand ArticulationBody joints controlled by this Agent.")]
        public ArticulationBody joint;

        [Tooltip("Enable this to remove the joint from the NN action space and hold its drive target at Fixed Target Angle.")]
        public bool isFixed;

        [Tooltip("Target angle in degrees for revolute joints (or meters for prismatic joints). The drive attempts to maintain this value; it is not a hard physical lock.")]
        public float fixedTargetAngle;
    }

    // ---------------------------------------------------------------------
    // RIGHT-HAND JOINT CONFIGURATION
    // ---------------------------------------------------------------------

    [Header("Right-Hand Joint Configuration")]
    [Tooltip("When enabled, right-hand joints are automatically detected by name (starts with 'r_') and must not have a tag containing 'continuation'. When disabled, assign the right-hand joints manually below.")]
    [SerializeField] private bool autoDetectRightHandJoints = true;

    [Tooltip("Right-hand actuated joints. This list order defines the order of NN actions after fixed joints are removed. If auto-detection is enabled, this list is rebuilt at initialization.")]
    [SerializeField] private List<ArticulationBody> rightHandJoints = new List<ArticulationBody>();

    [Header("Initial Joint Pose File")]
    [Tooltip("When enabled, load initial joint drive targets from a JSON file in Assets/StreamingAssets. Entries match exact ArticulationBody GameObject names; unspecified joints keep their current Inspector/scene defaults.")]
    [SerializeField] private bool loadInitialJointPoseFromFile = false;

    [Tooltip("File name inside Assets/StreamingAssets. Example: NicoInitialJointPose.json. Revolute target values are degrees; prismatic values are meters.")]
    [SerializeField] private string initialJointPoseFileName = "NicoInitialJointPose.json";

    [Header("Per-Joint Fixed / NN Configuration")]
    [Tooltip("Add one entry for each joint you want to configure. Enable Is Fixed for any number of joints and enter its target angle. Joints not marked fixed remain NN-controlled. A configured joint must also be present in Right Hand Joints.")]
    [SerializeField] private List<JointControlSetting> jointControlSettings = new List<JointControlSetting>();

    // ---------------------------------------------------------------------
    // TARGET AND SPAWN VOLUME
    // ---------------------------------------------------------------------

    [Header("Target")]
    [Tooltip("The one physical target cube. Its world position is changed at the beginning of each episode.")]
    [SerializeField] private GameObject target;

    [Tooltip("Right-hand end effector. Its distance to the target cube defines success.")]
    [SerializeField] private GameObject rightHandEffector;

    [Header("Target Spawn Volume")]
    [Tooltip("Assign the visible cube that defines the valid target workspace. It must have a BoxCollider on the same GameObject. The BoxCollider can be disabled to prevent physical interactions; this script still reads its center and size.")]
    [SerializeField] private GameObject targetSpawnVolume;

    [Tooltip("Extra clearance between the target's collider and each spawn-volume boundary, in TargetSpawnVolume local units. Set to 0 for no extra margin.")]
    [SerializeField, Min(0f)] private float spawnBoundaryMarginLocal = 0.005f;

    [Tooltip("Seed for the deterministic sequence of target positions. Same seed, spawn-volume geometry, and episode order reproduce the same sequence.")]
    [SerializeField] private int spawnPositionSeed = 12345;

    // ---------------------------------------------------------------------
    // AREA-BASED CURRICULUM
    // ---------------------------------------------------------------------

    [Header("Area-Based Curriculum")]
    [Tooltip("Each entry defines the fraction of the FULL valid target-center range available at this curriculum stage, independently for X, Y and Z. Stages should grow or stay equal in every axis. Defaults: central 25%, 50%, 75%, then the full volume.")]
    [SerializeField]
    private List<Vector3> curriculumRegionFractions = new List<Vector3>
    {
        new Vector3(0.25f, 0.25f, 0.25f),
        new Vector3(0.50f, 0.50f, 0.50f),
        new Vector3(0.75f, 0.75f, 0.75f),
        new Vector3(1.00f, 1.00f, 1.00f)
    };

    [Tooltip("Number of curriculum stages available at the beginning. Usually 1 for training; set to the total number of stages to sample the full volume immediately.")]
    [SerializeField, Min(1)] private int initialCurriculumStagesUnlocked = 1;

    [Tooltip("When enabled, the success-rate window unlocks progressively larger regions. Disable for inference/evaluation to keep the selected region fixed.")]
    [SerializeField] private bool enableCurriculumProgression = true;

    [Tooltip("Number of completed episodes used to evaluate whether the next, larger region should be unlocked.")]
    [SerializeField, Min(1)] private int successWindowSize = 50;

    [Tooltip("Unlock the next, larger spawn region when the recent success rate reaches this value.")]
    [SerializeField, Range(0f, 1f)] private float successRateToUnlockNextRegion = 0.8f;

    // ---------------------------------------------------------------------
    // EPISODE SETTINGS
    // ---------------------------------------------------------------------

    [Header("Episode Length")]
    [Tooltip("Maximum number of Agent decisions allowed to reach the target. After reaching, the configured Post-Reach Steps are added as an extra continuation phase.")]
    [SerializeField, Min(1)] private int maxEpisodeSteps = 1000;

    // ---------------------------------------------------------------------
    // POST-REACH BEHAVIOUR
    // ---------------------------------------------------------------------

    [Header("Post-Reach Behaviour")]
    [Tooltip("Number of additional Agent decisions to continue controlling the hand after it first reaches the target. Set to 0 to end the episode immediately on reaching, as in the original behaviour.")]
    [SerializeField, Min(0)] private int postReachSteps = 100;

    [Tooltip("Distance penalty applied on every post-reach decision. This encourages the hand to remain close to the target while the NN continues controlling it. Start around 0.2 and adjust after observing training.")]
    [SerializeField, Min(0f)] private float postReachDistancePenaltyWeight = 0.2f;

    [Tooltip("Adds one observation: 0 while approaching and 1 during post-reach continuation. Recommended for new training (observation size increases by one). Disable only when testing a legacy model trained without this observation.")]
    [SerializeField] private bool includePostReachPhaseObservation = true;

    // ---------------------------------------------------------------------
    // REWARD SETTINGS
    // ---------------------------------------------------------------------

    [Header("Reach Reward Settings")]
    [SerializeField, Min(0f)] private float reachDistance = 0.05f;
    [SerializeField] private float progressWeight = 3f;
    [SerializeField] private float distancePenaltyWeight = 0.02f;
    [SerializeField] private float reachBonus = 1f;
    [SerializeField] private float smoothnessWeight = 0.01f;
    [SerializeField] private float movementWeight = 0.005f;

    [Header("Physical Joint-Motion Penalty")]
    [Tooltip("Penalty on measured physical movement of NN-controlled joints, normalized by each joint's full drive range. This is different from Movement Weight, which penalizes the accumulated controller command. A starting value around 0.5 is a tuning point, not a universal optimum.")]
    [SerializeField, Min(0f)] private float jointMotionPenaltyWeight = 0.5f;

    [Tooltip("When enabled, the physical joint-motion penalty is active only after the hand first reaches the target. This reduces post-reach joint drift without discouraging the necessary reaching motion.")]
    [SerializeField] private bool applyJointMotionPenaltyOnlyAfterReach = true;

    // ---------------------------------------------------------------------
    // ACTION SETTINGS
    // ---------------------------------------------------------------------

    [Header("Action Settings")]
    [Tooltip("Maximum accumulated target-step command per decision, in ArticulationDrive target units (degrees for revolute joints). This limits the per-decision target increment, not the total joint range.")]
    [SerializeField, Min(0f)] private float maxAccumulatedChange = 2f;

    [Tooltip("Fallback action-change magnitude used when the ML-Agents training YAML does not provide 'action_change_magnitude'. During training, the YAML value overrides this Inspector value at every episode reset. During ONNX inference without a trainer, this Inspector value is used.")]
    [SerializeField, Min(0f)] private float actionChangeMagnitude = 0.3f;

    // ML-Agents EnvironmentParameters allow these controller settings to be
    // supplied by nico_train.yaml without rebuilding the Unity scene.
    private const string ActionChangeMagnitudeParameterName = "action_change_magnitude";
    private const string MaxAccumulatedChangeParameterName = "max_accumulated_change";

    // Effective values used by observations and actions. Inspector fields above
    // remain the fallback values for inference/evaluation without a trainer.
    private float effectiveActionChangeMagnitude;
    private float effectiveMaxAccumulatedChange;
    private bool hasLoggedEffectiveActionParameters;
    private float lastLoggedActionChangeMagnitude;
    private float lastLoggedMaxAccumulatedChange;

    // ---------------------------------------------------------------------
    // STALL DETECTION
    // ---------------------------------------------------------------------

    [Header("Stall Detection")]
    [SerializeField, Min(1)] private int noProgressStepsToEndEpisode = 100;
    [SerializeField, Min(0f)] private float noProgressEpsilon = 0.001f;

    // ---------------------------------------------------------------------
    // STABLE-HOLD EVALUATION (METRICS ONLY - DOES NOT AFFECT REWARDS)
    // ---------------------------------------------------------------------

    [Header("Stable-Hold Evaluation (Metrics Only)")]
    [Tooltip("Maximum end-effector-to-target distance for the independent stable-hold success metric, in Unity world units (normally meters). Suggested starting value: 0.05 m.")]
    [SerializeField, Min(0f)] private float evaluationPositionTolerance = 0.05f;

    [Tooltip("Maximum relative speed between the end effector and target for stable-hold success, in meters per second. The value is always measured and is enforced when Require Velocity Condition is enabled.")]
    [SerializeField, Min(0f)] private float evaluationVelocityTolerance = 0.05f;

    [Tooltip("Maximum relative acceleration between the end effector and target for stable-hold success, in meters per second squared. The value is always measured and is enforced when Require Acceleration Condition is enabled.")]
    [SerializeField, Min(0f)] private float evaluationAccelerationTolerance = 0.5f;

    [Tooltip("When enabled, relative speed must remain below Evaluation Velocity Tolerance at every one of the N consecutive Unity physics samples.")]
    [SerializeField] private bool requireVelocityCondition = true;

    [Tooltip("When enabled, relative acceleration must remain below Evaluation Acceleration Tolerance at every one of the N consecutive Unity physics samples. Disable this to ease the success condition while still logging acceleration.")]
    [SerializeField] private bool requireAccelerationCondition = true;

    [Tooltip("Required number of consecutive Unity physics (FixedUpdate) samples satisfying all enabled position, velocity and acceleration conditions.")]
    [SerializeField, Min(1)] private int evaluationHoldSteps = 20;

    // ---------------------------------------------------------------------
    // REACHING SMOOTHNESS EVALUATION (METRICS ONLY)
    // ---------------------------------------------------------------------

    [Header("Reaching Smoothness Evaluation (Metrics Only)")]
    [Tooltip("Odd sample-window length for local-polynomial (Savitzky-Golay-style) velocity and jerk estimation. 9 samples is a practical starting point at 50 Hz. Must be at least 7 and will be rounded up to an odd number.")]
    [SerializeField, Min(7)] private int smoothnessDerivativeWindowSamples = 9;

    [Tooltip("SPARC maximum frequency cutoff in Hz. 20 Hz follows common published settings; it is automatically limited to the physics-sampling Nyquist frequency.")]
    [SerializeField, Min(0.1f)] private float sparcMaxCutoffFrequencyHz = 20f;

    [Tooltip("SPARC normalized spectrum amplitude threshold used to select its adaptive frequency cutoff. The commonly used published value is 0.05.")]
    [SerializeField, Range(0.001f, 0.5f)] private float sparcAmplitudeThreshold = 0.05f;

    // ---------------------------------------------------------------------
    // FIXED-SET INFERENCE EVALUATION
    // ---------------------------------------------------------------------

    [Header("Fixed-Set Inference Evaluation (Post-Training Only)")]
    [Tooltip("Enable only when evaluating a trained ONNX model. The Agent uses a deterministic, reproducible sequence of target positions, bypasses curriculum progression, writes per-episode CSV files, and stops after the requested number of episodes.")]
    [SerializeField] private bool enableFixedEvaluationMode = false;

    [Tooltip("Number of targets in the fixed evaluation set. Every checkpoint should use the same value and evaluation seed; the deterministic stratified set depends on both.")]
    [SerializeField, Min(1)] private int fixedEvaluationEpisodeCount = 100;

    [Tooltip("Seed for the fixed, stratified target set. Keep identical across all checkpoints to reproduce the same ordered target positions. Episode count must also remain identical.")]
    [SerializeField] private int fixedEvaluationSeed = 314159;

    [Tooltip("Fraction of the safe valid target-pivot range used for evaluation. (1,1,1) evaluates the complete valid spawn volume. Keep identical across checkpoints.")]
    [SerializeField] private Vector3 fixedEvaluationRegionFraction = Vector3.one;

    [Tooltip("Human-readable model/checkpoint label included in the CSV output, e.g. checkpoint_10M_seed1.")]
    [SerializeField] private string fixedEvaluationRunLabel = "checkpoint_10M";

    [Tooltip("Write one row per completed episode plus a summary CSV in the project-level NicoEvaluationResults folder.")]
    [SerializeField] private bool writeFixedEvaluationCsv = true;

    [Tooltip("When supported by the installed ML-Agents package, force deterministic continuous-action selection before the Agent policy is initialized.")]
    [SerializeField] private bool forceDeterministicInference = true;

    // ---------------------------------------------------------------------
    // RUNTIME COORDINATORS
    // ---------------------------------------------------------------------

    private JointController jointController;
    private TargetSpawnManager targetSpawnManager;
    private CurriculumManager curriculumManager;
    private StableHoldEvaluator stableHoldEvaluator;
    private ReachingSmoothnessEvaluator reachingSmoothnessEvaluator;
    private JointMovementEvaluator jointMovementEvaluator;
    private SwivelAngleEvaluator swivelAngleEvaluator;

    private int episodeSteps;
    private bool hasReachedTarget;
    private int postReachStepsElapsed;
    private float previousDistance;
    private float bestDistance;
    private int noProgressSteps;
    private bool episodeMeasurementsStarted;
    private Coroutine episodeSynchronizationCoroutine;
    private bool decisionRequesterWasEnabledBeforeSynchronization;
    private StableHoldKinematics lastStableHoldKinematics;
    private int physicsSamplesTotalThisEpisode;
    private int physicsSamplesMinimumThisEpisode;
    private int physicsSamplesMaximumThisEpisode;
    private int decisionSampleCountThisEpisode;
    private int episodePhysicsStepCount;
    private bool hasObservedDecisionIntervalThisEpisode;
    private bool runAborted;
    private string runAbortReason;
    private bool deterministicInferenceSetupSucceeded = true;

    private FixedEvaluationCsvLogger fixedEvaluationCsvLogger;
    private List<Vector3> fixedEvaluationTargetPositions = new List<Vector3>();
    private int fixedEvaluationEpisodesCompleted;
    private Vector3 currentEvaluationTargetWorldPosition;
    private float currentEvaluationInitialDistance;
    private bool fixedEvaluationRunComplete;

    // ---------------------------------------------------------------------
    // UNITY / ML-AGENTS LIFECYCLE
    // ---------------------------------------------------------------------

    [Serializable]
    private sealed class EvaluationComparisonMetadata
    {
        public string unityVersion;
        public string activeScene;
        public string activeScenePath;
        public string platform;
        public string agentRootTransform;
        public string endEffectorTransform;
        public string targetTransform;
        public string targetRigidbodyConfiguration;
        public string spawnVolumeTransform;
        public string spawnVolumeBoxCollider;
        public string targetObjectScale;
        public string targetColliderGeometry;
        public string initialPoseConfiguration;
        public float spawnBoundaryMarginLocal;
        public string decisionRequesterSettings;
        public string behaviorType;
        public string deterministicInference;
        public int expectedContinuousActions;
        public int expectedVectorObservations;
        public string[] jointConfiguration;
        public string[] continuationChainConfiguration;
        public float[] stableSuccessSettings;
        public float[] reachAndPostReachSettings;
        public float[] rewardSettings;
        public float[] controllerSettings;
        public float[] physicsSettings;
        public string implementationVersion = "research-eval-v2";
    }

    [Serializable]
    private sealed class EvaluationRunMetadata
    {
        public string schemaVersion = "2.1";
        public string runLabel;
        public string modelIdentifier;
        public string generatedAtUtc;
        public int targetSeed;
        public int requestedEpisodes;
        public float[] targetRegionFraction;
        public EvaluationComparisonMetadata comparison;
        public string comparisonScope = "All comparison fields must match. Model identifier and run label may differ between checkpoints.";
    }

    private void Awake()
    {
        base.Awake();
        // Fixed-set evaluation is fail-closed: a missing model, non-inference
        // behavior, or unavailable deterministic-action setting cannot silently
        // produce a benchmark dataset. Reflection keeps compatibility with the
        // installed ML-Agents API while requiring positive validation.
        if (enableFixedEvaluationMode)
            deterministicInferenceSetupSucceeded = ValidateInferenceSetup(forceDeterministicInference);
    }

    private bool ValidateInferenceSetup(bool requireDeterministic)
    {
        Component behaviorParameters = null;
        Component[] components = GetComponents<Component>();
        foreach (Component component in components)
        {
            if (component != null && component.GetType().Name == "BehaviorParameters")
            {
                behaviorParameters = component;
                break;
            }
        }

        if (behaviorParameters == null)
        {
            Debug.LogError("[NicoEvaluation][FATAL] Behavior Parameters component not found. Fixed evaluation is disabled.");
            return false;
        }

        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        System.Type componentType = behaviorParameters.GetType();
        try
        {
            PropertyInfo modelProperty = componentType.GetProperty("Model", flags);
            if (modelProperty == null || modelProperty.GetValue(behaviorParameters, null) == null)
            {
                Debug.LogError("[NicoEvaluation][FATAL] No ONNX model is assigned to Behavior Parameters. Fixed evaluation is disabled.");
                return false;
            }

            PropertyInfo behaviorTypeProperty = componentType.GetProperty("BehaviorType", flags);
            if (behaviorTypeProperty == null)
            {
                Debug.LogError("[NicoEvaluation][FATAL] Cannot inspect Behavior Parameters.BehaviorType. Fixed evaluation is disabled.");
                return false;
            }

            object behaviorType = behaviorTypeProperty.GetValue(behaviorParameters, null);
            if (behaviorType == null || !string.Equals(behaviorType.ToString(), "InferenceOnly", StringComparison.OrdinalIgnoreCase))
            {
                Debug.LogError("[NicoEvaluation][FATAL] Behavior Type must be InferenceOnly; actual value='" + behaviorType + "'. Fixed evaluation is disabled.");
                return false;
            }

            if (!requireDeterministic)
            {
                Debug.LogWarning("[NicoEvaluation] Deterministic inference was explicitly disabled in the Inspector. Results are not guaranteed to be deterministic.");
                return true;
            }

            PropertyInfo deterministicProperty = componentType.GetProperty("DeterministicInference", flags);
            if (deterministicProperty != null && deterministicProperty.PropertyType == typeof(bool) && deterministicProperty.CanWrite)
            {
                deterministicProperty.SetValue(behaviorParameters, true, null);
                object verified = deterministicProperty.GetValue(behaviorParameters, null);
                if (verified is bool && (bool)verified)
                {
                    Debug.Log("[NicoEvaluation] Deterministic inference enabled and verified through BehaviorParameters.DeterministicInference.");
                    return true;
                }
            }

            FieldInfo deterministicField = componentType.GetField("m_DeterministicInference", flags);
            if (deterministicField != null && deterministicField.FieldType == typeof(bool))
            {
                deterministicField.SetValue(behaviorParameters, true);
                if ((bool)deterministicField.GetValue(behaviorParameters))
                {
                    Debug.Log("[NicoEvaluation] Deterministic inference enabled and verified through the serialized BehaviorParameters field.");
                    return true;
                }
            }

            Debug.LogError("[NicoEvaluation][FATAL] Installed ML-Agents version exposes no recognized deterministic-inference setting. Fixed evaluation is disabled rather than producing potentially stochastic results.");
            return false;
        }
        catch (Exception exception)
        {
            Debug.LogError("[NicoEvaluation][FATAL] Inference validation failed: " + exception);
            return false;
        }
    }

    public override void Initialize()
    {
        base.Initialize();

        if (enableFixedEvaluationMode && !deterministicInferenceSetupSucceeded)
        {
            enabled = false;
            return;
        }

        // Initialize runtime values from Inspector fallbacks. OnEpisodeBegin()
        // replaces them with trainer-supplied EnvironmentParameters when present.
        effectiveActionChangeMagnitude = SanitizeNonNegativeActionParameter(
            actionChangeMagnitude, actionChangeMagnitude, ActionChangeMagnitudeParameterName);
        effectiveMaxAccumulatedChange = SanitizeNonNegativeActionParameter(
            maxAccumulatedChange, maxAccumulatedChange, MaxAccumulatedChangeParameterName);

        if (GetComponent<ArticulationBody>() == null)
        {
            Debug.LogError("NicoAgentReach requires an ArticulationBody on the same GameObject as the Agent.");
            enabled = false;
            return;
        }

        if (target == null)
        {
            Debug.LogError("NicoAgentReach: assign the single target cube in the Target field.");
            enabled = false;
            return;
        }

        if (rightHandEffector == null)
        {
            Debug.LogError("NicoAgentReach: assign the right-hand end effector.");
            enabled = false;
            return;
        }

        targetSpawnManager = new TargetSpawnManager();
        int effectiveSpawnSeed = enableFixedEvaluationMode ? fixedEvaluationSeed : spawnPositionSeed;
        if (!targetSpawnManager.Initialize(target, targetSpawnVolume, spawnBoundaryMarginLocal, effectiveSpawnSeed))
        {
            enabled = false;
            return;
        }

        if (curriculumRegionFractions == null)
            curriculumRegionFractions = new List<Vector3>();

        curriculumManager = new CurriculumManager();
        curriculumManager.Initialize(curriculumRegionFractions, initialCurriculumStagesUnlocked);

        jointController = new JointController();
        if (!jointController.Initialize(
                transform,
                autoDetectRightHandJoints,
                rightHandJoints,
                jointControlSettings,
                out string jointConfigurationError))
        {
            Debug.LogError(jointConfigurationError);
            enabled = false;
            return;
        }

        // Keep the Inspector list synchronized with the detected/cleaned list,
        // matching the original auto-detection behaviour.
        rightHandJoints = jointController.RightHandJoints;

        if (rightHandJoints.Count == 0)
        {
            Debug.LogError("NicoAgentReach: no right-hand joints were found or assigned. Check the joint list or the r_ naming convention.");
            enabled = false;
            return;
        }

        if (jointController.NNControlledJoints.Count == 0)
        {
            Debug.LogError("NicoAgentReach: all right-hand joints are marked fixed. At least one joint must remain NN-controlled.");
            enabled = false;
            return;
        }

        LoadInitialJointPoseFileIfEnabled();

        stableHoldEvaluator = new StableHoldEvaluator(
            rightHandEffector,
            target,
            evaluationPositionTolerance,
            evaluationVelocityTolerance,
            evaluationAccelerationTolerance,
            evaluationHoldSteps,
            requireVelocityCondition,
            requireAccelerationCondition);

        reachingSmoothnessEvaluator = new ReachingSmoothnessEvaluator(
            smoothnessDerivativeWindowSamples,
            sparcMaxCutoffFrequencyHz,
            sparcAmplitudeThreshold);

        jointMovementEvaluator = new JointMovementEvaluator();

        fixedEvaluationEpisodesCompleted = 0;
        fixedEvaluationRunComplete = false;
        if (enableFixedEvaluationMode)
        {
            swivelAngleEvaluator = new SwivelAngleEvaluator();
            if (swivelAngleEvaluator.Initialize(transform, out string swivelDiagnostic))
            {
                Debug.Log("[NicoEvaluation] " + swivelDiagnostic);
            }
            else
            {
                Debug.LogWarning("[NicoEvaluation] " + swivelDiagnostic);
            }

            fixedEvaluationRegionFraction = new Vector3(
                Mathf.Clamp01(fixedEvaluationRegionFraction.x),
                Mathf.Clamp01(fixedEvaluationRegionFraction.y),
                Mathf.Clamp01(fixedEvaluationRegionFraction.z));

            fixedEvaluationTargetPositions = targetSpawnManager.GenerateStratifiedTargetSet(
                fixedEvaluationRegionFraction,
                Mathf.Max(1, fixedEvaluationEpisodeCount),
                fixedEvaluationSeed);

            if (!writeFixedEvaluationCsv)
            {
                Debug.LogWarning(
                    "[NicoEvaluation] Write Fixed Evaluation CSV is disabled in the Inspector, " +
                    "but fixed evaluation now requires durable output. CSV logging will be enabled for this run.");
            }

            fixedEvaluationCsvLogger = new FixedEvaluationCsvLogger(
                fixedEvaluationRunLabel,
                fixedEvaluationSeed,
                Mathf.Max(1, fixedEvaluationEpisodeCount),
                jointController.AllTrackedJoints);

            if (!fixedEvaluationCsvLogger.IsHealthy)
            {
                AbortAgentRun("Required evaluation CSV files could not be initialized: " + fixedEvaluationCsvLogger.FailureMessage);
                return;
            }

            if (!fixedEvaluationCsvLogger.WriteRunMetadata(BuildFixedEvaluationMetadataJson()))
            {
                AbortAgentRun("Could not write evaluation metadata: " + fixedEvaluationCsvLogger.FailureMessage);
                return;
            }

            Debug.Log(
                "[NicoEvaluation] FIXED EVALUATION MODE enabled. " +
                $"Episodes={Mathf.Max(1, fixedEvaluationEpisodeCount)}, seed={fixedEvaluationSeed}, " +
                $"region fraction={fixedEvaluationRegionFraction}, target-set sampler=deterministic stratified sequence. " +
                "Curriculum progression is bypassed. Keep spawn-volume geometry and all reset settings identical across checkpoints.");
        }

        LogJointConfiguration();
        LogSpawnVolumeConfiguration();
    }

    private void LoadInitialJointPoseFileIfEnabled()
    {
        if (!loadInitialJointPoseFromFile)
            return;

        string configuredName = string.IsNullOrWhiteSpace(initialJointPoseFileName)
            ? "NicoInitialJointPose.json"
            : initialJointPoseFileName.Trim();
        string fullPath;
        try
        {
            if (Path.IsPathRooted(configuredName))
            {
                Debug.LogError("[NicoInitialPose] Configure only a file name or relative path inside StreamingAssets, not an absolute path.");
                return;
            }

            fullPath = Path.GetFullPath(Path.Combine(Application.streamingAssetsPath, configuredName));
            string streamingAssetsRoot = Path.GetFullPath(Application.streamingAssetsPath)
                .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
            if (!fullPath.StartsWith(streamingAssetsRoot, StringComparison.OrdinalIgnoreCase))
            {
                Debug.LogError("[NicoInitialPose] The configured pose file must remain inside Assets/StreamingAssets.");
                return;
            }
        }
        catch (Exception exception)
        {
            Debug.LogError("[NicoInitialPose] Invalid pose file path: " + exception.Message);
            return;
        }

        if (!File.Exists(fullPath))
        {
            Debug.LogWarning(
                "[NicoInitialPose] File not found: " + fullPath + ". Existing Inspector/scene initial joint targets will be used.");
            return;
        }

        try
        {
            string json = File.ReadAllText(fullPath);
            InitialJointPoseFileData poseData = JsonUtility.FromJson<InitialJointPoseFileData>(json);
            if (poseData == null || poseData.joints == null)
            {
                Debug.LogError(
                    "[NicoInitialPose] JSON could not be parsed or is missing the 'joints' array. " +
                    "Existing Inspector/scene initial joint targets will be used.");
                return;
            }

            jointController.ApplyInitialJointPoseOverrides(
                poseData.joints, out int appliedCount, out string report);
            Debug.Log(
                "[NicoInitialPose] Loaded pose file '" + fullPath + "'. " + report);
            if (appliedCount == 0 && poseData.joints.Count > 0)
            {
                Debug.LogWarning(
                    "[NicoInitialPose] No JSON pose entries matched a valid tracked joint. " +
                    "The Inspector/scene defaults remain active.");
            }
        }
        catch (Exception exception)
        {
            Debug.LogError(
                "[NicoInitialPose] Failed to load pose file '" + fullPath + "'. " +
                "Existing Inspector/scene initial joint targets will be used. Details: " + exception.Message);
        }
    }

    private string BuildFixedEvaluationMetadataJson()
    {
        BoxCollider spawnBox = targetSpawnVolume != null ? targetSpawnVolume.GetComponent<BoxCollider>() : null;
        BoxCollider targetBox = target != null ? target.GetComponent<BoxCollider>() : null;

        string behaviorType = "Unknown";
        string modelIdentifier = "Unknown";
        string deterministicSetting = forceDeterministicInference ? "RequestedTrue" : "ExplicitlyDisabled";
        foreach (Component component in GetComponents<Component>())
        {
            if (component == null || component.GetType().Name != "BehaviorParameters")
                continue;

            const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            System.Type type = component.GetType();
            PropertyInfo behaviorProperty = type.GetProperty("BehaviorType", flags);
            if (behaviorProperty != null)
            {
                object value = behaviorProperty.GetValue(component, null);
                behaviorType = value != null ? value.ToString() : "Null";
            }

            PropertyInfo modelProperty = type.GetProperty("Model", flags);
            if (modelProperty != null)
            {
                object value = modelProperty.GetValue(component, null);
                UnityEngine.Object modelObject = value as UnityEngine.Object;
                modelIdentifier = modelObject != null
                    ? modelObject.name + " (" + modelObject.GetType().FullName + ")"
                    : (value != null ? value.ToString() : "Null");
            }

            PropertyInfo deterministicProperty = type.GetProperty("DeterministicInference", flags);
            if (deterministicProperty != null)
            {
                object value = deterministicProperty.GetValue(component, null);
                deterministicSetting = value != null ? value.ToString() : "Null";
            }
            else
            {
                FieldInfo deterministicField = type.GetField("m_DeterministicInference", flags);
                if (deterministicField != null)
                    deterministicSetting = deterministicField.GetValue(component).ToString();
            }
            break;
        }

        List<string> jointEntries = new List<string>();
        foreach (ArticulationBody joint in jointController.AllTrackedJoints)
        {
            if (joint == null)
                continue;
            bool isFixed = jointController.TryGetFixedTarget(joint, out float fixedTarget);
            ArticulationDrive drive = joint.xDrive;
            jointEntries.Add(string.Join("|",
                joint.name,
                isFixed ? "Fixed" : "NN",
                isFixed ? FormatMetadataFloat(fixedTarget) : string.Empty,
                joint.jointType.ToString(),
                joint.dofCount.ToString(),
                FormatMetadataFloat(drive.lowerLimit),
                FormatMetadataFloat(drive.upperLimit),
                FormatMetadataFloat(drive.target),
                FormatMetadataFloat(drive.stiffness),
                FormatMetadataFloat(drive.damping),
                FormatMetadataFloat(drive.forceLimit),
                FormatVector3(joint.transform.localPosition),
                FormatVector3(joint.transform.localEulerAngles),
                FormatVector3(joint.transform.lossyScale),
                joint.tag,
                GetTransformPath(joint.transform)));
        }

        EvaluationComparisonMetadata comparison = new EvaluationComparisonMetadata
        {
            unityVersion = Application.unityVersion,
            activeScene = SceneManager.GetActiveScene().name,
            activeScenePath = SceneManager.GetActiveScene().path,
            platform = Application.platform.ToString(),
            agentRootTransform = GetTransformPath(transform),
            endEffectorTransform = GetTransformPath(rightHandEffector.transform),
            targetTransform = GetTransformPath(target.transform),
            targetRigidbodyConfiguration = DescribeTargetRigidbodyConfiguration(target),
            spawnVolumeTransform = targetSpawnVolume != null
                ? FormatVector3(targetSpawnVolume.transform.position) + ";" +
                  FormatVector3(targetSpawnVolume.transform.eulerAngles) + ";" +
                  FormatVector3(targetSpawnVolume.transform.lossyScale)
                : "Missing",
            spawnVolumeBoxCollider = spawnBox != null
                ? FormatVector3(spawnBox.center) + ";" + FormatVector3(spawnBox.size)
                : "Missing",
            targetObjectScale = target != null ? FormatVector3(target.transform.lossyScale) : "Missing",
            targetColliderGeometry = targetBox != null
                ? FormatVector3(targetBox.center) + ";" + FormatVector3(targetBox.size) + ";" + targetBox.isTrigger
                : "Missing",
            initialPoseConfiguration = (loadInitialJointPoseFromFile ? "Enabled:" : "Disabled:") + initialJointPoseFileName,
            spawnBoundaryMarginLocal = spawnBoundaryMarginLocal,
            decisionRequesterSettings = GetDecisionRequesterSettings(),
            behaviorType = behaviorType,
            deterministicInference = deterministicSetting,
            expectedContinuousActions = jointController.NNControlledJoints.Count,
            expectedVectorObservations = 2 * jointController.RightHandJoints.Count + 3 + (includePostReachPhaseObservation ? 1 : 0),
            jointConfiguration = jointEntries.ToArray(),
            continuationChainConfiguration = jointController.GetContinuationConfigurationDescriptions().ToArray(),
            stableSuccessSettings = new float[]
            {
                evaluationPositionTolerance, evaluationVelocityTolerance, evaluationAccelerationTolerance,
                evaluationHoldSteps, requireVelocityCondition ? 1f : 0f, requireAccelerationCondition ? 1f : 0f
            },
            reachAndPostReachSettings = new float[]
            { reachDistance, maxEpisodeSteps, postReachSteps, noProgressStepsToEndEpisode, noProgressEpsilon },
            rewardSettings = new float[]
            { progressWeight, distancePenaltyWeight, reachBonus, smoothnessWeight, movementWeight,
                jointMotionPenaltyWeight, postReachDistancePenaltyWeight, applyJointMotionPenaltyOnlyAfterReach ? 1f : 0f },
            controllerSettings = new float[]
            { effectiveActionChangeMagnitude, effectiveMaxAccumulatedChange },
            physicsSettings = new float[]
            {
                Time.fixedDeltaTime, Time.timeScale, Time.maximumDeltaTime,
                Physics.gravity.x, Physics.gravity.y, Physics.gravity.z,
                Physics.defaultSolverIterations, Physics.defaultSolverVelocityIterations,
                Physics.defaultContactOffset
            }
        };

        EvaluationRunMetadata metadata = new EvaluationRunMetadata
        {
            runLabel = fixedEvaluationRunLabel,
            modelIdentifier = modelIdentifier,
            generatedAtUtc = DateTime.UtcNow.ToString("o"),
            targetSeed = fixedEvaluationSeed,
            requestedEpisodes = Mathf.Max(1, fixedEvaluationEpisodeCount),
            targetRegionFraction = new float[]
            { fixedEvaluationRegionFraction.x, fixedEvaluationRegionFraction.y, fixedEvaluationRegionFraction.z },
            comparison = comparison
        };

        return JsonUtility.ToJson(metadata, true);
    }

    private static string DescribeTargetRigidbodyConfiguration(GameObject targetObject)
    {
        if (targetObject == null)
            return "Missing";
        Rigidbody body = targetObject.GetComponentInParent<Rigidbody>();
        if (body == null)
            return "NoRigidbody";
        return string.Join("|",
            "Rigidbody",
            "isKinematic=" + body.isKinematic,
            "useGravity=" + body.useGravity,
            "constraints=" + body.constraints,
            "collisionDetection=" + body.collisionDetectionMode);
    }

    private string GetDecisionRequesterSettings()
    {
        Component requester = GetComponent<DecisionRequester>();
        if (requester == null)
            return "Missing";
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        System.Type type = requester.GetType();
        List<string> values = new List<string>();
        foreach (string memberName in new[] { "DecisionPeriod", "TakeActionsBetweenDecisions" })
        {
            PropertyInfo property = type.GetProperty(memberName, flags);
            if (property != null)
            {
                values.Add(memberName + "=" + property.GetValue(requester, null));
                continue;
            }
            FieldInfo field = type.GetField(memberName, flags);
            if (field != null)
                values.Add(memberName + "=" + field.GetValue(requester));
        }
        return values.Count > 0 ? string.Join(";", values) : "UnavailableInInstalledVersion";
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

    private static string FormatMetadataFloat(float value)
    {
        return value.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
    }

    private static string FormatVector3(Vector3 value)
    {
        return FormatMetadataFloat(value.x) + "," + FormatMetadataFloat(value.y) + "," + FormatMetadataFloat(value.z);
    }

    private void AbortAgentRun(string reason)
    {
        if (runAborted)
            return;

        runAborted = true;
        runAbortReason = string.IsNullOrEmpty(reason) ? "Unspecified evaluation failure." : reason;
        fixedEvaluationRunComplete = true;
        Debug.LogError("[NicoAgentReach][FATAL] RUN ABORTED. " + runAbortReason);

        if (episodeSynchronizationCoroutine != null)
        {
            StopCoroutine(episodeSynchronizationCoroutine);
            episodeSynchronizationCoroutine = null;
        }

        if (fixedEvaluationCsvLogger != null)
        {
            fixedEvaluationCsvLogger.AbortRun(runAbortReason, fixedEvaluationEpisodesCompleted);
        }
        else if (enableFixedEvaluationMode)
        {
            // Startup validation can fail before the CSV logger exists (for
            // example, a missing ONNX model or unsupported inference mode).
            // Persist a failure marker independently so the failed attempt is
            // still visible outside the Unity Console.
            WriteStartupFailureMarker(runAbortReason);
        }

        DecisionRequester requester = GetComponent<DecisionRequester>();
        if (requester != null)
            requester.enabled = false;
        enabled = false;
    }

    private void WriteStartupFailureMarker(string reason)
    {
        try
        {
            string outputDirectory = Path.GetFullPath(
                Path.Combine(Application.dataPath, "..", "NicoEvaluationResults"));
            Directory.CreateDirectory(outputDirectory);

            string runLabel = string.IsNullOrWhiteSpace(fixedEvaluationRunLabel)
                ? "NICO_evaluation"
                : fixedEvaluationRunLabel;
            foreach (char invalidCharacter in Path.GetInvalidFileNameChars())
                runLabel = runLabel.Replace(invalidCharacter, '_');

            string markerName = "NicoEvalFailure_" + runLabel + "_" +
                DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff", System.Globalization.CultureInfo.InvariantCulture) +
                ".txt";
            string markerPath = Path.Combine(outputDirectory, markerName);
            File.WriteAllText(
                markerPath,
                "RUN INVALIDATED BEFORE LOGGER INITIALIZATION\n" +
                DateTime.UtcNow.ToString("o", System.Globalization.CultureInfo.InvariantCulture) + "\n" +
                "Failure: " + (reason ?? "Unspecified startup failure.") + "\n");
            Debug.LogError("[NicoAgentReach][FATAL] Startup failure marker: " + markerPath);
        }
        catch (Exception exception)
        {
            Debug.LogError(
                "[NicoAgentReach][FATAL] Could not persist startup failure marker: " + exception);
        }
    }

    private void BeginSynchronizedEpisodeMeasurements()
    {
        if (episodeMeasurementsStarted)
            return;

        // Called by the post-reset synchronization barrier after a complete
        // physics cycle. Every evaluator is seeded from the reflected articulation
        // pose, so reset teleports cannot be mistaken for movement.
        Vector3 synchronizedPosition = rightHandEffector.transform.position;
        float synchronizedDistance = Vector3.Distance(synchronizedPosition, target.transform.position);
        currentEvaluationTargetWorldPosition = target.transform.position;
        currentEvaluationInitialDistance = synchronizedDistance;
        previousDistance = synchronizedDistance;
        bestDistance = synchronizedDistance;

        stableHoldEvaluator.Reset();
        lastStableHoldKinematics = new StableHoldKinematics(false, float.NaN, false, float.NaN, 0f);
        reachingSmoothnessEvaluator.Begin(synchronizedPosition, Time.fixedTime, Time.fixedDeltaTime);

        jointController.ResetPhysicalMovementPenaltyBaseline();
        physicsSamplesTotalThisEpisode = 0;
        physicsSamplesMinimumThisEpisode = int.MaxValue;
        physicsSamplesMaximumThisEpisode = 0;
        decisionSampleCountThisEpisode = 0;
        hasObservedDecisionIntervalThisEpisode = false;

        if (enableFixedEvaluationMode)
        {
            jointMovementEvaluator.Begin(jointController.AllTrackedJoints);
            if (swivelAngleEvaluator != null)
                swivelAngleEvaluator.Begin(Time.fixedTime);
            if (fixedEvaluationCsvLogger != null)
            {
                fixedEvaluationCsvLogger.BeginJointCommandProfileEpisode();
                fixedEvaluationCsvLogger.RecordJointCommandSample(
                    0, false, 0, jointController, effectiveMaxAccumulatedChange);
            }
        }

        episodePhysicsStepCount = 0;
        episodeMeasurementsStarted = true;
    }

    private void FixedUpdate()
    {
        // The reward tracker samples every physics step. The first synchronized
        // Agent decision clears this reset-phase baseline before any control penalty
        // is consumed, so no previous episode contributes to the next one.
        if (jointController != null)
            jointController.SamplePhysicalJointMotionForReward();

        if (!episodeMeasurementsStarted)
            return;

        // The stable-hold criterion is evaluated at Unity physics frequency.
        // N therefore means N consecutive FixedUpdate samples, independent of
        // the Agent decision period.
        episodePhysicsStepCount++;
        if (stableHoldEvaluator != null && rightHandEffector != null && target != null)
        {
            lastStableHoldKinematics = stableHoldEvaluator.SampleKinematics();
            float stableDistance = Vector3.Distance(
                rightHandEffector.transform.position, target.transform.position);
            stableHoldEvaluator.Update(
                stableDistance, lastStableHoldKinematics, episodePhysicsStepCount);
        }

        if (reachingSmoothnessEvaluator != null && rightHandEffector != null)
        {
            reachingSmoothnessEvaluator.SamplePhysicsStep(
                rightHandEffector.transform.position,
                Time.fixedTime,
                Time.fixedDeltaTime);
        }

        if (enableFixedEvaluationMode && jointMovementEvaluator != null)
            jointMovementEvaluator.SamplePhysicsStep();

        if (enableFixedEvaluationMode && swivelAngleEvaluator != null)
            swivelAngleEvaluator.SamplePhysicsStep(Time.fixedTime);
    }

    private static float SanitizeNonNegativeActionParameter(
        float requestedValue,
        float fallbackValue,
        string parameterName)
    {
        if (float.IsNaN(requestedValue) || float.IsInfinity(requestedValue))
        {
            Debug.LogWarning(
                $"[NicoAgentReach] Environment parameter '{parameterName}' was not finite. " +
                $"Using fallback value {fallbackValue}.");
            requestedValue = fallbackValue;
        }

        if (requestedValue < 0f)
        {
            Debug.LogWarning(
                $"[NicoAgentReach] Environment parameter '{parameterName}' was negative ({requestedValue}). " +
                "Clamping it to 0.");
            requestedValue = 0f;
        }

        return requestedValue;
    }

    private void RefreshActionControlParametersFromEnvironment()
    {
        float requestedActionChangeMagnitude = actionChangeMagnitude;
        float requestedMaxAccumulatedChange = maxAccumulatedChange;

        try
        {
            var environmentParameters = Academy.Instance.EnvironmentParameters;
            requestedActionChangeMagnitude = environmentParameters.GetWithDefault(
                ActionChangeMagnitudeParameterName, actionChangeMagnitude);
            requestedMaxAccumulatedChange = environmentParameters.GetWithDefault(
                MaxAccumulatedChangeParameterName, maxAccumulatedChange);
        }
        catch (Exception exception)
        {
            // Inspector fallbacks keep inference/evaluation usable if the environment
            // parameter service is unavailable in a particular package configuration.
            Debug.LogWarning(
                "[NicoAgentReach] Could not read ML-Agents EnvironmentParameters. " +
                "Using Inspector fallback values. Details: " + exception.Message);
        }

        effectiveActionChangeMagnitude = SanitizeNonNegativeActionParameter(
            requestedActionChangeMagnitude, actionChangeMagnitude, ActionChangeMagnitudeParameterName);
        effectiveMaxAccumulatedChange = SanitizeNonNegativeActionParameter(
            requestedMaxAccumulatedChange, maxAccumulatedChange, MaxAccumulatedChangeParameterName);

        bool changed = !hasLoggedEffectiveActionParameters ||
            !Mathf.Approximately(effectiveActionChangeMagnitude, lastLoggedActionChangeMagnitude) ||
            !Mathf.Approximately(effectiveMaxAccumulatedChange, lastLoggedMaxAccumulatedChange);

        if (changed)
        {
            Debug.Log(
                "[NicoAgentReach] Effective incremental joint-control parameters: " +
                $"action_change_magnitude={effectiveActionChangeMagnitude:G6}, " +
                $"max_accumulated_change={effectiveMaxAccumulatedChange:G6}. " +
                "Values are read from ML-Agents EnvironmentParameters at episode reset; " +
                "Inspector fields are the fallback when a YAML key is absent (e.g. standalone ONNX inference).");

            if (effectiveActionChangeMagnitude <= 0f)
            {
                Debug.LogWarning(
                    "[NicoAgentReach] action_change_magnitude is 0. The policy cannot modify its accumulated joint commands.");
            }

            if (effectiveMaxAccumulatedChange <= 0f)
            {
                Debug.LogWarning(
                    "[NicoAgentReach] max_accumulated_change is 0. The accumulated joint commands are clamped to zero.");
            }

            lastLoggedActionChangeMagnitude = effectiveActionChangeMagnitude;
            lastLoggedMaxAccumulatedChange = effectiveMaxAccumulatedChange;
            hasLoggedEffectiveActionParameters = true;
        }
    }

    public override void OnEpisodeBegin()
    {
        episodeSteps = 0;
        noProgressSteps = 0;
        hasReachedTarget = false;
        postReachStepsElapsed = 0;
        episodeMeasurementsStarted = false;
        episodePhysicsStepCount = 0;
        lastStableHoldKinematics = new StableHoldKinematics(false, float.NaN, false, float.NaN, 0f);
        currentEvaluationInitialDistance = float.NaN;
        currentEvaluationTargetWorldPosition = Vector3.zero;

        if (fixedEvaluationRunComplete || runAborted)
            return;

        if (episodeSynchronizationCoroutine != null)
        {
            StopCoroutine(episodeSynchronizationCoroutine);
            episodeSynchronizationCoroutine = null;
        }

        // Pause decision requests while the reset articulation is advanced through
        // a physics tick. This avoids treating a pre-simulation Transform pose as
        // the next episode's initial state.
        DecisionRequester synchronizationRequester = GetComponent<DecisionRequester>();
        decisionRequesterWasEnabledBeforeSynchronization =
            synchronizationRequester != null && synchronizationRequester.enabled;
        if (synchronizationRequester != null)
            synchronizationRequester.enabled = false;

        // Read trainer-supplied action parameters before the new episode starts.
        RefreshActionControlParametersFromEnvironment();

        if (enableFixedEvaluationMode)
        {
            if (fixedEvaluationTargetPositions == null || fixedEvaluationTargetPositions.Count == 0 ||
                fixedEvaluationEpisodesCompleted >= fixedEvaluationTargetPositions.Count)
            {
                AbortAgentRun("Fixed evaluation target sequence is empty or exhausted before the requested episode count.");
                return;
            }

            int targetIndex = fixedEvaluationEpisodesCompleted;
            target.transform.position = fixedEvaluationTargetPositions[targetIndex];
        }
        else
        {
            target.transform.position = targetSpawnManager.GenerateRandomTargetWorldPosition(
                curriculumManager.CurrentRegionFraction);
        }

        // Reset all controlled joints and clear physical-motion history. Evaluators
        // are started only after the synchronization coroutine has crossed a full
        // physics cycle and the reset pose is visible to the transforms.
        jointController.ResetEpisodeJoints();
        ResetTargetMotionForEpisode();
        Physics.SyncTransforms();
        jointController.ResetPhysicalMovementPenaltyBaseline();

        currentEvaluationTargetWorldPosition = target.transform.position;
        previousDistance = 0f;
        bestDistance = float.PositiveInfinity;

        episodeSynchronizationCoroutine = StartCoroutine(SynchronizeEpisodeAfterPhysicsReset());
    }

    private void ResetTargetMotionForEpisode()
    {
        if (target == null)
            return;

        Rigidbody body = target.GetComponentInParent<Rigidbody>();
        if (body == null)
            return;

        // Unity versions expose the linear velocity property under different
        // names. Reflection allows this source to work with both older `velocity`
        // and newer `linearVelocity` APIs without a package-version compile branch.
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public;
        PropertyInfo linearVelocity = body.GetType().GetProperty("linearVelocity", flags);
        if (linearVelocity == null || !linearVelocity.CanWrite || linearVelocity.PropertyType != typeof(Vector3))
            linearVelocity = body.GetType().GetProperty("velocity", flags);
        if (linearVelocity != null && linearVelocity.CanWrite && linearVelocity.PropertyType == typeof(Vector3))
            linearVelocity.SetValue(body, Vector3.zero, null);

        PropertyInfo angularVelocity = body.GetType().GetProperty("angularVelocity", flags);
        if (angularVelocity != null && angularVelocity.CanWrite && angularVelocity.PropertyType == typeof(Vector3))
            angularVelocity.SetValue(body, Vector3.zero, null);

        body.Sleep();
    }

    private IEnumerator SynchronizeEpisodeAfterPhysicsReset()
    {
        // Wait until at least one complete fixed-step/physics cycle has passed,
        // then resume in the following frame after transforms have synchronized.
        yield return new WaitForFixedUpdate();
        yield return null;

        if (runAborted || fixedEvaluationRunComplete || !isActiveAndEnabled)
            yield break;

        BeginSynchronizedEpisodeMeasurements();

        DecisionRequester requester = GetComponent<DecisionRequester>();
        if (requester != null && decisionRequesterWasEnabledBeforeSynchronization)
            requester.enabled = true;

        episodeSynchronizationCoroutine = null;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // 1. Observe the CURRENT PHYSICAL coordinate of every right-hand joint.
        // This includes fixed joints and makes physics-induced deviations observable.
        foreach (ArticulationBody joint in jointController.RightHandJoints)
            sensor.AddObservation(jointController.NormalizeJointCoordinate(joint));

        // 2. Observe accumulated action-change commands for ALL right-hand joints.
        // Fixed joints have no NN command, so their accumulated change is zero.
        float changeScale = Mathf.Max(effectiveMaxAccumulatedChange, 0.0001f);
        foreach (ArticulationBody joint in jointController.RightHandJoints)
        {
            jointController.CurrentJointChanges.TryGetValue(joint, out float accumulatedChange);
            sensor.AddObservation(Mathf.Clamp(accumulatedChange / changeScale, -1f, 1f));
        }

        // 3. Relative target position from the right-hand end effector (3 values).
        sensor.AddObservation(
            target.transform.position - rightHandEffector.transform.position);

        // 4. Optional phase indicator: 0 while approaching, 1 after first reaching.
        if (includePostReachPhaseObservation)
            sensor.AddObservation(hasReachedTarget ? 1f : 0f);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (runAborted || fixedEvaluationRunComplete)
            return;

        int expectedActions = jointController.NNControlledJoints.Count;
        int availableActions = actions.ContinuousActions.Length;
        if (availableActions != expectedActions)
        {
            AbortAgentRun(
                "Continuous-action dimension mismatch: Behavior Parameters supplied " + availableActions +
                " actions, but the initialized controller requires exactly " + expectedActions +
                ". No actions were applied and the run is invalid.");
            return;
        }

        // Actions are ignored until the reset synchronization coroutine has
        // advanced the articulation through a full physics cycle and seeded every
        // per-episode evaluator. No reward or metric consumes pre-sync samples.
        if (!episodeMeasurementsStarted)
            return;

        episodeSteps++;

        // Measure physical movement and the number of physics samples accumulated
        // since the previous Agent decision. The first decision has no preceding
        // within-episode interval and is excluded from timing aggregates.
        float normalizedPhysicalJointMovement =
            jointController.ConsumeNormalizedPhysicalMovementSinceLastDecision(out int physicsSampleCount);
        float physicalJointMotionPenalty =
            (!applyJointMotionPenaltyOnlyAfterReach || hasReachedTarget)
                ? -jointMotionPenaltyWeight * normalizedPhysicalJointMovement
                : 0f;

        if (hasObservedDecisionIntervalThisEpisode)
        {
            physicsSamplesTotalThisEpisode += physicsSampleCount;
            physicsSamplesMinimumThisEpisode = Mathf.Min(physicsSamplesMinimumThisEpisode, physicsSampleCount);
            physicsSamplesMaximumThisEpisode = Mathf.Max(physicsSamplesMaximumThisEpisode, physicsSampleCount);
            decisionSampleCountThisEpisode++;
        }
        else
        {
            hasObservedDecisionIntervalThisEpisode = true;
        }

        float smoothnessSum = 0f;
        float movementSum = 0f;
        int controlledJointCount = 0;

        // A dimension mismatch has already aborted the run, so every expected
        // action is consumed. There is deliberately no Mathf.Min truncation.
        for (int i = 0; i < expectedActions; i++)
        {
            ArticulationBody joint = jointController.NNControlledJoints[i];
            float action = Mathf.Clamp(actions.ContinuousActions[i], -1f, 1f);

            float previousChange = jointController.CurrentJointChanges[joint];
            jointController.CurrentJointChanges[joint] = Mathf.Clamp(
                previousChange + action * effectiveActionChangeMagnitude,
                -effectiveMaxAccumulatedChange,
                effectiveMaxAccumulatedChange);

            float newTarget = Mathf.Clamp(
                joint.xDrive.target + jointController.CurrentJointChanges[joint],
                joint.xDrive.lowerLimit,
                joint.xDrive.upperLimit);
            jointController.SetJointTarget(joint, newTarget);

            float normalizer = Mathf.Max(effectiveMaxAccumulatedChange, 0.0001f);
            smoothnessSum += Mathf.Abs(jointController.CurrentJointChanges[joint] - previousChange) / normalizer;
            movementSum += Mathf.Abs(jointController.CurrentJointChanges[joint]) / normalizer;
            controlledJointCount++;
        }

        float jointNormalizer = Mathf.Max(controlledJointCount, 1);
        float smoothnessPenalty = -smoothnessWeight * smoothnessSum / jointNormalizer;
        float movementPenalty = -movementWeight * movementSum / jointNormalizer;

        float distance = Vector3.Distance(
            rightHandEffector.transform.position, target.transform.position);
        float progressReward = 0f;
        float proximityPenalty;
        float successReward = 0f;

        if (!hasReachedTarget)
        {
            progressReward = progressWeight * (previousDistance - distance);
            proximityPenalty = -distancePenaltyWeight * distance;

            if (distance <= reachDistance)
            {
                reachingSmoothnessEvaluator.StopSampling(
                    true,
                    rightHandEffector.transform.position,
                    Time.fixedTime);
                hasReachedTarget = true;
                postReachStepsElapsed = 0;
                if (enableFixedEvaluationMode && jointMovementEvaluator != null)
                    jointMovementEvaluator.BeginPostReachPhase();
                if (swivelAngleEvaluator != null)
                    swivelAngleEvaluator.MarkReached(Time.fixedTime);
                successReward = reachBonus;

                Debug.Log(
                    $"[NicoAgentReach] First reach event at decision {episodeSteps}. Continuing NN control for " +
                    postReachSteps + " additional decisions.");
            }
        }
        else
        {
            proximityPenalty = -postReachDistancePenaltyWeight * distance;
            postReachStepsElapsed++;
        }

        AddReward(
            progressReward + proximityPenalty + successReward +
            smoothnessPenalty + movementPenalty + physicalJointMotionPenalty);
        previousDistance = distance;

        if (enableFixedEvaluationMode && fixedEvaluationCsvLogger != null)
        {
            fixedEvaluationCsvLogger.RecordJointCommandSample(
                episodeSteps,
                hasReachedTarget,
                postReachStepsElapsed,
                jointController,
                effectiveMaxAccumulatedChange);
        }

        if (hasReachedTarget)
        {
            if (postReachSteps <= 0)
            {
                FinishEpisode(distance <= reachDistance);
                return;
            }

            if (postReachStepsElapsed >= postReachSteps)
            {
                // Terminal proximity is an endpoint metric only. Stable-hold success
                // is reported independently and is not substituted by this value.
                FinishEpisode(distance <= reachDistance);
                return;
            }
        }
        else
        {
            if (distance < bestDistance - noProgressEpsilon)
            {
                bestDistance = distance;
                noProgressSteps = 0;
            }
            else
            {
                noProgressSteps++;
            }

            if (noProgressSteps >= noProgressStepsToEndEpisode)
            {
                FinishEpisode(false);
                return;
            }
        }

        if (!hasReachedTarget && episodeSteps >= maxEpisodeSteps)
        {
            FinishEpisode(false);
            return;
        }
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        ActionSegment<float> continuousActions = actionsOut.ContinuousActions;
        for (int i = 0; i < continuousActions.Length; i++)
            continuousActions[i] = 0f;
    }

    // ---------------------------------------------------------------------
    // EPISODE COMPLETION AND REPORTING
    // ---------------------------------------------------------------------

    private void FinishEpisode(bool terminalProximityAtEpisodeEnd)
    {
        if (!episodeMeasurementsStarted)
        {
            AbortAgentRun("Episode ended before synchronized measurements were initialized.");
            return;
        }

        // Stop an incomplete reaching trajectory without marking it as reached.
        reachingSmoothnessEvaluator.StopSampling(
            hasReachedTarget,
            rightHandEffector.transform.position,
            Time.fixedTime);

        ReachingSmoothnessMetrics smoothnessMetrics = reachingSmoothnessEvaluator.CalculateMetrics();
        StableHoldMetrics stableHoldMetrics = stableHoldEvaluator.GetMetrics(lastStableHoldKinematics);
        List<JointMovementMetric> jointMovementMetrics = null;
        SwivelAngleMetrics swivelMetrics = null;
        List<SwivelAngleSample> swivelSamples = null;

        if (enableFixedEvaluationMode)
        {
            jointMovementEvaluator.StopSampling();
            jointMovementMetrics = jointMovementEvaluator.GetMetrics();

            if (swivelAngleEvaluator != null)
            {
                swivelAngleEvaluator.StopSampling(Time.fixedTime);
                swivelMetrics = swivelAngleEvaluator.GetMetrics();
                swivelSamples = swivelAngleEvaluator.GetSamples();
            }
        }

        float averagePhysicsSamples = decisionSampleCountThisEpisode > 0
            ? physicsSamplesTotalThisEpisode / (float)decisionSampleCountThisEpisode
            : float.NaN;
        EvaluationMetricsReporter.ReportEpisode(
            stableHoldMetrics, smoothnessMetrics, terminalProximityAtEpisodeEnd, averagePhysicsSamples);

        if (enableFixedEvaluationMode)
        {
            if (fixedEvaluationCsvLogger == null)
            {
                AbortAgentRun("Fixed evaluation logger is unavailable at episode completion; results cannot be certified.");
                return;
            }

            int episodeNumber = fixedEvaluationEpisodesCompleted + 1;
            if (fixedEvaluationCsvLogger != null)
            {
                int minimumPhysicsSamples = decisionSampleCountThisEpisode > 0
                    ? physicsSamplesMinimumThisEpisode
                    : -1;
                int maximumPhysicsSamples = decisionSampleCountThisEpisode > 0
                    ? physicsSamplesMaximumThisEpisode
                    : -1;

                bool writeSucceeded = fixedEvaluationCsvLogger.WriteEpisode(
                    episodeNumber,
                    currentEvaluationTargetWorldPosition,
                    currentEvaluationInitialDistance,
                    episodeSteps,
                    terminalProximityAtEpisodeEnd,
                    GetCumulativeReward(),
                    stableHoldMetrics,
                    smoothnessMetrics,
                    Time.fixedDeltaTime,
                    Time.timeScale,
                    evaluationPositionTolerance,
                    evaluationVelocityTolerance,
                    evaluationAccelerationTolerance,
                    requireVelocityCondition,
                    requireAccelerationCondition,
                    evaluationHoldSteps,
                    reachDistance,
                    postReachSteps,
                    maxEpisodeSteps,
                    effectiveActionChangeMagnitude,
                    effectiveMaxAccumulatedChange,
                    averagePhysicsSamples,
                    minimumPhysicsSamples,
                    maximumPhysicsSamples,
                    jointMovementMetrics,
                    swivelMetrics,
                    swivelSamples);

                if (!writeSucceeded || !fixedEvaluationCsvLogger.IsHealthy)
                {
                    AbortAgentRun("Episode " + episodeNumber + " could not be fully written. " +
                                  fixedEvaluationCsvLogger.FailureMessage);
                    return;
                }
            }

            fixedEvaluationEpisodesCompleted++;
            Debug.Log(
                $"[NicoEvaluation] Completed episode {fixedEvaluationEpisodesCompleted}/" +
                $"{Mathf.Max(1, fixedEvaluationEpisodeCount)}. " +
                $"FirstReach={smoothnessMetrics.ReachedTarget}, TerminalProximity={terminalProximityAtEpisodeEnd}, " +
                $"N-step stable success={stableHoldMetrics.Success}, " +
                $"Gaussian speed similarity valid={smoothnessMetrics.GaussianSpeedProfileSimilarityValid}, " +
                $"score={smoothnessMetrics.GaussianSpeedProfileSimilarity01:F4}.");

            if (fixedEvaluationEpisodesCompleted >= Mathf.Max(1, fixedEvaluationEpisodeCount))
            {
                if (fixedEvaluationCsvLogger != null &&
                    !fixedEvaluationCsvLogger.Complete(fixedEvaluationEpisodesCompleted))
                {
                    AbortAgentRun("Evaluation summary could not be completed: " + fixedEvaluationCsvLogger.FailureMessage);
                    return;
                }

                fixedEvaluationRunComplete = true;
                Debug.Log(
                    "[NicoEvaluation] Fixed evaluation completed. Agent and DecisionRequester disabled. " +
                    "Episode, summary, metadata, joint-command, swivel-profile, and failure-marker paths are reported above.");
                DecisionRequester decisionRequester = GetComponent<DecisionRequester>();
                if (decisionRequester != null)
                    decisionRequester.enabled = false;
                enabled = false;
                return;
            }
        }
        else
        {
            // Curriculum progression now uses the new four-condition N-consecutive
            // stable-hold definition, never first reach or endpoint proximity.
            curriculumManager.RecordEpisodeResult(
                stableHoldMetrics.Success,
                enableCurriculumProgression,
                successWindowSize,
                successRateToUnlockNextRegion);
        }

        EndEpisode();
    }

    // ---------------------------------------------------------------------
    // DIAGNOSTIC LOGGING
    // ---------------------------------------------------------------------

    private void LogJointConfiguration()
    {
        Debug.Log("[NicoAgentReach] Right-hand joint configuration:");

        foreach (ArticulationBody joint in jointController.RightHandJoints)
        {
            if (jointController.TryGetFixedTarget(joint, out float fixedTarget))
            {
                Debug.Log($"[NicoAgentReach] {joint.name}: FIXED drive target = {fixedTarget:F2}");
            }
            else
            {
                int actionIndex = jointController.NNControlledJoints.IndexOf(joint);
                Debug.Log($"[NicoAgentReach] {joint.name}: NN continuous action = {actionIndex}");
            }
        }

        int expectedObservations = jointController.RightHandJoints.Count * 2 + 3 +
            (includePostReachPhaseObservation ? 1 : 0);
        Debug.Log(
            $"[NicoAgentReach] Right-hand joints: {jointController.RightHandJoints.Count}; " +
            $"fixed: {jointController.FixedJointCount}; NN-controlled: {jointController.NNControlledJoints.Count}. " +
            $"Expected Behavior Parameters: {expectedObservations} vector observations, " +
            $"{jointController.NNControlledJoints.Count} continuous actions.");
    }

    private void LogSpawnVolumeConfiguration()
    {
        Debug.Log(
            "[NicoAgentReach] TargetSpawnVolume ready. " +
            $"Valid target-pivot range in volume-local coordinates: min={targetSpawnManager.ValidTargetPivotMinLocal}, " +
            $"max={targetSpawnManager.ValidTargetPivotMaxLocal}. " +
            $"Spawn volume BoxCollider enabled={targetSpawnManager.SpawnVolumeCollider.enabled} (it may remain disabled).");

        for (int i = 0; i < curriculumRegionFractions.Count; i++)
        {
            Debug.Log(
                $"[NicoAgentReach] Curriculum region {i + 1}/{curriculumRegionFractions.Count}: " +
                $"fraction={curriculumRegionFractions[i]}");
        }
    }

    // ---------------------------------------------------------------------
    // SCENE VIEW GIZMOS
    // ---------------------------------------------------------------------

    private void OnDrawGizmosSelected()
    {
        if (targetSpawnVolume == null)
            return;

        BoxCollider volumeCollider = targetSpawnVolume.GetComponent<BoxCollider>();
        if (volumeCollider == null)
            return;

        Matrix4x4 previousMatrix = Gizmos.matrix;
        Color previousColor = Gizmos.color;
        Gizmos.matrix = targetSpawnVolume.transform.localToWorldMatrix;

        Gizmos.color = Color.cyan;
        Gizmos.DrawWireCube(volumeCollider.center, volumeCollider.size);

        if (curriculumRegionFractions != null && curriculumRegionFractions.Count > 0)
        {
            int stageIndex = Application.isPlaying && curriculumManager != null
                ? Mathf.Clamp(curriculumManager.UnlockedStageCount - 1, 0, curriculumRegionFractions.Count - 1)
                : 0;

            Vector3 fraction = curriculumRegionFractions[stageIndex];
            Gizmos.color = Color.yellow;

            if (targetSpawnManager != null && targetSpawnManager.SpawnVolumeGeometryReady)
            {
                Vector3 regionHalfRange = Vector3.Scale(
                    targetSpawnManager.ValidTargetPivotHalfRangeLocal,
                    fraction);
                Gizmos.DrawWireCube(
                    targetSpawnManager.ValidTargetPivotCenterLocal,
                    regionHalfRange * 2f);
            }
            else
            {
                Gizmos.DrawWireCube(
                    volumeCollider.center,
                    Vector3.Scale(volumeCollider.size, fraction));
            }
        }

        Gizmos.matrix = previousMatrix;
        Gizmos.color = previousColor;
    }
}
