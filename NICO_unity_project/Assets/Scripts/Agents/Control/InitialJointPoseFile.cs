using System;
using System.Collections.Generic;

/// <summary>
/// JSON data model for an optional file-driven initial articulation pose.
/// JsonUtility requires serializable fields rather than auto-properties.
/// </summary>
[Serializable]
public sealed class InitialJointPoseFileData
{
    public List<InitialJointPoseEntry> joints = new List<InitialJointPoseEntry>();
}

/// <summary>
/// One initial joint drive target. Revolute joints use degrees; prismatic joints use meters.
/// </summary>
[Serializable]
public sealed class InitialJointPoseEntry
{
    public string jointName;
    public float targetValue;
    public string unit;
}
