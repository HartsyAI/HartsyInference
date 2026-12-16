using HartsyInference.ThreeD.Models.CoLa3D;

namespace HartsyInference.ThreeD.Tests;

/// <summary>A <see cref="FactAttribute"/> reported as <i>skipped</i> when the UniRig checkpoint at <c>relativePath</c> is not under <c>HARTSY_UNIRIG_DIR</c> (or <c>Models/3D/unirig</c>).
/// xunit 2.x has no runtime skip, so the skip is set at discovery. With <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> it is never skipped: the test runs and its own assertion fails on the missing file.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class UniRigCheckpointFactAttribute : FactAttribute
{
    public UniRigCheckpointFactAttribute(string relativePath)
    {
        if (!CheckpointLocator.Required && CheckpointLocator.UniRig(relativePath) is null)
        {
            Skip = $"SKIPPED: the UniRig checkpoint {relativePath} is not under HARTSY_UNIRIG_DIR or Models/3D/unirig; the real-weight check did not run.";
        }
    }
}

/// <summary>A <see cref="TheoryAttribute"/> for CoLa3D's three q20 decomposers, reported as <i>skipped</i> unless all three (the theory's rows) are in <c>Models/CoLa3D</c>; never skipped under <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c>.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CoLa3DDecomposerTheoryAttribute : TheoryAttribute
{
    public CoLa3DDecomposerTheoryAttribute()
    {
        foreach (CoLa3DConfig.QuerySourceKind source in Enum.GetValues<CoLa3DConfig.QuerySourceKind>())
        {
            string file = CoLa3DCheckpointConverter.DecomposerFileName(source);
            if (!CheckpointLocator.Required && CheckpointLocator.CoLa3D(file) is null)
            {
                Skip = $"SKIPPED: {file} is not in Models/CoLa3D; the real-weight check did not run.";
                return;
            }
        }
    }
}

/// <summary>A <see cref="FactAttribute"/> reported as <i>skipped</i> when <c>fileName</c> is not in <c>Models/CoLa3D</c>; never skipped under <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c>.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CoLa3DCheckpointFactAttribute : FactAttribute
{
    public CoLa3DCheckpointFactAttribute(string fileName)
    {
        if (!CheckpointLocator.Required && CheckpointLocator.CoLa3D(fileName) is null)
        {
            Skip = $"SKIPPED: {fileName} is not in Models/CoLa3D; the real-weight check did not run.";
        }
    }
}
