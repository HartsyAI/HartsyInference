using HartsyInference.Core.Configuration;
using HartsyInference.Cuda.Profiling;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The per-op profile dump (<c>diagnostics.profileOut</c>): a path that is a directory (an output folder named as the profile base) writes inside it instead of failing the
/// backend's dispose-time dump, a path in a folder that does not exist is created, and a write that cannot succeed is logged, not thrown.</summary>
public sealed class NvtxProfileDumpTests
{
    private static void Record()
    {
        NvtxRange.ResetProfile();
        KnobStore.Set(EngineKnobs.Profile, true);
        using (NvtxRange.Push("TestOp")) { }
    }

    [Fact]
    public void ADirectoryPathWritesTheTableInsideIt()
    {
        string directory = Path.Combine(Path.GetTempPath(), $"profile-dir-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            Record();
            NvtxRange.DumpProfile(directory);

            string written = Path.Combine(directory, NvtxRange.DirectoryProfileFileName);
            Assert.True(File.Exists(written));
            Assert.Contains("TestOp", File.ReadAllText(written));
        }
        finally
        {
            KnobStore.ResetOverrides();
            NvtxRange.ResetProfile();
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void AFilePathInAFolderThatDoesNotExistIsCreatedAndAnUnwritablePathDoesNotThrow()
    {
        string root = Path.Combine(Path.GetTempPath(), $"profile-new-{Guid.NewGuid():N}");
        try
        {
            Record();
            string file = Path.Combine(root, "nested", "prof.sampling");
            NvtxRange.DumpProfile(file);
            Assert.Contains("TestOp", File.ReadAllText(file));

            // A file where a parent folder should be: the write fails and is logged, not thrown.
            string blocker = Path.Combine(root, "blocker");
            File.WriteAllText(blocker, "x");
            NvtxRange.DumpProfile(Path.Combine(blocker, "prof.txt"));
        }
        finally
        {
            KnobStore.ResetOverrides();
            NvtxRange.ResetProfile();
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }
}
