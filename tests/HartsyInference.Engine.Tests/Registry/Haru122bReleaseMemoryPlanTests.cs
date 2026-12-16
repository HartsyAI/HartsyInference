using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The memory plan of the 160-expert release against the real GGUF headers (<c>HARU122B_HEADERS</c>, the same sparse stand-ins the audio tests read): the file
/// sizes the pins promise, the expert bytes the plan counts, and the dense part it subtracts. Opt-in; <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> makes a missing folder a failure.</summary>
public sealed class Haru122bReleaseMemoryPlanTests(ITestOutputHelper output)
{
    private static string? Folder()
    {
        string? dir = Environment.GetEnvironmentVariable("HARU122B_HEADERS");
        if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
        {
            return dir;
        }
        Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARU122B_HEADERS does not name the release's header folder.");
        return null;
    }

    private static string Find(string dir, string name) =>
        Directory.EnumerateFiles(dir, Path.GetFileName(name), SearchOption.AllDirectories).FirstOrDefault() ?? throw new FileNotFoundException($"{name} is not under {dir}");

    [Fact]
    public void TheReleaseFiles_HaveTheSizesTheMemoryPlanCountsWith()
    {
        if (Folder() is not string dir) return;
        Haru122bModel.Release release = Haru122bModel.Parse("160e");
        long first = new FileInfo(Find(dir, release.FirstShard.Name)).Length, second = new FileInfo(Find(dir, release.SecondShard.Name)).Length;
        Assert.Equal(release.GgufBytes, first + second);
        long speech = new FileInfo(Find(dir, release.Audio.Name)).Length + new FileInfo(Find(dir, "codec.safetensors")).Length;
        Assert.Equal(Haru122bModel.SpeechFileBytes, speech);
    }

    [Fact]
    public void TheExpertBytes_AreWhatTheTensorHeadersHold_AndTheDensePartIsWhatIsLeft()
    {
        if (Folder() is not string dir) return;
        Haru122bModel.Release release = Haru122bModel.Parse("160e");
        using GgufLoader gguf = new();
        gguf.Load(Find(dir, release.FirstShard.Name));
        long experts = 0, dense = 0;
        foreach (GgufTensorDescriptor d in gguf.Descriptors.Values)
        {
            long bytes = d.DType.ComputeByteCount(d.Shape.ElementCount);
            if (d.Name.EndsWith("_exps.weight", StringComparison.Ordinal))
            {
                experts += bytes;
            }
            else
            {
                dense += bytes;
            }
        }
        output.WriteLine($"{gguf.Descriptors.Count} tensors; experts {experts / 1073741824.0:F2} GiB, everything else {dense / 1073741824.0:F2} GiB");
        Assert.Equal(1215, gguf.Descriptors.Count);
        Assert.Equal(Haru122bModel.ExpertBytes(release), experts);
        // What the plan calls dense is the file less the experts; the header, the alignment and the per-expert scales are the small remainder.
        long planned = release.GgufBytes - Haru122bModel.ExpertBytes(release);
        Assert.InRange(dense, planned - (planned / 100), planned);
    }

    [Fact]
    public void ThePlan_RefusesA12GbCard_AndAcceptsA24GbOne()
    {
        if (Folder() is null) return;
        Haru122bModel.Release release = Haru122bModel.Parse("160e");
        Assert.Throws<NotSupportedException>(() => Haru122bModel.CheckDeviceMemory(release, 12L << 30, "CUDA"));
        Haru122bModel.CheckDeviceMemory(release, 24L << 30, "CUDA");
        output.WriteLine($"minimum device memory {Haru122bModel.MinimumDeviceBytes(release) / 1073741824.0:F2} GiB");
    }
}
