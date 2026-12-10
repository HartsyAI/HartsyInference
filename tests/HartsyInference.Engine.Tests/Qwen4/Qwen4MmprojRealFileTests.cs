using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.Engine.Tests.Qwen4;

/// <summary>The real Qwen4-35B-A3B mmproj (<c>QWEN4_MMPROJ_PATH</c>; the path is never written into the repository) through the reused
/// <see cref="Qwen3VlEncoder"/> on the CPU: the tower loads, a 256x256 image becomes an 8x8 merged grid of 64 rows in the trunk's 2048 width,
/// all finite. Skipped, never passed, when the variable is unset or names no file.</summary>
[Trait("Category", "Integration")]
public sealed class Qwen4MmprojRealFileTests
{
    private const int TrunkHidden = 2048;

    [MmprojFact]
    public void RealMmproj_EncodesAnImageIntoTrunkWidthRows()
    {
        string path = Environment.GetEnvironmentVariable("QWEN4_MMPROJ_PATH")!;
        using IBackend cpu = new CpuBackend();
        using Qwen3VlEncoder tower = Qwen3VlEncoder.Load(path);
        Assert.Equal((16, 2, 27, 1152), (tower.PatchSize, tower.Merge, tower.NumLayers, tower.Hidden));
        byte[] rgb = new byte[256 * 256 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i / 3 % 256) ^ (i / 768));
        using Tensor pixels = tower.PreprocessImage(rgb, 256, 256);

        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(cpu, tower, pixels, tower.PatchSize, tower.Merge);

        Assert.Equal((8, 8, 64, TrunkHidden), (features.Grid.H, features.Grid.W, features.Tokens, features.Hidden));
        Assert.All(features.Rows, v => Assert.True(float.IsFinite(v)));
        Assert.True(Qwen3VlEncoder.EstimateDeviceBytes(path) > 447_000_000L * sizeof(float), "the device estimate does not cover the F32 tower");
    }

    private sealed class MmprojFactAttribute : FactAttribute
    {
        public MmprojFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable("QWEN4_MMPROJ_PATH");
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                Skip = "SKIPPED: QWEN4_MMPROJ_PATH is unset or not an existing file; the real mmproj check did not run.";
        }
    }
}
