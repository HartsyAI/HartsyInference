using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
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

    /// <summary>The mmproj tower against the checkpoint's own safetensors tower (<c>QWEN4_HF_DIR</c>, the released folder with its
    /// <c>config.json</c>; <see cref="Qwen4VisionTower"/>, which matches transformers on the tiny fixture) on one 256x256 image. The mmproj is
    /// Q8_0, so the bound is on direction, stated before the run: every row's cosine similarity at least 0.99.</summary>
    [MmprojFact(hfDirectory: true)]
    public void RealMmproj_MatchesTheSafetensorsTower()
    {
        string path = Environment.GetEnvironmentVariable("QWEN4_MMPROJ_PATH")!;
        string dir = Environment.GetEnvironmentVariable("QWEN4_HF_DIR")!;
        using IBackend cpu = new CpuBackend();
        byte[] rgb = new byte[256 * 256 * 3];
        for (int y = 0; y < 256; y++)
            for (int x = 0; x < 256; x++)
            {
                int at = (y * 256 + x) * 3;
                rgb[at] = (byte)x;
                rgb[at + 1] = (byte)y;
                rgb[at + 2] = (byte)((x * 7 + y * 3) & 255);
            }

        Qwen4ImageFeatures mmproj;
        using (Qwen3VlEncoder tower = Qwen3VlEncoder.Load(path))
        using (Tensor pixels = tower.PreprocessImage(rgb, 256, 256))
            mmproj = Qwen4VisionInput.Encode(cpu, tower, pixels, tower.PatchSize, tower.Merge);

        Qwen4ImageFeatures reference;
        float[] unit = new float[rgb.Length];
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < 256 * 256; i++) unit[c * 256 * 256 + i] = rgb[i * 3 + c] / 255f;
        using (Qwen35VisionTower raw = Qwen35VisionTower.Resolve(null, dir, Path.Combine(dir, "config.json"), "qwen4")
            ?? throw new InvalidOperationException($"{dir} holds no vision tower."))
        using (Qwen4VisionTower tower = new(raw))
        using (Tensor pixels = HostMath.Tensor(unit, 1, 3, 256, 256))
            reference = Qwen4VisionInput.Encode(cpu, tower, pixels, 16, 2);

        Assert.Equal(reference.Grid, mmproj.Grid);
        double worst = 1, sum = 0;
        for (int r = 0; r < reference.Tokens; r++)
        {
            double cos = Cosine(reference.Rows.AsSpan(r * TrunkHidden, TrunkHidden), mmproj.Rows.AsSpan(r * TrunkHidden, TrunkHidden));
            worst = Math.Min(worst, cos);
            sum += cos;
        }
        Console.WriteLine($"mmproj vs safetensors tower: row cosine min {worst:F5}, mean {sum / reference.Tokens:F5} over {reference.Tokens} rows.");
        Assert.True(worst >= 0.99, $"the mmproj tower's rows drift from the safetensors tower: worst row cosine {worst:F5}");
    }

    private static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / Math.Sqrt(na * nb);
    }

    private sealed class MmprojFactAttribute : FactAttribute
    {
        public MmprojFactAttribute(bool hfDirectory = false)
        {
            string? path = Environment.GetEnvironmentVariable("QWEN4_MMPROJ_PATH");
            string? dir = Environment.GetEnvironmentVariable("QWEN4_HF_DIR");
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                Skip = "SKIPPED: QWEN4_MMPROJ_PATH is unset or not an existing file; the real mmproj check did not run.";
            else if (hfDirectory && (string.IsNullOrWhiteSpace(dir) || !File.Exists(Path.Combine(dir, "config.json"))))
                Skip = "SKIPPED: QWEN4_HF_DIR is unset or holds no config.json; the tower comparison did not run.";
        }
    }
}
