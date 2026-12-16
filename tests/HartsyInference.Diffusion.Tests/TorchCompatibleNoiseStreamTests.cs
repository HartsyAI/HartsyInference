using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The stateful torch-compatible noise stream against a run of <c>torch.randn</c> draws from one seeded CPU generator (<c>dump_torch_noise_stream.py</c>):
/// each draw continues the stream, including draws whose element count is not a multiple of 16. Reseeding per draw gives different values from the second
/// draw on, which is what <see cref="ReseedingPerDrawDiffersFromTheSecondDraw"/> pins.</summary>
public sealed class TorchCompatibleNoiseStreamTests
{
    private const float Tolerance = 2e-6f;

    private static (long Seed, List<(long[] Shape, float[] Values)> Draws) Load()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "torch_noise_stream.json")));
        List<(long[], float[])> draws = [];
        foreach (JsonElement draw in document.RootElement.GetProperty("draws").EnumerateArray())
        {
            long[] shape = [.. draw.GetProperty("shape").EnumerateArray().Select(e => e.GetInt64())];
            float[] values = [.. draw.GetProperty("values").EnumerateArray().Select(e => (float)e.GetDouble())];
            draws.Add((shape, values));
        }
        return (document.RootElement.GetProperty("seed").GetInt64(), draws);
    }

    [Fact]
    public void EachDrawContinuesTheStreamLikeTorch()
    {
        (long seed, List<(long[] Shape, float[] Values)> draws) = Load();
        TorchCompatibleNoise.Stream stream = new(seed);
        for (int i = 0; i < draws.Count; i++)
        {
            using Tensor noise = stream.Randn(new TensorShape(draws[i].Shape));
            ReadOnlySpan<float> actual = noise.AsReadOnlySpan<float>();
            Assert.Equal(draws[i].Values.Length, actual.Length);
            float max = 0f;
            for (int k = 0; k < actual.Length; k++) max = Math.Max(max, Math.Abs(actual[k] - draws[i].Values[k]));
            Assert.True(max <= Tolerance, $"draw {i}: max abs error {max:E3} exceeds {Tolerance:E0}.");
        }
    }

    [Fact]
    public void ReseedingPerDrawDiffersFromTheSecondDraw()
    {
        (long seed, List<(long[] Shape, float[] Values)> draws) = Load();
        using Tensor first = TorchCompatibleNoise.Randn(new TensorShape(draws[0].Shape), seed);
        using Tensor second = TorchCompatibleNoise.Randn(new TensorShape(draws[1].Shape), seed + 1);
        Assert.Equal(draws[0].Values[0], first.AsReadOnlySpan<float>()[0], 6);
        Assert.NotEqual(draws[1].Values[0], second.AsReadOnlySpan<float>()[0], 3);
    }

    [Fact]
    public void ARunOfFewerThanSixteenElementsIsRefused()
    {
        TorchCompatibleNoise.Stream stream = new(1);
        Assert.Throws<ArgumentOutOfRangeException>(() => stream.Randn(new TensorShape([1L, 3, 2])));
    }
}
