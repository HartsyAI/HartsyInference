using System.Text.Json;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Utilities;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary><see cref="TorchCudaNoise"/> against torch's own CUDA <c>randn</c> (<c>Fixtures/torch_cuda_randn_fixture.json</c>, written by <c>tools/rmbg3-parity/dump_cuda_randn.py</c> on an RTX 3060: 28
/// multiprocessors of 1,536 threads, torch 2.7.1): the first draw of <c>torch.Generator("cuda").manual_seed(0)</c> for four shapes (the two large ones launch fewer blocks than the grid-stride
/// layout needs, so they exercise the per-card layout), and a second draw from the same generator. The bound is float32 rounding of the device's <c>sincosf</c> and <c>logf</c> (measured 2.3e-6).</summary>
public sealed class TorchCudaNoiseTests(ITestOutputHelper output)
{
    private const double Bound = 5e-6;
    private static readonly string FixturePath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "torch_cuda_randn_fixture.json");
    private static readonly Lazy<JsonDocument> Fixture = new(() => JsonDocument.Parse(File.ReadAllText(FixturePath)));

    private static TorchCudaNoise.Geometry CardOfTheFixture() => new(
        Fixture.Value.RootElement.GetProperty("multiProcessorCount").GetInt32(), Fixture.Value.RootElement.GetProperty("maxThreadsPerMultiProcessor").GetInt32());

    public static IEnumerable<object[]> Cases() =>
        Fixture.Value.RootElement.GetProperty("cases").EnumerateArray().Select(c => new object[] { c.GetProperty("name").GetString()! });

    private static JsonElement Case(string name) =>
        Fixture.Value.RootElement.GetProperty("cases").EnumerateArray().Single(c => c.GetProperty("name").GetString() == name);

    private static TensorShape Shape(JsonElement c) => new(c.GetProperty("shape").EnumerateArray().Select(v => (long)v.GetInt32()).ToArray());

    private static double Worst(IEnumerable<float> engine, JsonElement reference) =>
        engine.Zip(reference.EnumerateArray().Select(v => v.GetDouble()), (e, r) => Math.Abs(e - r)).Max();

    [Theory]
    [MemberData(nameof(Cases))]
    public void FirstDraw_MatchesTorchCudaRandn(string name)
    {
        JsonElement c = Case(name);
        using Tensor noise = TorchCudaNoise.Randn(Shape(c), 0, CardOfTheFixture());
        float[] v = noise.AsReadOnlySpan<float>().ToArray();
        int stride = c.GetProperty("stride").GetInt32();
        double head = Worst(v.Take(32), c.GetProperty("head"));
        double tail = Worst(v.Skip(v.Length - 32), c.GetProperty("tail"));
        double sampled = Worst(v.Where((_, i) => i % stride == 0), c.GetProperty("sampled"));
        double sum = Math.Abs(v.Sum(x => (double)x) - c.GetProperty("sum").GetDouble());
        output.WriteLine($"{name}: {v.Length} values, worst difference head {head:E1}, tail {tail:E1}, sampled {sampled:E1}, sum {sum:E1}");
        Assert.Equal(c.GetProperty("numel").GetInt32(), v.Length);
        Assert.True(head < Bound && tail < Bound && sampled < Bound, $"head {head:E2}, tail {tail:E2}, sampled {sampled:E2}");
        Assert.True(sum < 0.05, $"sum differs by {sum:E2}");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void SecondDraw_ContinuesTheGeneratorsCounter(string name)
    {
        JsonElement c = Case(name);
        TorchCudaNoise.Stream stream = new(0, CardOfTheFixture());
        using Tensor first = stream.Randn(Shape(c));
        using Tensor second = stream.Randn(new TensorShape(1, 32, 16, 16));
        double worst = Worst(second.AsReadOnlySpan<float>().ToArray().Take(32), c.GetProperty("secondDrawHead"));
        Assert.True(worst < Bound, $"second draw head differs by {worst:E2}");
    }

    [Fact]
    public void ALargeTensorOnABiggerCard_IsALayoutOfItsOwn()
    {
        // torch's CUDA launch is capped by the card: the same seed and shape give another tensor on a card with more multiprocessors.
        TensorShape shape = Shape(Case("trained_1x32x108x144"));
        using Tensor small = TorchCudaNoise.Randn(shape, 0, CardOfTheFixture());
        using Tensor large = TorchCudaNoise.Randn(shape, 0, new TorchCudaNoise.Geometry(142, 1536));
        Assert.NotEqual(small.AsReadOnlySpan<float>().ToArray(), large.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void ASmallTensor_IsTheSameOnEveryCard()
    {
        // 8,192 values launch 32 blocks, under every card's cap: the draw does not depend on the geometry.
        TensorShape shape = Shape(Case("small_1x32x16x16"));
        using Tensor a = TorchCudaNoise.Randn(shape, 0, new TorchCudaNoise.Geometry(28, 1536));
        using Tensor b = TorchCudaNoise.Randn(shape, 0, new TorchCudaNoise.Geometry(142, 1536));
        Assert.Equal(a.AsReadOnlySpan<float>().ToArray(), b.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void AGeometryWithoutMultiprocessors_IsRefused() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new TorchCudaNoise.Stream(0, new TorchCudaNoise.Geometry(0, 1536)));

    [Fact]
    public void SavedNoise_UsesTheSeededDrawOnlyWhenNoFileIsSet()
    {
        int draws = 0;
        Tensor Draw(TensorShape shape, int seed)
        {
            draws++;
            return TorchCudaNoise.Randn(shape, seed, CardOfTheFixture());
        }
        TensorShape small = new(1, 32, 16, 16);
        using Tensor viaDraw = SavedNoise.Create(EngineKnobs.Fibo2NoiseNpy, null, small, 0, "Test", Draw);
        Assert.Equal(1, draws);
        using Tensor direct = TorchCudaNoise.Randn(small, 0, CardOfTheFixture());
        Assert.Equal(direct.AsReadOnlySpan<float>().ToArray(), viaDraw.AsReadOnlySpan<float>().ToArray());
        using Tensor engineOwn = SavedNoise.Create(EngineKnobs.Fibo2NoiseNpy, null, small, 0, "Test");
        Assert.NotEqual(direct.AsReadOnlySpan<float>().ToArray(), engineOwn.AsReadOnlySpan<float>().ToArray());
    }
}
