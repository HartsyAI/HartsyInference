using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Request boundaries must fail before a checkpoint is opened or any frame is emitted.</summary>
public sealed class PixRendererServiceTests
{
    private static readonly byte[] Frame = new byte[1280 * 704 * 3];

    [Theory]
    [InlineData(1, 0)]
    [InlineData(2, 0.25f)]
    [InlineData(9, 0.5f)]
    [InlineData(120, 1)]
    [InlineData(161, 1)]
    public void ValidClipAcceptsPartialFinalGroups(int count, float strength)
    {
        PixRendererRequest request = Clip(count) with { Strength = strength };
        PixRendererService.Validate(request);
        PixRendererService.Validate(request with { FirstFrame = Frame });
        PixRendererService.Validate(request with { Appearance = Frame });
    }

    [Fact]
    public void InvalidFrameAndReferenceContractsFail()
    {
        Assert.Throws<ArgumentException>(() => PixRendererService.Validate(Clip(0)));
        Assert.Throws<ArgumentException>(() => PixRendererService.Validate(Clip(162)));
        PixRendererRequest request = Clip(13);
        Assert.Throws<ArgumentException>(() => PixRendererService.Validate(request with { Appearance = Frame, FirstFrame = Frame }));
        Assert.Throws<ArgumentException>(() => PixRendererService.Validate(request with { FirstFrame = [0] }));
        Assert.Throws<ArgumentException>(() => PixRendererService.Validate(request with { Structure = [Frame, [1, 2]] }));
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(-0.1f)]
    [InlineData(0.249f)]
    [InlineData(1.1f)]
    public void StrengthMustBeZeroOrInTrainingRange(float strength) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => PixRendererService.Validate(Clip(1) with { Strength = strength }));

    [Fact]
    public void RejectsUnsupportedDeviceAndCancellationBeforeLoading()
    {
        using CpuBackend backend = new();
        PixRendererService service = new(backend, "missing", "missing.safetensors");
        Assert.Throws<NotSupportedException>(() => service.Render(Clip(1), _ => Assert.Fail()));
        Assert.Throws<OperationCanceledException>(() => service.Render(Clip(1), _ => Assert.Fail(), new CancellationToken(true)));
    }

    [Fact]
    public void RefusesIncompleteOrAmbiguousPackAndReleasesFile()
    {
        string root = Directory.CreateTempSubdirectory().FullName;
        string file = Path.Combine(root, "pixrenderer-bf16.safetensors");
        try
        {
            using Tensor one = new(new TensorShape(1), DType.F32);
            SafeTensorsWriter.Save(file, new Dictionary<string, Tensor> { ["readout.align.bias"] = one });
            Assert.Throws<OperationCanceledException>(() => new PixRendererWeights(file, false, new CancellationToken(true)));
            Assert.Contains("1074", Assert.Throws<InvalidDataException>(() => new PixRendererWeights(root, false, default)).Message);
            Directory.CreateDirectory(Path.Combine(root, "streaming"));
            Assert.Contains("explicitly", Assert.Throws<InvalidDataException>(() => new PixRendererWeights(root, false, default)).Message);
            Assert.Contains("1074", Assert.Throws<InvalidDataException>(() => new PixRendererWeights(file, true, default)).Message);
            using FileStream exclusive = File.Open(file, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [RealWeightsFact("PIXRENDERER_PACKED", "PIXRENDERER_SOURCE_CONFIG")]
    public void PackedWeightsMatchEveryMappedPublisherTensor()
    {
        string root = Path.GetDirectoryName(Environment.GetEnvironmentVariable("PIXRENDERER_SOURCE_CONFIG")!)!;
        string file = Environment.GetEnvironmentVariable("PIXRENDERER_PACKED")!;
        using PixRendererWeights original = new(root, true, default);
        using PixRendererWeights packed = new(file, true, default);
        Compare(original.Transformer, packed.Transformer);
        Compare(original.Structure, packed.Structure);
        Compare(original.Readout, packed.Readout);
        Compare(original.Appearance!, packed.Appearance!);

        static void Compare(IReadOnlyDictionary<string, Tensor> expected, IReadOnlyDictionary<string, Tensor> actual)
        {
            Assert.Equal(expected.Count, actual.Count);
            foreach ((string key, Tensor tensor) in expected)
            {
                Tensor match = actual[key];
                Assert.Equal(tensor.DType, match.DType);
                Assert.Equal(tensor.Shape, match.Shape);
                Assert.True(tensor.AsReadOnlySpan<byte>().SequenceEqual(match.AsReadOnlySpan<byte>()), key);
            }
        }
    }

    private static PixRendererRequest Clip(int count) => new()
    {
        Structure = Enumerable.Repeat(Frame, count).ToArray(),
        Prompt = "An orange sphere",
    };
}
