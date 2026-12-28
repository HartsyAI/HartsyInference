using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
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

    private static PixRendererRequest Clip(int count) => new()
    {
        Structure = Enumerable.Repeat(Frame, count).ToArray(),
        Prompt = "An orange sphere",
    };
}
